"""Validate a frozen product candidate before local deployment.

The product's executable, runtime, models and acceptance stages come from
`deploy-layout.json` beside this file; the installer copies it with the
integrated gates.
"""

import argparse
from contextlib import contextmanager
import errno
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import shutil
import stat
import subprocess
import sys
import tempfile
import time
import tomllib


MANIFEST = "candidate.json"
RECEIPT = "acceptance.json"
BUNDLE = "bundle.json"
BUNDLE_HASH = "bundle.sha256"
RETAINED_RELEASES = 2
LAUNCH_WORKER_HASH_MAX_BYTES = 1024 * 1024
LAYOUT_PATH = "gates/deploy-layout.json"
UNVERIFIABLE_STAGES = frozenset({"drop"})
ERRORS = (OSError, ValueError, KeyError, TypeError, AttributeError, subprocess.SubprocessError)


def load_guard():
    spec = importlib.util.spec_from_file_location("_deploy_public_guard", Path(__file__).with_name("public_guard.py"))
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


guard = load_guard()


def git_blob_id(contents):
    return hashlib.sha1(b"blob %d\0" % len(contents) + contents).hexdigest()


def load_layout(path=None):
    """Read the installed gate's release layout; its Git blob ID is kept as layout["blob"].

    Every release the gate selects or launches must have been frozen with this
    same layout, so the product's names and its required acceptance stages
    change only by installing the gate from a reviewed main commit.
    """
    if path is None:
        path = Path(__file__).with_name("deploy-layout.json")
    contents = path.read_bytes()
    layout = parse_layout(contents)
    layout["blob"] = git_blob_id(contents)
    return layout


def parse_layout(contents):
    data = json.loads(contents)
    names = (data["executable"], data["runtime"]["directory"], data["runtime"]["entry"], data["models"]["directory"])
    if data.get("schema_version") != 1 or not all(
            isinstance(name, str) and re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", name) for name in names):
        raise ValueError("Release layout names must be plain file or directory names")
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*-", data["runtime"]["prefix"]):
        raise ValueError("Release layout runtime prefix must end with a hyphen")
    stages = data["acceptance"]["stages"]
    exceptions = data["acceptance"]["allowed_unverified"]
    if (not stages or not all(isinstance(stage, str) for stage in stages)
            or data["acceptance"]["revision_stage"] not in stages
            or not isinstance(exceptions, dict)
            or not exceptions.keys() <= set(stages)):
        raise ValueError("Release layout acceptance stages are inconsistent")
    if not exceptions.keys() <= UNVERIFIABLE_STAGES:
        raise ValueError("Release layout contains a stage that cannot be allowed UNVERIFIED")
    if not re.fullmatch(r"[A-Z][A-Z0-9_]*", data["environment"]["request"]):
        raise ValueError("Invalid deployment request environment variable")
    return data


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def plain(path):
    info = path.lstat()
    require(not stat.S_ISLNK(info.st_mode) and
            not getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT,
            f"Link or reparse point: {path}")
    return info


def root_path(path):
    path = Path(os.path.abspath(path))
    for part in (*reversed(path.parents), path):
        require(stat.S_ISDIR(plain(part).st_mode), f"Expected directory: {part}")
    return path


def file_at(root, relative, *, shared=False):
    require(isinstance(relative, str), "Expected a relative file path")
    parts = relative.split("/")
    require(all(part and part not in {".", ".."} and not part.endswith((".", " "))
                and not any(char in part for char in '\\:<>"|?*')
                and not any(ord(char) < 32 for char in part)
                for part in parts), f"Unsafe relative path: {relative!r}")
    path = root
    for part in parts[:-1]:
        path /= part
        require(stat.S_ISDIR(plain(path).st_mode), f"Expected directory: {path}")
    path /= parts[-1]
    info = plain(path)
    require(stat.S_ISREG(info.st_mode),
            f"Expected regular {'shared' if shared else 'independent'} file: {path}")
    if not shared:
        require(info.st_nlink == 1,
                f"Expected regular independent file: {path} has {info.st_nlink} hard links; "
                "copy it instead of linking")
    return path


def load(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def tree_files(root, *, shared=False):
    pending = [root]
    while pending:
        for path in pending.pop().iterdir():
            mode = plain(path).st_mode
            if stat.S_ISDIR(mode):
                pending.append(path)
            else:
                name = path.relative_to(root).as_posix()
                yield name, file_at(root, name, shared=shared)


def tree_hashes(root):
    return {name: sha(path) for name, path in tree_files(root)}


def executable_on_path(name):
    return next((found for item in os.get_exec_path() if Path(item).is_absolute()
                 if (found := shutil.which(str(Path(item) / name)))), None)


def git(repo, *args):
    program = guard.GIT_EXECUTABLE.get() or executable_on_path("git.exe" if os.name == "nt" else "git")
    require(program, "Git was not found on PATH")
    redirects = {"GIT_DIR", "GIT_COMMON_DIR", "GIT_WORK_TREE", "GIT_OBJECT_DIRECTORY",
                 "GIT_ALTERNATE_OBJECT_DIRECTORIES", "GIT_NAMESPACE", "GIT_SHALLOW_FILE"}
    environment = {name: value for name, value in os.environ.items() if name.upper() not in redirects}
    environment.update(GIT_NO_LAZY_FETCH="1", GIT_TERMINAL_PROMPT="0", GIT_GRAFT_FILE=os.devnull)
    return subprocess.run([program, "--no-replace-objects", "-C", str(repo), *args],
                          env=environment, check=True, capture_output=True, timeout=30).stdout


def installed_source(repo, installation):
    expected = Path(installation["repository_git_dir"])
    require(expected.is_absolute(), "Installed gate has no absolute Git directory")
    actual = Path(git(repo, "rev-parse", "--path-format=absolute", "--git-common-dir")
                  .decode("utf-8").strip())
    require(actual.resolve(strict=True) == expected.resolve(strict=True),
            "Checkout does not belong to the repository configured by the gate installer")
    return installation["source_commit"]


def integrated_commit(repo, commit, trusted_main):
    for oid in (commit, trusted_main):
        require(isinstance(oid, str) and re.fullmatch("[0-9a-f]{40}", oid),
                "Expected a full source commit")
        require(git(repo, "rev-parse", "--verify", f"{oid}^{{commit}}").decode().strip() == oid,
                "Source identity must be a commit")
    try:
        git(repo, "merge-base", "--is-ancestor", commit, trusted_main)
    except subprocess.CalledProcessError as error:
        raise ValueError("Source commit must be an ancestor of the recorded main commit") from error


def require_local_main_ancestor(repo, commit):
    trusted_main = git(repo, "rev-parse", "--verify", "refs/heads/main^{commit}").decode().strip()
    integrated_commit(repo, commit, trusted_main)


def source_layout_blob(repo, commit):
    require(isinstance(commit, str) and re.fullmatch("[0-9a-f]{40}", commit),
            "Expected a full source commit")
    entry = git(repo, "ls-tree", commit, "--", LAYOUT_PATH).decode().rstrip("\n")
    match = re.fullmatch(r"100(?:644|755) blob ([0-9a-f]{40})\t" + re.escape(LAYOUT_PATH), entry)
    require(match, "Source commit has no regular deployment layout file")
    return match[1]


def layout_at(repo, blob):
    layout = parse_layout(git(repo, "cat-file", "blob", blob))
    layout["blob"] = blob
    return layout


def check_layout_blob(manifest, expected):
    require(manifest.get("deploy_layout_blob") == expected,
            "Deployment layout blob differs from the source commit")


def required_models(repo, commit, layout):
    path = layout["models"]["catalog"]
    catalog = tomllib.loads(git(repo, "show", f"{commit}:{path}").decode("utf-8"))
    result = {}
    for model in catalog["models"].values():
        config = model.get("config")
        assets = [model, *model.get("assets", {}).values()]
        if isinstance(config, dict):
            assets.append(config)
        for asset in assets:
            path, digest = asset["path"], asset["sha256"]
            require(re.fullmatch("[0-9a-f]{64}", digest), f"Invalid model hash: {path}")
            require(result.setdefault(path, digest) == digest, f"Conflicting model hashes: {path}")
    require(result, "Model catalog is empty")
    return result


def verify_models(root, expected):
    for name in expected:
        file_at(root, name)
    require(tree_hashes(root) == expected, "Model files or SHA-256 differ from the source catalog")


def verify_worker(root, runtime, sizes=None):
    manifest_file = file_at(root, "manifest.json")
    manifest = load(manifest_file)
    digest = manifest["runtime_sha256"]
    require(re.fullmatch("[0-9a-f]{64}", digest), "Invalid worker runtime identity")
    name = runtime["prefix"] + digest[:12]
    require(root.name == name and manifest["name"] == name, "Worker directory name differs from manifest")
    files = dict(tree_files(root))
    files.pop("manifest.json")
    expected = manifest["sha256"]
    entry = runtime["entry"]
    require(entry in files and files.keys() == expected.keys(),
            "Worker files or SHA-256 differ from worker manifest")
    if sizes is not None:
        require(files.keys() == sizes.keys(), "Deployment worker inventory differs")
    for relative, path in files.items():
        if sizes is not None:
            size = sizes[relative]
            require(path.stat().st_size == size, f"Worker files differ in size: {relative}")
            if relative != entry and size > LAUNCH_WORKER_HASH_MAX_BYTES:
                continue
        require(sha(path) == expected[relative], "Worker files or SHA-256 differ from worker manifest")
    manifest_hash = sha(manifest_file)
    return {"name": name, "manifest_sha256": manifest_hash}


def bundle(manifest):
    return {key: manifest[key] for key in ("source_commit", "deploy_layout_blob", "exe_sha256", "worker", "models")}


def bundle_id(manifest):
    return hashlib.sha256(json.dumps(bundle(manifest), sort_keys=True,
                                     separators=(",", ":")).encode()).hexdigest()


def acceptance_record(root, manifest, layout):
    data = file_at(root, RECEIPT).read_bytes()
    receipt = json.loads(data)
    require(receipt["bundle_id"] == bundle_id(manifest), "Acceptance bundle differs from the candidate")
    require(receipt["exe_sha256"] == manifest["exe_sha256"], "Acceptance EXE SHA-256 differs from the candidate")
    require(receipt["complete"] is True and type(receipt["exitCode"]) is int and receipt["exitCode"] == 0,
            "Acceptance run failed or did not complete")
    stages = receipt["stages"]
    acceptance = layout["acceptance"]
    exceptions = acceptance["allowed_unverified"]
    require(isinstance(stages, dict) and set(acceptance["stages"]) <= stages.keys(),
            "Acceptance stages are missing")
    for stage, record in stages.items():
        # A stage the product's harness cannot drive (named with its reason in the layout) may stay UNVERIFIED.
        if (stage in exceptions and record["status"] == "UNVERIFIED"
                and record.get("reason") == exceptions[stage]):
            continue
        require(record["status"] == "PASS", f"Acceptance stage {stage} is {record['status']}")
    revision = stages[acceptance["revision_stage"]]["details"]["revision"]
    require(re.fullmatch("[0-9a-f]{7,40}", revision)
            and manifest["source_commit"].startswith(revision),
            "Accepted build revision differs from the source commit")
    return {"path": RECEIPT, "result": "PASS", "sha256": hashlib.sha256(data).hexdigest()}


def verify_executable_and_worker(root, manifest, layout, worker_sizes=None):
    exe = file_at(root, layout["executable"])
    require(sha(exe) == manifest["exe_sha256"], "Executable SHA-256 differs from candidate record")
    worker = manifest["worker"]
    runtime_layout = layout["runtime"]
    require(re.fullmatch(re.escape(runtime_layout["prefix"]) + "[0-9a-f]{12}", worker["name"]),
            "Invalid worker name")
    runtime = root_path(root / runtime_layout["directory"] / worker["name"])
    require(verify_worker(runtime, runtime_layout, worker_sizes) == worker,
            "Worker manifest SHA-256 differs from candidate record")
    return exe, runtime


def verify_artifacts(root, manifest, layout):
    exe, runtime = verify_executable_and_worker(root, manifest, layout)
    models = root_path(root / layout["models"]["directory"])
    verify_models(models, manifest["models"])
    return exe, runtime, models


def release_directory(root, identity):
    require(isinstance(identity, str) and re.fullmatch("[0-9a-f]{64}", identity),
            "Expected a full release identity")
    return root_path(root / "releases" / identity)


def read_bundle(release, identity):
    path = file_at(release, BUNDLE)
    data = path.read_bytes()
    marker = json.loads(data)
    require(bundle_id(marker) == identity, "Retained release identity differs from its directory")
    if "deployment" in marker:
        expected = file_at(release, BUNDLE_HASH).read_text(encoding="ascii").strip()
        require(hashlib.sha256(data).hexdigest() == expected, "Deployment record SHA-256 differs")
    return marker


def verify_release(root, identity, source_commit=None, *, layout=None, full=True):
    if layout is None:
        layout = load_layout()
    return verify_bundle_directory(release_directory(root, identity), identity, source_commit,
                                   root, layout, full=full)


def verify_bundle_directory(release, identity, source_commit, root, layout, *, full=True):
    marker = read_bundle(release, identity)
    require(source_commit is None or marker["source_commit"] == source_commit,
            "Retained release source differs from the protected approval")
    # A release frozen with another layout is refused, including releases from before the layout was recorded.
    check_layout_blob(marker, layout["blob"])
    deployment = marker.get("deployment")
    require(full or deployment is not None, "Release needs a verified deployment record before launch")
    exe, runtime = verify_executable_and_worker(release, marker, layout,
                                                None if full else deployment["worker_sizes"])
    models = root_path(release / layout["models"]["directory"])
    expected = {BUNDLE, exe.name, layout["runtime"]["directory"], models.name}
    if deployment is None:
        verify_models(models, marker["models"])
    else:
        expected.add(BUNDLE_HASH)
        sizes = deployment["model_sizes"]
        require(sizes.keys() == marker["models"].keys(), "Deployment model inventory differs")
        shared = deployment["shared_models"]
        store = root_path(root / "models") if shared else None
        files = dict(tree_files(models, shared=shared))
        require(files.keys() == sizes.keys(), "Model files differ from deployment inventory")
        checked = set()
        for name, digest in marker["models"].items():
            path = files[name]
            require(path.stat().st_size == sizes[name], f"Model files differ in size: {name}")
            if shared:
                require(re.fullmatch("[0-9a-f]{64}", digest), "Invalid shared model identity")
                asset = file_at(store, digest, shared=True)
                require(path.samefile(asset), f"Model files do not reference the shared asset: {name}")
            if full and (not shared or digest not in checked):
                require(sha(path) == digest, f"Model files or SHA-256 differ: {name}")
                checked.add(digest)
    require({path.name for path in release.iterdir()} == expected
            and list(runtime.parent.iterdir()) == [runtime], "Unexpected files in release")
    return exe


def approved(installation, identity):
    approvals = installation["approved_receipts"]
    require(identity in approvals, "Release has no protected build and acceptance approval")
    record = approvals[identity]
    require(re.fullmatch("[0-9a-f]{40}", record["source_commit"])
            and re.fullmatch("[0-9a-f]{64}", record["acceptance_sha256"])
            and record["independent_review"] is True, "Invalid protected approval")
    return record


def preflight(repo, root, deploy_root, installation, layout):
    root = root_path(root)
    require(not root.is_relative_to(repo), "Keep frozen candidates outside the checkout")
    manifest = load(file_at(root, MANIFEST))
    require(type(manifest["schema"]) is int and manifest["schema"] == 2, "Unsupported candidate schema")
    commit = manifest["source_commit"]
    integrated_commit(repo, commit, installed_source(repo, installation))
    check_layout_blob(manifest, source_layout_blob(repo, commit))
    require(manifest["deploy_layout_blob"] == layout["blob"],
            "Candidate was frozen with a release layout other than the installed gate's")
    require(manifest["models"] == required_models(repo, commit, layout),
            "Candidate model list differs from the source catalog")
    verify_artifacts(root, manifest, layout)
    receipt = acceptance_record(root, manifest, layout)
    require(receipt == manifest["acceptance"], "Acceptance receipt differs from candidate record")
    approval = approved(installation, bundle_id(manifest))
    require(approval["source_commit"] == commit
            and receipt["sha256"] == approval["acceptance_sha256"],
            "Source or acceptance receipt differs from the protected approval")
    require(not root.is_relative_to(deploy_root) and not deploy_root.is_relative_to(root),
            "Candidate and deployment directories overlap")
    return manifest


def current(root):
    path = root / "current.txt"
    if os.path.lexists(path):
        return file_at(root, path.name).read_text(encoding="utf-8-sig").strip()
    return None


def verified_current(root, installation, layout):
    identity = current(root)
    if identity is not None:
        require(re.fullmatch("[0-9a-f]{64}", identity), "Invalid current release identity")
        approval = approved(installation, identity)
        verify_release(root, identity, approval["source_commit"], layout=layout)
    return identity


def check_previous(root, rollback, installation, layout):
    if os.path.lexists(root / "current.txt"):
        file_at(root, "current.txt")
    try:
        identity = verified_current(root, installation, layout)
    except ERRORS as error:
        raise ValueError(f"Current release failed verification; use --recover: {error}") from error
    require(rollback == identity, "Rollback must match the currently selected release")


def check_recovery(root, installation, layout):
    """Return the reason for recovery, or raise if recovery is blocked."""
    # Recovery can replace corrupt contents only at a safe pointer file.
    require(os.path.lexists(root / "current.txt"),
            "No current release to recover; use normal deployment")
    pointer = file_at(root, "current.txt")
    try:
        raw = pointer.read_bytes()
    except OSError as error:
        raise ValueError(f"Could not read current.txt; retry later: {error}") from error
    try:
        identity = raw.decode("utf-8-sig").strip()
    except UnicodeDecodeError:
        return "current.txt could not be decoded as UTF-8"
    if not re.fullmatch("[0-9a-f]{64}", identity):
        return "current.txt contains an invalid release ID"
    try:
        approval = approved(installation, identity)
        verify_release(root, identity, approval["source_commit"], layout=layout)
    except ERRORS:
        return "the current release failed verification"
    raise ValueError("Current release passed verification; use normal deployment")


def preserve_verified_release(root, identity, layout):
    release = release_directory(root, identity)
    marker = read_bundle(release, identity)
    if "deployment" not in marker:
        write_deployment_record(release, marker, layout, shared=False, recover=False)


@contextmanager
def deployment_lock(root, *, wait=0):
    path = root / ".deploy.lock"
    if os.path.lexists(path):
        file_at(root, path.name)
    with path.open("a+b") as handle:
        deadline = time.monotonic() + wait
        while True:
            try:
                if os.name == "nt":
                    import msvcrt
                    handle.seek(0)
                    msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
                else:
                    import fcntl
                    fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except OSError as error:
                if not wait or error.errno not in (errno.EACCES, errno.EAGAIN, errno.EDEADLK):
                    raise
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise ValueError("Deployment is in progress; try launching again shortly") from error
                time.sleep(min(0.1, remaining))
        yield


def switch(root, identity):
    if os.path.lexists(root / "current.txt"):
        file_at(root, "current.txt")
    with tempfile.NamedTemporaryFile(dir=root, prefix=".current-", delete=False) as stream:
        stream.write((identity + "\n").encode("ascii"))
        stream.flush()
        os.fsync(stream.fileno())
    try:
        os.replace(stream.name, root / "current.txt")
    finally:
        Path(stream.name).unlink(missing_ok=True)


def copy_file(original, target):
    with original.open("rb") as incoming, target.open("xb") as outgoing:
        shutil.copyfileobj(incoming, outgoing)


def copy_artifacts(source, staging, manifest, layout, *, store=None, recover=False):
    source = root_path(source)
    runtime = f"{layout['runtime']['directory']}/{manifest['worker']['name']}"
    models = layout["models"]["directory"]
    worker = load(file_at(source, f"{runtime}/manifest.json"))
    files = [layout["executable"], f"{runtime}/manifest.json",
             *(f"{runtime}/{name}" for name in worker["sha256"])]
    if store is None:
        files.extend(f"{models}/{name}" for name in manifest["models"])
    for name in files:
        original = file_at(source, name)
        target = staging / name
        target.parent.mkdir(parents=True, exist_ok=True)
        copy_file(original, target)
    if store is None:
        (staging / BUNDLE).write_text(json.dumps(bundle(manifest)), encoding="utf-8")
        return
    verify_executable_and_worker(staging, manifest, layout)
    verified = set()
    for name, digest in manifest["models"].items():
        original = file_at(source, f"{models}/{name}")
        asset = store / digest
        if digest not in verified:
            if os.path.lexists(asset):
                file_at(store, digest, shared=True)
                matches = sha(asset) == digest
                require(matches or recover, f"Shared model SHA-256 differs: {digest}")
            else:
                matches = False
            if not matches:
                pending = Path(tempfile.mkdtemp(prefix=".pending-", dir=store))
                copy_file(original, pending / digest)
                require(sha(pending / digest) == digest, f"Copied model SHA-256 differs: {name}")
                (pending / digest).replace(asset)
                pending.rmdir()
            verified.add(digest)
        target = staging / models / name
        target.parent.mkdir(parents=True, exist_ok=True)
        try:
            os.link(asset, target)
        except OSError as error:
            raise ValueError(f"Deployment storage must support model hard links: {error}") from error
    write_deployment_record(staging, manifest, layout, shared=True, recover=recover)


def write_deployment_record(release, manifest, layout, *, shared, recover):
    marker = bundle(manifest)
    runtime = root_path(release / layout["runtime"]["directory"] / manifest["worker"]["name"])
    models = layout["models"]["directory"]
    marker["deployment"] = {
        "shared_models": shared,
        "recovery": recover,
        "model_sizes": {
            name: file_at(release, f"{models}/{name}", shared=shared).stat().st_size
            for name in manifest["models"]
        },
        "worker_sizes": {
            name: path.stat().st_size for name, path in tree_files(runtime)
            if name != "manifest.json"
        },
    }
    data = json.dumps(marker, sort_keys=True).encode("utf-8")
    with tempfile.NamedTemporaryFile(dir=release, prefix=".bundle-", delete=False) as stream:
        stream.write(data)
    checksum = release / BUNDLE_HASH
    try:
        with checksum.open("x", encoding="ascii") as record:
            record.write(hashlib.sha256(data).hexdigest() + "\n")
        try:
            os.replace(stream.name, release / BUNDLE)
        except OSError:
            checksum.unlink()
            raise
    finally:
        Path(stream.name).unlink(missing_ok=True)


def clean_pending(root):
    warnings = []
    for parent in (root / "releases", root / "models"):
        if not os.path.lexists(parent):
            continue
        for path in root_path(parent).glob(".pending-*"):
            try:
                shutil.rmtree(root_path(path))
            except ERRORS as error:
                warnings.append(str(error))
    return warnings


def running_executables(pid=None):
    if os.name != "nt":
        paths = []
        pattern = f"{pid:d}/exe" if pid is not None else "[0-9]*/exe"
        for path in Path("/proc").glob(pattern):
            try:
                paths.append(Path(os.readlink(path)))
            except (FileNotFoundError, ProcessLookupError, PermissionError):
                continue
        return paths

    import ctypes
    from ctypes import wintypes

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.OpenProcess.argtypes = (wintypes.DWORD, wintypes.BOOL, wintypes.DWORD)
    kernel32.OpenProcess.restype = wintypes.HANDLE
    kernel32.QueryFullProcessImageNameW.argtypes = (
        wintypes.HANDLE, wintypes.DWORD, wintypes.LPWSTR, wintypes.LPDWORD,
    )
    kernel32.QueryFullProcessImageNameW.restype = wintypes.BOOL
    kernel32.CloseHandle.argtypes = (wintypes.HANDLE,)
    kernel32.CloseHandle.restype = wintypes.BOOL

    pids = [pid]
    if pid is None:
        kernel32.K32EnumProcesses.argtypes = (wintypes.LPDWORD, wintypes.DWORD, wintypes.LPDWORD)
        kernel32.K32EnumProcesses.restype = wintypes.BOOL
        capacity = 4096
        byte_count = wintypes.DWORD()
        while True:
            ids = (wintypes.DWORD * capacity)()
            if not kernel32.K32EnumProcesses(ids, ctypes.sizeof(ids), ctypes.byref(byte_count)):
                raise ctypes.WinError(ctypes.get_last_error())
            if byte_count.value < ctypes.sizeof(ids):
                pids = ids[:byte_count.value // ctypes.sizeof(wintypes.DWORD)]
                break
            capacity *= 2

    paths = []
    buffer = ctypes.create_unicode_buffer(32768)
    for process_id in pids:
        handle = kernel32.OpenProcess(0x1000, False, process_id)  # PROCESS_QUERY_LIMITED_INFORMATION
        if not handle:
            continue
        try:
            length = wintypes.DWORD(len(buffer))
            if kernel32.QueryFullProcessImageNameW(handle, 0, buffer, ctypes.byref(length)):
                paths.append(Path(buffer[:length.value]))
        finally:
            kernel32.CloseHandle(handle)
    return paths


def launch_verified(exe, diagnostic):
    process = subprocess.Popen([str(exe), *(["--diagnostic"] if diagnostic else [])],
                               cwd=exe.parent)
    deadline = time.monotonic() + 2
    try:
        while process.poll() is None:
            if exe in running_executables(process.pid):
                return
            if process.poll() is not None:
                return
            require(time.monotonic() < deadline, "Launched process did not appear in the process list")
            time.sleep(0.05)
    except ERRORS:
        # Keep the lock until an unconfirmed process can no longer use this release.
        process.kill()
        process.wait()
        raise


def retain(root, *identities):
    """Run under the deployment lock, after switching the current pointer."""
    kept = set(identities[:RETAINED_RELEASES]) - {None}
    releases = root_path(root / "releases")
    referenced = set()
    for identity in kept:
        marker = read_bundle(release_directory(root, identity), identity)
        if marker["deployment"]["shared_models"]:
            referenced.update(marker["models"].values())
    directories = [
        path for path in releases.iterdir()
        if re.fullmatch("[0-9a-f]{64}", path.name) and path.name not in kept
    ]
    warnings = clean_pending(root)
    try:
        executables = running_executables() if directories else []
    except ERRORS as error:
        return "\n".join([*warnings, f"Could not check running releases: {error}"])
    for directory in directories:
        try:
            directory = root_path(directory)
            if any(exe.is_relative_to(directory) for exe in executables):
                warnings.append(f"Retained running release: {directory}")
                marker = read_bundle(directory, directory.name)
                if marker.get("deployment", {}).get("shared_models"):
                    referenced.update(marker["models"].values())
                continue
            shutil.rmtree(directory)
        except ERRORS as error:
            # A retained release with an unreadable inventory may reference any asset.
            return "\n".join([*warnings, str(error)])
    store = root / "models"
    if os.path.lexists(store):
        for path in root_path(store).iterdir():
            if re.fullmatch("[0-9a-f]{64}", path.name) and path.name not in referenced:
                try:
                    file_at(store, path.name, shared=True).unlink()
                except ERRORS as error:
                    warnings.append(str(error))
    return "\n".join(warnings) or None


def finish_retention(root, identity, previous):
    try:
        return retain(root, identity, previous)
    except ERRORS as error:
        return str(error)


def replace_release(staging, final):
    if not os.path.lexists(final):
        staging.rename(final)
        return None
    root_path(final)
    require(not any(exe.is_relative_to(final) for exe in running_executables()),
            f"Cannot replace a running release: {final}")
    backup = Path(tempfile.mkdtemp(prefix=".pending-replaced-", dir=final.parent))
    saved = backup / "release"
    final.rename(saved)
    try:
        staging.rename(final)
    except OSError:
        saved.rename(final)
        raise
    return saved


def deploy(source, root, manifest, installation, layout, *, recover=False):
    identity = bundle_id(manifest)
    with deployment_lock(root):
        warnings = clean_pending(root)
        warning = None
        if recover:
            warning = f"Retention skipped: {check_recovery(root, installation, layout)}"
        else:
            previous = manifest["rollback_version"]
            check_previous(root, previous, installation, layout)
            if previous is not None:
                preserve_verified_release(root, previous, layout)
        releases = root / "releases"
        releases.mkdir(exist_ok=True)
        root_path(releases)
        final = releases / identity
        saved = None
        if os.path.lexists(final) and not recover:
            verify_release(root, identity, manifest["source_commit"], layout=layout)
            preserve_verified_release(root, identity, layout)
        else:
            store = root / "models"
            store.mkdir(exist_ok=True)
            store = root_path(store)
            staging = Path(tempfile.mkdtemp(prefix=".pending-", dir=releases))
            copy_artifacts(source, staging, manifest, layout, store=store, recover=recover)
            # The store bytes were already hashed before the links were made.
            verify_bundle_directory(staging, identity, manifest["source_commit"], root, layout, full=False)
            saved = replace_release(staging, final)
        try:
            switch(root, identity)
        except OSError:
            if saved is not None:
                final.rename(Path(tempfile.mkdtemp(prefix=".pending-", dir=releases)) / "release")
                saved.rename(final)
            raise
        if not recover:
            warning = finish_retention(root, identity, previous)
        warnings.extend(warning.splitlines() if warning else [])
        return "\n".join(dict.fromkeys(warnings)) or None


def check_rollback(root, identity, installation, layout):
    repo = root_path(installation["repository_git_dir"])
    previous = current(root)
    for retained in dict.fromkeys((identity, previous)):
        if retained is not None:
            approval = approved(installation, retained)
            commit = approval["source_commit"]
            check_layout_blob(read_bundle(release_directory(root, retained), retained), source_layout_blob(repo, commit))
            verify_release(root, retained, commit, layout=layout)
    return previous


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--repo", type=Path)
    actions = parser.add_mutually_exclusive_group(required=True)
    actions.add_argument("--candidate", type=Path)
    actions.add_argument("--rollback")
    actions.add_argument("--launch", action="store_true")
    parser.add_argument("--diagnostic", action="store_true")
    parser.add_argument("--recover", action="store_true")
    parser.add_argument("--check-only", action="store_true")
    parser.add_argument("--installed", action="store_true", help=argparse.SUPPRESS)
    result = {"result": "BLOCK"}
    git_token = None
    try:
        home = root_path(Path(__file__).absolute().parent)
        layout = load_layout(file_at(home, "deploy-layout.json"))
        request = os.environ.pop(layout["environment"]["request"], None)
        if request is not None and argv is None and sys.argv[1:] == ["--installed"]:
            arguments = json.loads(request)
            require(isinstance(arguments, list) and all(isinstance(arg, str) for arg in arguments),
                    "Invalid deployment request")
            argv = ["--installed", *arguments]
        args = parser.parse_args(argv)
        require(args.installed, "Run the installed deployment gate")
        require(args.launch or not args.diagnostic, "Use --diagnostic with --launch")
        require(args.candidate is not None or not args.recover, "Use --recover with --candidate")
        installation = load(file_at(home, "gates-manifest.json"))
        require(installation["schema_version"] == 2, "Install the current deployment gate")
        if args.launch:
            # Launching runs neither Git nor gh, so an update of those tools must not stop the approved
            # application from starting. Any Git call on this path fails at an executable that does not exist.
            git_token = guard.GIT_EXECUTABLE.set(str(home / "git-is-not-used-by-launch"))
        else:
            git_token = guard.GIT_EXECUTABLE.set(guard.verified_tools(installation)["git"])
        root = root_path(installation["deploy_root"])
        if args.launch:
            with deployment_lock(root, wait=2):
                identity = current(root)
                approval = approved(installation, identity)
                exe = verify_release(root, identity, approval["source_commit"], layout=layout, full=False)
                result["bundle_id"] = identity
                if not args.check_only:
                    launch_verified(exe, args.diagnostic)
        elif args.rollback is not None:
            if args.check_only:
                check_rollback(root, args.rollback, installation, layout)
            else:
                with deployment_lock(root):
                    previous = check_rollback(root, args.rollback, installation, layout)
                    for identity in dict.fromkeys((args.rollback, previous)):
                        if identity is not None:
                            preserve_verified_release(root, identity, layout)
                    switch(root, args.rollback)
                    warning = finish_retention(root, args.rollback, previous)
                    if warning:
                        result["retention_warning"] = warning
        else:
            require(args.repo is not None, "Supply the candidate's repository")
            manifest = preflight(root_path(args.repo), args.candidate, root, installation, layout)
            if args.check_only:
                if args.recover:
                    check_recovery(root, installation, layout)
                else:
                    check_previous(root, manifest["rollback_version"], installation, layout)
            else:
                warning = deploy(args.candidate, root, manifest, installation, layout, recover=args.recover)
                result["deployment"] = "RECOVERED" if args.recover else "INSTALLED"
                if warning:
                    result["retention_warning"] = warning
            result["bundle_id"] = bundle_id(manifest)
        result["result"] = "PASS"
    except ERRORS as error:
        result["reason"] = (f"Missing required field: {error}" if isinstance(error, KeyError) else str(error))
        if isinstance(error, subprocess.CalledProcessError):
            result["reason"] = f"Command failed with exit code {error.returncode}"
    finally:
        if git_token is not None:
            guard.GIT_EXECUTABLE.reset(git_token)
    print(json.dumps(result))
    return int(result["result"] != "PASS")


if __name__ == "__main__":
    raise SystemExit(main())
