"""Freeze candidate bytes and manage their temporary acceptance copies."""

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import shutil
import stat
import sys
import tempfile

# Import only the gate from this checkout, including when Python uses -I.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "gates"))
import deploy_gated as gate


STORAGE_OWNER = ".storage-owner.json"


def check_deploy_state(deploy_root, rollback):
    deploy_root = gate.root_path(deploy_root)
    if not os.path.lexists(deploy_root / "current.txt"):
        gate.require(rollback is None, "First deployment: omit --rollback")
        return

    invalid_deployment = ("current.txt does not name a bundle release; for an EXE-only installation "
                          "use a fresh deployment root (docs/dev/DATA_LIFECYCLE.md step 4)")
    try:
        identity = gate.current(deploy_root)
    except UnicodeDecodeError as error:
        raise ValueError(invalid_deployment) from error
    gate.require(identity is not None and re.fullmatch("[0-9a-f]{64}", identity), invalid_deployment)
    try:
        gate.file_at(deploy_root, f"releases/{identity}/{gate.BUNDLE}")
    except (OSError, ValueError) as error:
        raise ValueError(invalid_deployment) from error
    gate.require(rollback == identity, f"Update: pass --rollback {identity}")


def freeze(repo, root, commit, worker, rollback, *, deploy_root=None):
    trusted_main = gate.git(repo, "rev-parse", "--verify", "refs/heads/main^{commit}").decode().strip()
    gate.integrated_commit(repo, commit, trusted_main)
    layout_blob = gate.source_layout_blob(repo, commit)
    layout = gate.layout_at(repo, layout_blob)
    runtime = layout["runtime"]
    if deploy_root is not None:
        check_deploy_state(deploy_root, rollback)
    gate.require(re.fullmatch(re.escape(runtime["prefix"]) + "[0-9a-f]{12}", worker), "Invalid worker name")
    gate.require(rollback is None or re.fullmatch("[0-9a-f]{64}", rollback),
                 "Expected a full rollback bundle identity")
    models = gate.required_models(repo, commit, layout)
    gate.verify_models(gate.root_path(root / layout["models"]["directory"]), models)
    worker_record = gate.verify_worker(gate.root_path(root / runtime["directory"] / worker), runtime)
    manifest = {
        "schema": 2,
        "source_commit": commit,
        "deploy_layout_blob": layout_blob,
        "exe_sha256": gate.sha(gate.file_at(root, layout["executable"])),
        "worker": worker_record,
        "models": models,
        "acceptance": {"path": gate.RECEIPT, "result": "PENDING"},
        "rollback_version": rollback,
    }
    gate.require(rollback != gate.bundle_id(manifest), "Rollback must be a distinct bundle")
    with (root / gate.MANIFEST).open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(manifest, stream, indent=2)
        stream.write("\n")


def frozen_layout(repo, manifest):
    layout_blob = gate.source_layout_blob(repo, manifest["source_commit"])
    gate.check_layout_blob(manifest, layout_blob)
    return gate.layout_at(repo, layout_blob)


def record_acceptance(repo, root):
    path = gate.file_at(root, gate.MANIFEST)
    manifest = gate.load(path)
    gate.require(manifest["acceptance"] == {"path": gate.RECEIPT, "result": "PENDING"},
                 "Candidate acceptance has already been recorded")
    layout = frozen_layout(repo, manifest)
    gate.require(manifest["models"] == gate.required_models(repo, manifest["source_commit"], layout),
                 "Candidate model list differs from the source catalog")
    gate.verify_artifacts(root, manifest, layout)
    manifest["acceptance"] = gate.acceptance_record(root, manifest, layout)
    stream = tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", newline="\n", dir=root, delete=False)
    pending = Path(stream.name)
    try:
        with stream:
            json.dump(manifest, stream, indent=2)
            stream.write("\n")
        pending.replace(path)
        print(json.dumps({"bundle_id": gate.bundle_id(manifest), "source_commit": manifest["source_commit"],
                          "acceptance_sha256": manifest["acceptance"]["sha256"]}))
    finally:
        pending.unlink(missing_ok=True)


def comparable_path(path):
    resolved = str(path.resolve())
    if os.name == "nt":
        # Windows can report a drive or UNC path with an extended-length prefix.
        if resolved.startswith("\\\\?\\UNC\\"):
            resolved = "\\\\" + resolved[8:]
        else:
            resolved = resolved.removeprefix("\\\\?\\")
    return Path(resolved)


def acceptance_copy_path(repo, root, path):
    copy = gate.root_path(path)
    location = comparable_path(copy)
    for protected in (root, repo):
        protected = comparable_path(protected)
        gate.require(not location.is_relative_to(protected) and not protected.is_relative_to(location),
                     "Keep acceptance copies separate from the frozen candidate and checkout")
    return copy


def acceptance_copy_owner(root, identity):
    return {
        "schema": 1,
        "kind": "regenerable",
        "owner": "freeze_candidate",
        "purpose": "acceptance_copy",
        "bundle_id": identity,
        "candidate": str(root),
    }


def prepare_acceptance(repo, root, destination):
    manifest = gate.load(gate.file_at(root, gate.MANIFEST))
    gate.require(manifest["acceptance"] == {"path": gate.RECEIPT, "result": "PENDING"},
                 "Expected a frozen candidate pending acceptance")
    destination = acceptance_copy_path(repo, root, destination)
    gate.require(next(destination.iterdir(), None) is None, f"Expected an empty directory: {destination}")
    layout = frozen_layout(repo, manifest)
    gate.verify_artifacts(root, manifest, layout)
    identity = gate.bundle_id(manifest)
    owner = acceptance_copy_owner(root, identity)
    owner["created_at"] = datetime.now(timezone.utc).isoformat()
    with (destination / STORAGE_OWNER).open("x", encoding="utf-8") as stream:
        json.dump(owner, stream)
        stream.write("\n")
    releases = destination / "releases"
    releases.mkdir()
    release = releases / identity
    release.mkdir()
    gate.copy_artifacts(root, release, manifest, layout)
    print(gate.verify_release(destination, identity, layout=layout))


def discard_acceptance_copy(repo, root, copy):
    copy = acceptance_copy_path(repo, root, copy)
    identity = gate.bundle_id(gate.load(gate.file_at(root, gate.MANIFEST)))
    marker = gate.load(gate.file_at(copy, STORAGE_OWNER))
    expected = acceptance_copy_owner(root, identity)
    gate.require(isinstance(marker, dict) and all(marker.get(key) == value for key, value in expected.items()),
                 f"Acceptance copy ownership does not match the candidate: {copy}")
    entries = {path.name for path in copy.iterdir()}
    gate.require(entries <= {STORAGE_OWNER, "releases"}, f"Unexpected entries in acceptance copy: {copy}")
    if "releases" in entries:
        releases = gate.root_path(copy / "releases")
        for release in releases.iterdir():
            gate.require(release.name == identity, f"Unexpected release in acceptance copy: {release}")
            gate.root_path(release)

    def fail_walk(error):
        raise error

    size = 0
    for directory, dirs, files in os.walk(copy, onerror=fail_walk, followlinks=False):
        for name in dirs + files:
            path = Path(directory) / name
            info = gate.plain(path)
            if stat.S_ISREG(info.st_mode):
                size += info.st_size
            else:
                gate.require(stat.S_ISDIR(info.st_mode), f"Unexpected file type in acceptance copy: {path}")
    location = comparable_path(copy)
    gate.require(not any(comparable_path(exe).is_relative_to(location) for exe in gate.running_executables()),
                 f"An executable is running from the acceptance copy: {copy}")
    # Remove the payload first and the ownership marker last, so an interrupted removal (for example a
    # file locked by another process) leaves a copy that a later run still recognises and can discard.
    if "releases" in entries:
        shutil.rmtree(copy / "releases")
    (copy / STORAGE_OWNER).unlink()
    copy.rmdir()
    print(json.dumps({"discarded": str(copy), "bundle_id": identity, "bytes": size}))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--commit")
    parser.add_argument("--worker")
    parser.add_argument("--rollback")
    parser.add_argument("--deploy-root", type=Path)
    actions = parser.add_mutually_exclusive_group()
    actions.add_argument("--record-acceptance", action="store_true")
    actions.add_argument("--prepare-acceptance", type=Path, metavar="TEMP_ROOT")
    parser.add_argument("--discard-acceptance-copy", type=Path, metavar="PATH")
    args = parser.parse_args(argv)
    identities = (args.commit, args.worker, args.rollback)
    discard = args.discard_acceptance_copy is not None
    acceptance = args.record_acceptance or args.prepare_acceptance is not None or discard
    if (acceptance and any((*identities, args.deploy_root))) or (
            not acceptance and not (args.commit and args.worker)):
        parser.error("Supply freeze identities or one acceptance action")
    if discard and args.prepare_acceptance is not None:
        parser.error("Cannot prepare and discard an acceptance copy together")
    try:
        root = gate.root_path(args.candidate)
        repo = gate.root_path(args.repo)
        gate.require(not root.is_relative_to(repo), "Keep frozen candidates outside the checkout")
        if args.record_acceptance:
            record_acceptance(repo, root)
        elif args.prepare_acceptance is not None:
            prepare_acceptance(repo, root, args.prepare_acceptance)
        elif not discard:
            freeze(repo, root, *identities, deploy_root=args.deploy_root)
        if discard:
            discard_acceptance_copy(repo, root, args.discard_acceptance_copy)
    except gate.ERRORS as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
