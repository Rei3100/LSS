"""Assemble a candidate directory that freeze_candidate.py can freeze.

The executable, the worker build and the models named by the source commit's
model catalog are copied as independent regular files into an output directory
that does not exist or is empty. The release layout comes from the source
commit, the same way the freeze and deploy gates read it.
"""

import argparse
from contextlib import contextmanager
import json
import os
from pathlib import Path
import re
import shutil
import sys

# Import only the gate from this checkout, including when Python uses -I.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "gates"))
import deploy_gated as gate


@contextmanager
def one_assembly(repo):
    """Allow one assembly at a time for all checkouts of this repository.

    Concurrent runs, nested outputs included, are refused instead of racing over shared directories.
    The operating system releases the lock when the process ends, so a crash leaves nothing to clean.
    """
    common = Path(gate.git(repo, "rev-parse", "--path-format=absolute", "--git-common-dir").decode().strip())
    handle = open(common / "audio-next-assemble.lock", "a+b")
    try:
        try:
            if os.name == "nt":
                import msvcrt
                handle.seek(0)
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as error:
            raise ValueError("Another assembly is running for this repository") from error
        yield
    finally:
        handle.close()


@contextmanager
def reserve_output(output, repo, exe, worker, models, executable):
    output = Path(os.path.abspath(output))
    prefix = output
    while prefix != prefix.parent and not os.path.lexists(prefix):
        prefix = prefix.parent
    missing = output.relative_to(prefix).parts
    prefix = gate.root_path(prefix).resolve(strict=True)
    output = prefix.joinpath(*missing)
    gate.require(not output.is_relative_to(Path(repo).resolve(strict=True)), "Keep candidates outside the checkout")
    gate.require(not output.is_relative_to(worker.resolve(strict=True)),
                 "Output directory lies inside the worker build")
    for path in (exe, worker, models):
        gate.require(not path.resolve(strict=True).is_relative_to(output),
                     f"Input lies inside the output directory: {path}")

    def inside_another_output():
        return any((parent / ".assemble.lock").exists() or (parent / executable).exists()
                   for parent in output.parents)

    # Checked before creating any directory, so a nested run does not create directories inside an
    # enclosing candidate that is already being assembled, and checked again after reserving below.
    gate.require(not inside_another_output(), f"Output directory lies inside another reserved output: {output}")
    created = []
    try:
        directory = prefix
        for part in missing:
            gate.root_path(directory)
            directory /= part
            try:
                directory.mkdir()
            except FileExistsError:
                # Another invocation can create the same parent first.
                pass
            else:
                created.append(directory)
        gate.root_path(output)

        reservation = output / ".assemble.lock"
        try:
            reservation.mkdir()
        except FileExistsError as error:
            raise ValueError(f"Output directory is already reserved: {output}") from error
        try:
            # Each invocation reserves first and checks the others afterwards: a nested output sees the
            # enclosing reservation, or the enclosing candidate's executable once that run has finished (the
            # executable is copied before any directory a nested output could use), and an enclosing output
            # sees the nested one's directories as content.
            gate.require(not inside_another_output(),
                         f"Output directory lies inside another reserved output: {output}")
            gate.require(not any(child != reservation for child in output.iterdir()),
                         f"Output directory is not empty: {output}")
            try:
                yield output
            except BaseException:
                # Keep the reservation while removing this invocation's partial candidate.
                for child in output.iterdir():
                    if child == reservation:
                        continue
                    if child.is_dir() and not child.is_symlink():
                        shutil.rmtree(child, ignore_errors=True)
                    else:
                        child.unlink(missing_ok=True)
                raise
        finally:
            reservation.rmdir()
    except BaseException:
        for directory in reversed(created):
            try:
                directory.rmdir()
            except OSError:
                # A concurrent invocation may still be using the directory.
                pass
        raise


def worker_name(worker, runtime):
    manifest = gate.load(gate.file_at(worker, "manifest.json", shared=True))
    digest = manifest.get("runtime_sha256")
    gate.require(isinstance(digest, str) and re.fullmatch("[0-9a-f]{64}", digest),
                 "Invalid worker runtime identity")
    name = runtime["prefix"] + digest[:12]
    gate.require(manifest.get("name") == name, "Worker manifest name differs from its runtime identity")
    return name


def copy_new(original, target):
    target.parent.mkdir(parents=True, exist_ok=True)
    gate.copy_file(original, target)


def assemble(repo, commit, exe, worker, models, output):
    gate.require_local_main_ancestor(repo, commit)
    layout = gate.layout_at(repo, gate.source_layout_blob(repo, commit))
    runtime = layout["runtime"]
    required = gate.required_models(repo, commit, layout)
    exe = Path(os.path.abspath(exe))
    exe = gate.file_at(gate.root_path(exe.parent), exe.name, shared=True)
    worker = gate.root_path(worker)
    models = gate.root_path(models)
    name = worker_name(worker, runtime)
    sources = {relative: gate.file_at(models, relative, shared=True) for relative in required}
    with one_assembly(repo), reserve_output(output, repo, exe, worker, models, layout["executable"]) as output:
        copy_new(exe, output / layout["executable"])
        worker_target = output / runtime["directory"] / name
        for relative, path in gate.tree_files(worker, shared=True):
            copy_new(path, worker_target / relative)
        models_target = output / layout["models"]["directory"]
        # A refused nested run may have created this directory in the moment before it saw the reservation.
        models_target.mkdir(exist_ok=True)
        for relative, path in sources.items():
            copy_new(path, models_target / relative)
        gate.verify_models(gate.root_path(models_target), required)
        gate.verify_worker(gate.root_path(worker_target), runtime)
    return {"candidate": str(output), "commit": commit, "worker": name, "models": len(required)}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--commit", required=True, help="Full source commit whose layout and model catalog apply")
    parser.add_argument("--exe", type=Path, required=True, help="Built application executable")
    parser.add_argument("--worker", type=Path, required=True, help="Worker build directory with manifest.json")
    parser.add_argument("--models", type=Path, required=True, help="Directory holding the model files")
    parser.add_argument("--output", type=Path, required=True, help="Candidate directory; must not exist or be empty")
    args = parser.parse_args(argv)
    try:
        repo = gate.root_path(args.repo)
        # A subdirectory of the checkout still names the whole checkout, which candidates must stay outside.
        repo = gate.root_path(Path(gate.git(repo, "rev-parse", "--show-toplevel").decode().strip()))
        print(json.dumps(assemble(repo, args.commit, args.exe, args.worker, args.models, args.output)))
    except gate.ERRORS as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
