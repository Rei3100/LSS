"""Run one offline extraction and publish its audio at a single commit point."""
from __future__ import annotations

from contextlib import ExitStack
import hashlib
from importlib import metadata
import json
import math
import os
import platform
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import soundfile as sf

from an_separation import __version__, extract, intent, interpret, plan, presence, verify
from an_separation.audio_input import InputHeld, InvalidInput, prepare_input
from an_separation.gpu_lease import LeaseProvider, WindowsMutexLease
from an_separation.models import ModelRegistry
from an_separation.runtime import RuntimeUnavailableError
from an_separation import verification


class InvalidJob(ValueError):
    pass


class PublicationError(OSError):
    pass


def _digest(path: Path, checkpoint, progress=None) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        total = os.fstat(stream.fileno()).st_size
        completed = 0
        while data := stream.read(4 << 20):
            checkpoint()
            digest.update(data)
            completed += len(data)
            if progress is not None:
                progress(completed, total)
    return digest.hexdigest()


def _recipe_id(payload: dict) -> str:
    data = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(data.encode("utf-8")).hexdigest()


def _check_cuda():
    try:
        import torch

        if not torch.cuda.is_available():
            raise RuntimeUnavailableError("CUDA device 0 is unavailable")
        torch.empty(1, device="cuda:0")
    except (ImportError, OSError, RuntimeError) as exc:
        raise RuntimeUnavailableError(f"Cannot initialize CUDA device 0: {exc}") from exc


def _request_values(request: dict) -> tuple[Path, Path, list[str]]:
    paths = []
    for name in ("input", "output_dir"):
        value = request.get(name)
        if not isinstance(value, str) or "\0" in value or not Path(value).is_absolute():
            raise InvalidJob(f"{name} must be an absolute path")
        paths.append(Path(value))
    source, destination = paths
    if not source.is_file():
        raise InvalidInput("Input must be a readable local file")
    if os.path.lexists(destination):
        raise InvalidJob("output_dir must be a fresh path")
    if not destination.parent.is_dir() or destination.name in {"", ".", ".."}:
        raise InvalidJob("The parent of output_dir must already exist")
    sounds = request.get("sounds")
    if (not isinstance(sounds, list) or not 1 <= len(sounds) <= 12
            or not all(isinstance(sound, str) and sound.strip() for sound in sounds)):
        raise InvalidJob("sounds must contain 1 to 12 nonblank strings")
    return source, destination, [sound.strip() for sound in sounds]


def _item(request, status: str, **details) -> dict:
    item = {"text": request.text, "label": request.label, "status": status, "files": [], **details}
    if request.heard_as:
        item["heard_as"] = list(request.heard_as)
    if request.suggestions:
        item["suggestions"] = list(request.suggestions)
    return item


def _serialize(path: Path, audio: np.ndarray, rate: int, source_subtype: str) -> dict:
    if not np.isfinite(audio).all():
        raise extract.ExtractionError("Output contains non-finite samples")
    peak = float(np.max(np.abs(audio), initial=0))
    shift = max(0, math.ceil(math.log2(peak))) if peak > 0 else 0
    subtype = "PCM_16" if source_subtype == "PCM_16" and shift == 0 else "PCM_24"
    limit = 1.0 - 2.0 ** (-15 if subtype == "PCM_16" else -23)
    if float(audio.max(initial=0)) * 2.0 ** -shift > limit:
        shift += 1
        subtype = "PCM_24"
    if shift:
        audio = audio * 2.0 ** -shift
    sf.write(path, audio, rate, format="FLAC", subtype=subtype)
    return {"subtype": subtype, "headroom_shift": shift}


class ExtractionJob:
    def __init__(self, registry: ModelRegistry, *, lease: LeaseProvider | None = None, workspace=None, tagger=None,
                 runtime_probe=_check_cuda):
        self.registry = registry
        self.lease = lease if lease is not None else WindowsMutexLease()
        self.workspace = workspace if workspace is not None else extract.Workspace
        self.tagger = tagger if tagger is not None else verify.Tagger.load
        self.runtime_probe = runtime_probe
        self.implementation_sha256 = _recipe_id({
            path.name: hashlib.sha256(path.read_bytes()).hexdigest()
            for path in Path(__file__).parent.glob("*.py")
        })

    def __call__(self, raw_request, control, progress):
        checkpoint = control.checkpoint

        def report(phase, **details):
            progress({"phase": phase, **details})

        checkpoint()
        source, destination, sounds = _request_values(raw_request)
        report("preparing_input")
        initial_hash = _digest(source, checkpoint, lambda done, total: report(
            "hashing_input", completed_bytes=done, total_bytes=total))
        with TemporaryDirectory(prefix=".an-separation-", dir=destination.parent, ignore_cleanup_errors=True) as folder:
            scratch = Path(folder)
            staged = scratch / "publish"
            staged.mkdir()
            def finish(items, provenance):
                if _digest(source, checkpoint) != initial_hash:
                    raise InvalidInput("Input changed during extraction")
                provenance["recipe_id"] = _recipe_id(provenance)
                result = {"input_sha256": initial_hash, "items": items, "provenance": provenance}
                _recipe_id(result)  # Validate the complete JSON payload before publishing its files.

                def publish():
                    try:
                        if os.path.lexists(destination):
                            raise FileExistsError(destination)
                        staged.rename(destination)
                    except OSError as exc:
                        raise PublicationError("Could not publish to a fresh output_dir") from exc

                report("publishing")
                control.commit(publish)
                return result

            provenance = {
                "worker_version": __version__,
                "implementation_sha256": self.implementation_sha256,
            }
            try:
                decoded, preparation, stream = prepare_input(source, scratch, checkpoint)
            except InputHeld as held:
                reason = str(held)
                provenance.update(input_preparation="ffprobe_held", input_hold_reason=reason, requests=sounds)
                return finish([
                    {"text": sound, "label": sound, "status": "held", "reason": reason, "files": []}
                    for sound in sounds
                ], provenance)

            assets = self.registry.for_job(checkpoint)
            info = sf.info(decoded)
            if info.channels not in (1, 2):
                raise InvalidInput("Input must have one or two audio channels")
            report("validating_input_signal")
            signal = presence.inspect_signal(decoded, checkpoint)

            with ExitStack() as resources:
                acquired = False

                def before_gpu():
                    nonlocal acquired
                    checkpoint()
                    if not acquired:
                        resources.enter_context(self.lease.acquire(0, checkpoint=checkpoint, on_wait=lambda: report(
                            "checking_runtime", waiting_for_gpu=True, device_index=0)))
                        self.runtime_probe()
                        acquired = True

                reader = interpret.Interpreter(models=assets, before_gpu=before_gpu)
                try:
                    requests = intent.parse(sounds, reader)
                finally:
                    reader.close()
                items = {}
                pending = []
                for index, request in enumerate(requests):
                    if not request.supported:
                        reason = request.reason or "unknown_words"
                        unavailable = reason == "unknown_words" and reader.unavailable is not None
                        items[index] = _item(request, "held" if unavailable else "unsupported",
                                             reason="reader_unavailable" if unavailable else reason,
                                             unknown=list(request.unknown))
                    elif signal.exactly_silent:
                        items[index] = _item(request, "none", reason="exact_digital_silence",
                                             decision=signal.zero_result())
                    else:
                        pending.append((index, request))
                engines = {}
                if pending:
                    tag_weights = assets.resolve("panns_cnn14")
                    report("checking_runtime")
                    before_gpu()
                    workspace = self.workspace(decoded, scratch / "nodes", models=assets, progress=progress,
                                               checkpoint=checkpoint)
                    resources.callback(workspace.release_text_engine)
                    items.update(self._extract(workspace, tag_weights, pending, checkpoint, report, staged, info.subtype))
                    engines = workspace.used

            result_items = [items[index] for index in range(len(requests))]
            provenance.update({
                "model_manifest_sha256": self.registry.sha256,
                "verification_policy": verify.policy_revision()["policy_id"],
                "engines_used": {
                    "models": assets.used,
                    "inference": engines,
                },
                "input_preparation": preparation,
                "serialization": "full_length_flac_with_power_of_two_headroom_v1",
                "requests": [request.identity() for request in requests],
                "interpretations": reader.records,
                "runtime": _versions(),
            })
            if stream is not None:
                provenance["input_audio_stream"] = stream
            return finish(result_items, provenance)

    def _extract(self, workspace, tag_weights, pending, checkpoint, report, staged, source_subtype):
        tagger = self.tagger(tag_weights, checkpoint=checkpoint)
        try:
            kind = verify.source_kind(tagger.seconds(workspace.audio(plan.SOURCE), workspace.rate))
        finally:
            tagger.close()

        open_parents, parent_evidence = verification._open_parents(workspace, kind, pending)
        routes = {index: plan.route(request, kind, open_parents=open_parents) for index, request in pending}
        removals = {index: plan.removal_targets(request, kind, open_parents=open_parents)
                    for index, request in pending if request.operation == "remove"}
        candidates = {index: route for index, route in routes.items() if index not in removals}
        candidates.update({(index, number): target for index, targets in removals.items()
                           for number, target in enumerate(targets)})
        workspace.prepare([route.expression for route in candidates.values()])
        frames = verification._route_frames(workspace, candidates)

        items = {}
        tagger = self.tagger(tag_weights, checkpoint=checkpoint)
        try:
            for index, request in pending:
                checkpoint()
                route = routes[index]
                details = {"kind": kind, "route": route.expression}
                removal = None
                if index in removals:
                    target_frames = [frames.get((index, number)) for number in range(len(removals[index]))]
                    output, removal = verification._remove_verified(
                        workspace, removals[index], target_frames, tagger, request.window)
                    if output is None:
                        items[index] = _item(request, "held", reason="removal_not_verified", decision=removal, **details)
                        continue
                    decision = verify.decide(output, workspace.audio(plan.SOURCE), workspace.rate,
                                             classes=(), family="remainder", tags=None)
                else:
                    output, decision = verification._target_decision(
                        workspace, route, frames.get(index), tagger, request.window)

                details["decision"] = decision.summary()
                if removal is not None:
                    details["decision"]["removal"] = removal
                    details["removal_status"] = removal["outcome"]
                evidence = {cid: parent_evidence[cid] for cid in (atom.concept.id for atom in request.atoms)
                            if cid in parent_evidence}
                if evidence:
                    details["decision"]["parents"] = evidence
                if decision.outcome == "not_extracted":
                    items[index] = _item(request, "held", reason="heard_but_not_extracted", **details)
                elif not decision.present:
                    items[index] = _item(request, "none", reason="verified_absent", **details)
                else:
                    if removal is None:
                        output = verify.apply_keep(output, workspace.rate, decision.keep, decision.keep_frames)
                    label = intent.label_safe(request.label)[:72].rstrip(" .") or "sound"
                    name = f"{index + 1:02d}-{label}.flac"
                    report("writing_outputs", stem=label)
                    details["serialization"] = _serialize(staged / name, output, workspace.rate, source_subtype)
                    items[index] = _item(request, "done", files=[name], **details)
        finally:
            tagger.close()
        return items


def _versions():
    versions = {"python": platform.python_version()}
    for name in ("numpy", "scipy", "soundfile", "torch", "torchaudio", "librosa"):
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            continue
    return versions
