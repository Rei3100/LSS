"""JSON-lines stdio service. Only the reader thread accepts new requests."""
from __future__ import annotations

import json
import logging
from queue import Queue
from threading import Lock, Thread

from an_separation import __version__
from an_separation.control import Cancelled, JobControl

VERSION = 1
log = logging.getLogger(__name__)


def serve(reader, writer, run_job=None):
    pending = Queue()
    state_lock = Lock()
    output_lock = Lock()
    active = None

    def emit(id_, type_, **data):
        line = json.dumps({"v": VERSION, "id": id_, "type": type_, **data},
                          ensure_ascii=True, allow_nan=False, separators=(",", ":"))
        with output_lock:
            writer.write(line + "\n")
            writer.flush()

    def error(id_, code, message):
        emit(id_, "result", status="error", code=code, message=message)

    def read_requests():
        nonlocal active
        try:
            for line in reader:
                try:
                    request = json.loads(line.decode("utf-8"))
                except (ValueError, UnicodeError):
                    error(None, "invalid_request", "Expected one UTF-8 JSON object per line")
                    continue
                if not isinstance(request, dict):
                    error(None, "invalid_request", "Expected a JSON object")
                    continue
                id_ = request.get("id")
                if not isinstance(id_, str) or not id_.strip():
                    error(None, "invalid_request", "id must be a nonblank string")
                    continue
                if type(request.get("v")) is not int or request["v"] != VERSION:
                    error(id_, "unsupported_version", f"Expected protocol version {VERSION}")
                    continue
                op = request.get("op")
                if op in ("ping", "version"):
                    emit(id_, "result", status="ok", version=__version__, protocol_version=VERSION)
                elif op == "probe" and run_job is None:
                    from an_separation.audio_input import InvalidInput, ProbeUnavailable, probe_video

                    try:
                        facts = probe_video(request.get("input"))
                    except ProbeUnavailable as exc:
                        error(id_, "probe_unavailable", str(exc))
                    except InvalidInput as exc:
                        error(id_, "invalid_input", str(exc))
                    except (OSError, ValueError):
                        error(id_, "invalid_input", "Could not inspect the video file")
                    else:
                        emit(id_, "result", status="ok", **facts)
                elif op == "cancel":
                    with state_lock:
                        if active is not None and active[0] == id_:
                            active[1].cancel()
                elif op == "extract" and run_job is not None:
                    with state_lock:
                        if active is not None:
                            error(id_, "busy", "An extraction is already active")
                        else:
                            control = JobControl()
                            active = id_, control
                            pending.put((id_, request, control))
                else:
                    error(id_, "invalid_request", "Unknown operation")
        finally:
            pending.put(None)

    Thread(target=read_requests, name="separation-stdin", daemon=True).start()
    while (work := pending.get()) is not None:
        id_, request, control = work
        try:
            data = run_job(request, control, lambda event: emit(id_, "progress", **event))
            result = {"status": "ok", **data}
        except Cancelled:
            result = {"status": "cancelled", "items": []}
        except Exception as exc:
            try:
                control.checkpoint()
            except Cancelled:
                result = {"status": "cancelled", "items": []}
            else:
                log.exception("Extraction failed")
                result = {"status": "error", "code": _error_code(exc), "message": str(exc) or type(exc).__name__}
        with state_lock:
            emit(id_, "result", **result)
            active = None


def _error_code(exc):
    from an_separation.audio_input import InvalidInput
    from an_separation.extract import ExtractionError
    from an_separation.gpu_lease import GpuLeaseUnavailableError
    from an_separation.infer import InvalidSeparationOutputError
    from an_separation.job import InvalidJob, PublicationError
    from an_separation.models import ModelAssetError
    from an_separation.presence import InvalidInputSignalError
    from an_separation.runtime import RuntimeUnavailableError

    for types, code in (
        (InvalidJob, "invalid_job"),
        ((InvalidInput, InvalidInputSignalError), "invalid_input"),
        ((GpuLeaseUnavailableError, RuntimeUnavailableError), "gpu_unavailable"),
        (ModelAssetError, "model_unavailable"),
        ((InvalidSeparationOutputError, ExtractionError), "invalid_separation_output"),
        (PublicationError, "publication_failed"),
    ):
        if isinstance(exc, types):
            return code
    return "sound_extraction_failed"
