from __future__ import annotations

import argparse
import ctypes
import logging
import os
from pathlib import Path
import sys

from an_separation import __version__


def main(argv=None):
    parser = argparse.ArgumentParser(description="Offline audio-next separation worker")
    startup = parser.add_mutually_exclusive_group(required=True)
    startup.add_argument("--models-dir", type=Path, help="Local directory of pinned model artifacts")
    startup.add_argument("--probe-only", action="store_true", help="Inspect streams without loading inference libraries")
    parser.add_argument("--version", action="version", version=__version__)
    options = parser.parse_args(argv)

    sys.stdout.flush()
    protocol_fd = os.dup(sys.stdout.fileno())
    with os.fdopen(protocol_fd, "w", encoding="utf-8", newline="\n") as protocol:
        os.dup2(sys.stderr.fileno(), sys.stdout.fileno())
        if os.name == "nt":
            # Some native providers write to the Windows standard handle directly.
            from ctypes import wintypes
            import msvcrt

            set_handle = ctypes.WinDLL("kernel32", use_last_error=True).SetStdHandle
            set_handle.argtypes = [wintypes.DWORD, wintypes.HANDLE]
            set_handle.restype = wintypes.BOOL
            if not set_handle(-11, msvcrt.get_osfhandle(sys.stderr.fileno())):
                raise ctypes.WinError(ctypes.get_last_error())
        sys.stdout = sys.stderr
        logging.basicConfig(stream=sys.stderr, level=logging.INFO)

        from an_separation.protocol import serve

        if options.probe_only:
            serve(sys.stdin.buffer, protocol)
            return 0

        from an_separation.job import ExtractionJob
        from an_separation.models import ModelRegistry

        preload_native_libraries()
        serve(sys.stdin.buffer, protocol, ExtractionJob(ModelRegistry(options.models_dir)))
    return 0


def preload_native_libraries():
    """Load native libraries before the stdin reader thread starts.

    When the parent keeps stdin open, the reader thread holds a synchronous read on the
    pipe. Loading OpenBLAS (scipy) afterwards deadlocks in its DLL initialisation on
    Windows, so the worker loads these libraries while no read is pending.
    """
    import importlib

    for name in ("numpy", "scipy.linalg", "scipy.signal", "soundfile", "torch"):
        try:
            importlib.import_module(name)
        except ImportError:
            # Test environments run without the inference extras.
            pass


if __name__ == "__main__":
    raise SystemExit(main())
