"""Exercise the real CLI and job boundary with fake inference."""
from pathlib import Path
import os
import sys
import time

import numpy as np
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from an_separation import audioset, job, plan
from an_separation.__main__ import main
from an_separation.gpu_lease import NoOpLease


class Workspace:
    def __init__(self, source, folder, *, models, progress, checkpoint):
        self.source, self.rate = sf.read(source, dtype="float32", always_2d=True)
        self.checkpoint = checkpoint
        self.progress = progress
        self.used = {"test_separator": {"provider": "fake"}}

    def prepare(self, expressions):
        print("Fake separator diagnostic", flush=True)
        os.write(1, b"Fake native diagnostic\n")

    def audio(self, node):
        self.checkpoint()
        if node == plan.SOURCE:
            return self.source
        if node.get("stem") == "piano":
            mode = os.environ.get("AN_SEPARATION_TEST_MODE")
            if mode in {"cancel", "error"}:
                self.progress({"phase": "separating", "provider": "fake-piano"})
                if mode == "error":
                    raise RuntimeError("Injected inference failure")
                deadline = time.monotonic() + 15
                while time.monotonic() < deadline:
                    self.checkpoint()
                    time.sleep(0.01)
                raise RuntimeError("Test cancellation never arrived")
        if node.get("prompt") == "rain" and os.environ.get("AN_SEPARATION_TEST_MODE") != "held":
            return self.source * 0.5
        return np.zeros_like(self.source)

    def frame_probabilities(self, items):
        mode = os.environ.get("AN_SEPARATION_TEST_MODE")
        frames = int(np.ceil(len(self.source) / self.rate * 25))
        return {
            (plan.canonical(node), prompt): np.full(
                frames, 0.9 if prompt == "rain" and (
                    node == plan.SOURCE or (node.get("prompt") == "rain" and mode != "held")
                ) else 0.01, dtype=np.float32)
            for node, prompt in items
        }

    def release_text_engine(self):
        pass


class Tagger:
    def __init__(self, weights, *, checkpoint):
        self.checkpoint = checkpoint

    def seconds(self, audio, rate):
        self.checkpoint()
        tags = np.zeros((int(np.ceil(len(audio) / rate)), len(audioset.LABELS)), dtype=np.float32)
        if np.abs(audio).max() > 0:
            tags[:, audioset.INDEX["Music"]] = 0.6
            tags[:, audioset.INDEX["Rain"]] = 0.6
        return tags

    def close(self):
        pass


if __name__ == "__main__":
    original = job.ExtractionJob
    job.ExtractionJob = lambda registry: original(registry, lease=NoOpLease(), workspace=Workspace,
                                                  tagger=Tagger, runtime_probe=lambda: None)
    from an_separation.models import ModelRegistry

    original_load = ModelRegistry.__init__

    def load(registry, directory):
        original_load(registry, directory, directory / "fixture.toml")

    ModelRegistry.__init__ = load
    raise SystemExit(main())
