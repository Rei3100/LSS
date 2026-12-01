"""The MSST adapter stages one input and enforces the configured output layout."""
from pathlib import Path
from types import SimpleNamespace
import sys

import numpy as np
import pytest
import soundfile as sf

from an_separation import infer


@pytest.mark.parametrize("bad_output", [None, "missing", "truncated"])
def test_staged_input_and_complete_stem_layout(tmp_path, monkeypatch, bad_output):
    source = tmp_path / "selected.wav"
    neighbor = tmp_path / "neighbor.wav"
    sf.write(source, np.full((8000, 2), 0.125), 8000)
    sf.write(neighbor, np.full((8000, 2), 0.25), 8000)
    original = {path: path.read_bytes() for path in (source, neighbor)}
    cfg = tmp_path / "config.yml"
    cfg.write_text("training:\n  instruments: [Vocals, Instrumental]\naudio:\n  sample_rate: 8000\n",
                   encoding="utf-8")
    seen = []

    def proc_folder(args):
        directory = Path(args["input_folder"])
        seen.append(directory)
        files = list(directory.iterdir())
        assert len(files) == 1 and files[0].read_bytes() == original[source]
        data, rate = sf.read(files[0])
        store = Path(args["store_dir"])
        sf.write(store / "Vocals.wav", data, rate)
        if bad_output != "missing":
            sf.write(store / "Instrumental.wav", data[:-1] if bad_output == "truncated" else data, rate)

    monkeypatch.setitem(sys.modules, "inference", SimpleNamespace(proc_folder=proc_folder))
    runtime = SimpleNamespace(provider="msst", device="cuda:0", to_dict=lambda: {"device": "cuda:0"})
    call = lambda: infer.msst_separate("bs_roformer", source, tmp_path / "fake.ckpt", cfg, "Vocals",
                                       tmp_path / "stems", runtime_revision=runtime)
    if bad_output is None:
        estimates, rate = call()
        assert rate == 8000
        np.testing.assert_array_equal(estimates, np.full((2, 8000), 0.125))
    else:
        with pytest.raises(infer.InvalidSeparationOutputError):
            call()
    assert len(seen) == 1 and not seen[0].exists()
    assert all(path.read_bytes() == data for path, data in original.items())
