"""Apple Silicon conformance tests. Build with make -C macos lib first."""
from dataclasses import replace
import os
import platform

import numpy as np
import pytest

from expert_forecast.forecaster import Forecaster
from expert_forecast.macos import LIBRARY, MacForecaster
from expert_forecast.simulate import MODEL, SAMPLE
from expert_forecast.trace import Trace


native = pytest.mark.skipif(platform.system() != "Darwin" or platform.machine() != "arm64" or not LIBRARY.is_file(),
                            reason="requires Apple Silicon and make -C macos lib")


@pytest.fixture(scope="module")
def sample():
    return Trace.load(SAMPLE)


@native
@pytest.mark.parametrize("backend", ["accelerate", "metal"])
def test_sequence_matches_numpy(sample, backend):
    ref = Forecaster.load(MODEL)
    with MacForecaster(MODEL, backend) as mac:
        assert mac.backend.lower().startswith(backend)
        with pytest.raises(RuntimeError, match="Observe"):
            mac.forecast()
        peak = np.zeros(4)
        full = os.environ.get("MF_FULL_PARITY") == "1"
        for i in range(sample.n_windows if full else 36):
            window = sample.window(i)
            if not full:
                if i == 7:
                    window.hidden = None
                if i == 9:
                    window.new_request = True
                    window.hidden = np.zeros_like(window.hidden)
                if i == 18:
                    window.used, window.counts = window.used[:0], window.counts[:0]
            ref.update(window)
            mac.update(window)
            y = mac.forecast()
            assert y.shape == (24576, 4) and y.dtype == np.float32
            peak = np.maximum(peak, np.abs(ref.forecast() - y).max(axis=0))
        print(backend, "max absolute error by range", peak)
        np.testing.assert_array_less(peak, [3e-5, 5e-5, 1e-4, 3e-4])
    mac.close()
    with pytest.raises(RuntimeError, match="closed"):
        mac.update(sample.window(0))
    with pytest.raises(RuntimeError, match="closed"):
        mac.forecast()


@native
def test_invalid_inputs_do_not_advance_history(sample):
    w = sample.window(0)
    with MacForecaster(MODEL, "auto") as mac:
        assert mac.backend.startswith(("Metal", "Accelerate"))
        for bad in [replace(w, rows=0), replace(w, rows=256),
                    replace(w, used=np.array([-1]), counts=np.array([1])),
                    replace(w, used=np.array([65536]), counts=np.array([1])),
                    replace(w, used=np.array([1, 1]), counts=np.array([1, 1])),
                    replace(w, used=w.used[::-1]), replace(w, counts=w.counts[1:]),
                    replace(w, counts=np.zeros_like(w.counts)), replace(w, hidden=np.zeros(2561)),
                    replace(w, hidden=np.full(2560, np.nan))]:
            with pytest.raises(ValueError):
                mac.update(bad)
        mac.update(w)
        ref = Forecaster.load(MODEL)
        ref.update(w)
        np.testing.assert_allclose(mac.forecast(), ref.forecast(), atol=3e-4)


@native
def test_bad_model(tmp_path):
    from pathlib import Path
    data = bytearray(Path(MODEL).read_bytes())
    path = tmp_path / "damaged.bin"
    path.write_bytes(data[:8])
    with pytest.raises(ValueError, match="Incomplete"):
        MacForecaster(path)
    path.write_bytes(data + b"x")
    with pytest.raises(ValueError, match="Unexpected data"):
        MacForecaster(path)
    data[-1] ^= 1
    path.write_bytes(data)
    with pytest.raises(ValueError, match="SHA-256"):
        MacForecaster(path)


def test_training_device(monkeypatch):
    torch = pytest.importorskip("torch")
    from expert_forecast.train import training_device
    for cuda, mps, expected in [(True, True, "cuda"), (False, True, "mps"), (False, False, "cpu")]:
        monkeypatch.setattr(torch.cuda, "is_available", lambda: cuda)
        monkeypatch.setattr(torch.backends.mps, "is_available", lambda: mps)
        assert training_device() == expected
        assert training_device("cpu") == "cpu"


def test_mps_training_validation(tmp_path):
    torch = pytest.importorskip("torch")
    if not torch.backends.mps.is_available():
        pytest.skip("Apple MPS unavailable")
    from expert_forecast.net import ForecastNet
    from expert_forecast.synthetic import make_trace
    from expert_forecast.train import train
    trace = make_trace(1500)
    net = ForecastNet(4, 32, 32, embed_dim=8, width=16)
    ranks = np.zeros(trace.n_pairs, dtype=np.float32)
    train([("test", trace, 0, 1500, 1200)], ranks, tmp_path, warm=16,
          steps=2, eval_every=2, device="mps", net=net)
    assert (tmp_path / "best.pt").is_file()
