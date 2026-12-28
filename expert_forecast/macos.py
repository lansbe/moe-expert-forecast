"""Python interface to the Apple Silicon forecaster. Build it with make -C macos lib."""
import ctypes as ct
import os
from pathlib import Path
import platform
import weakref

import numpy as np

from .modelfile import read_model

LIBRARY = Path(__file__).resolve().parents[1] / "macos" / "build" / "libMoEForecast.dylib"
_BACKENDS = {"auto": 0, "metal": 1, "accelerate": 2}
_FLOAT = ct.POINTER(ct.c_float)
_IDS = ct.POINTER(ct.c_uint16)
_COUNTS = ct.POINTER(ct.c_uint8)


def _library():
    if platform.system() != "Darwin" or platform.machine() != "arm64":
        raise RuntimeError("The native backend needs Apple Silicon. Use --backend numpy here.")
    if not LIBRARY.is_file():
        raise RuntimeError("Build the native library with: make -C macos lib")
    lib = ct.CDLL(os.fspath(LIBRARY))
    lib.mf_open.argtypes = [ct.c_char_p, ct.c_int]
    lib.mf_open.restype = ct.c_void_p
    lib.mf_close.argtypes = [ct.c_void_p]
    lib.mf_close.restype = None
    lib.mf_backend.argtypes = [ct.c_void_p]
    lib.mf_backend.restype = ct.c_char_p
    lib.mf_error.argtypes = []
    lib.mf_error.restype = ct.c_char_p
    lib.mf_step.argtypes = [ct.c_void_p, _IDS, _COUNTS, ct.c_size_t, ct.c_int, _FLOAT, ct.c_int]
    lib.mf_step.restype = _FLOAT
    return lib


class MacForecaster:
    """One session per stream, with the same update/forecast calls as the NumPy reference."""

    def __init__(self, path, backend="auto"):
        if backend not in _BACKENDS:
            raise ValueError(f"Unsupported Mac backend: {backend}")
        self._lib = _library()
        self._handle = self._lib.mf_open(os.fsencode(path), _BACKENDS[backend])
        if not self._handle:
            raise ValueError(self._lib.mf_error().decode())
        self._cleanup = weakref.finalize(self, self._lib.mf_close, self._handle)
        self.backend = self._lib.mf_backend(self._handle).decode()
        self.model = read_model(path)
        self._last = None

    def close(self):
        self._cleanup()
        self._handle = None
        self._last = None

    def __enter__(self):
        if not self._handle:
            raise RuntimeError("Session closed")
        return self

    def __exit__(self, *exc):
        self.close()

    def update(self, window):
        if not self._handle:
            raise RuntimeError("Session closed")
        ids, counts = np.asarray(window.used), np.asarray(window.counts)
        rows = int(window.rows)
        if (ids.ndim != 1 or counts.shape != ids.shape or not 1 <= rows <= 255 or
                ids.dtype.kind not in "iu" or counts.dtype.kind not in "iu" or
                np.any(ids < 0) or np.any(ids >= self.model.n_pairs) or
                np.any(counts < 1) or np.any(counts > rows)):
            raise ValueError("Invalid routing window")
        ids = np.ascontiguousarray(ids, np.uint16)
        counts = np.ascontiguousarray(counts, np.uint8)
        ctx = None
        if window.hidden is not None:
            hidden = np.ascontiguousarray(window.hidden, np.float32)
            if hidden.shape != (self.model.ctx_dim,):
                raise ValueError("Wrong hidden-state dimension")
            ctx = hidden.ctypes.data_as(_FLOAT)
        out = self._lib.mf_step(self._handle, ids.ctypes.data_as(_IDS), counts.ctypes.data_as(_COUNTS),
                                ids.size, rows, ctx, int(window.new_request))
        if not out:
            raise ValueError(self._lib.mf_error().decode())
        self._last = np.ctypeslib.as_array(out, shape=(self.model.n_pairs, 4)).copy()

    def forecast(self):
        if not self._handle:
            raise RuntimeError("Session closed")
        if self._last is None:
            raise RuntimeError("Observe a window before forecasting")
        return self._last
