"""Golden Oracle: the upstream C chain (``jfit.c``) compiled as a native library.

This is the only reference the simulated engine is allowed to be judged
against.  The C file is compiled unmodified from the read-only upstream
checkout; nothing here re-implements or "fixes" it.

Compiled once into ``.cache/`` and cached by source digest.
"""

from __future__ import annotations

import ctypes
import hashlib
import os
import platform
import shutil
import subprocess
from pathlib import Path

import numpy as np

from . import paths

# Mirrors of the exported constants in jfit.c.
JF_NP = 148
JF_NK = 140
JF_NTONE = 2048
JF_NDX_CAM, JF_NDX_GREY, JF_NDX_HSV = 2720, 340, 297
JF_NHSV = 144                              # jf_hsv_samples writes 144 points (JF_NHSV)
JF_NDX = JF_NDX_CAM + JF_NDX_GREY + JF_NDX_HSV

FLOAT_P = ctypes.POINTER(ctypes.c_float)


def _library_path() -> Path:
    paths.require(paths.JFIT_HOST_C)
    digest = hashlib.sha256(paths.JFIT_HOST_C.read_bytes()).hexdigest()[:16]
    suffix = ".dylib" if platform.system() == "Darwin" else ".so"
    paths.CACHE.mkdir(parents=True, exist_ok=True)
    return paths.CACHE / f"jfit_host-{digest}{suffix}"


def build(force: bool = False) -> Path:
    """Compile ``jfit_host.c`` (which #includes ``jfit.c``) into a shared library."""
    out = _library_path()
    if out.is_file() and not force:
        return out
    compiler = os.environ.get("CC") or shutil.which("clang") or shutil.which("gcc") or "clang"
    tmp = out.with_suffix(out.suffix + ".tmp")
    cmd = [compiler, "-O2", "-shared", "-fPIC", "-o", str(tmp), str(paths.JFIT_HOST_C), "-lm"]
    subprocess.run(cmd, check=True, capture_output=True)
    tmp.replace(out)
    return out


class Oracle:
    """ctypes façade over every ``jf_host_*`` entry point in ``jfit_host.c``."""

    def __init__(self, force_build: bool = False):
        self.path = build(force_build)
        lib = ctypes.CDLL(str(self.path))
        self._lib = lib

        lib.jf_host_dense.argtypes = [ctypes.c_int]
        lib.jf_host_dense.restype = None

        lib.jf_host_lab.argtypes = [FLOAT_P, FLOAT_P, ctypes.c_uint32, FLOAT_P, FLOAT_P]
        lib.jf_host_lab.restype = ctypes.c_int

        fit_sig = [FLOAT_P, FLOAT_P, ctypes.c_uint32, FLOAT_P, FLOAT_P, FLOAT_P,
                   ctypes.c_uint32, ctypes.POINTER(ctypes.c_uint32)]
        for name in ("jf_host_fit", "jf_host_direct", "jf_host_untied"):
            fn = getattr(lib, name)
            fn.argtypes = fit_sig
            fn.restype = ctypes.c_float

        lib.jf_host_untied_k.argtypes = fit_sig + [ctypes.c_int]
        lib.jf_host_untied_k.restype = ctypes.c_float

        lib.jf_host_hsv.argtypes = [FLOAT_P]
        lib.jf_host_hsv.restype = None
        lib.jf_host_dense_samples.argtypes = [FLOAT_P]
        lib.jf_host_dense_samples.restype = None
        lib.jf_host_ndx.argtypes = []
        lib.jf_host_ndx.restype = ctypes.c_uint32

        lib.jf_host_packed_lab.argtypes = [ctypes.c_char_p, ctypes.c_uint32, FLOAT_P, FLOAT_P]
        lib.jf_host_packed_lab.restype = None
        lib.jf_host_packed_cost.argtypes = [ctypes.c_char_p, ctypes.c_uint32, FLOAT_P, FLOAT_P, FLOAT_P]
        lib.jf_host_packed_cost.restype = ctypes.c_double

        lib.jf_host_normal.argtypes = [FLOAT_P, ctypes.c_int, FLOAT_P, ctypes.c_uint32, FLOAT_P,
                                       FLOAT_P, FLOAT_P, ctypes.POINTER(ctypes.c_double),
                                       ctypes.POINTER(ctypes.c_double)]
        lib.jf_host_normal.restype = ctypes.c_double

    # -- sample sets -----------------------------------------------------
    def ndx(self) -> int:
        return int(self._lib.jf_host_ndx())

    def dense_samples(self) -> np.ndarray:
        xs = np.empty((JF_NDX, 3), np.float32)
        self._lib.jf_host_dense_samples(xs.ctypes.data_as(FLOAT_P))
        return xs

    def hsv_samples(self) -> np.ndarray:
        xs = np.empty((JF_NHSV, 3), np.float32)
        self._lib.jf_host_hsv(xs.ctypes.data_as(FLOAT_P))
        return xs

    def dense(self, on: bool) -> None:
        """Force every sample into the Jacobian (test-only switch in jfit.c)."""
        self._lib.jf_host_dense(1 if on else 0)

    # -- the chain -------------------------------------------------------
    def lab(self, P, base_tone, xs) -> np.ndarray:
        """``jf_host_lab``: tone built from P's 27 knots + base_tone, then the chain."""
        P = np.ascontiguousarray(P, np.float32).reshape(JF_NP)
        tone = np.ascontiguousarray(base_tone, np.float32).reshape(3, JF_NTONE)
        xs = np.ascontiguousarray(xs, np.float32).reshape(-1, 3)
        out = np.empty_like(xs)
        self._lib.jf_host_lab(P.ctypes.data_as(FLOAT_P), tone.ctypes.data_as(FLOAT_P),
                              len(xs), xs.ctypes.data_as(FLOAT_P), out.ctypes.data_as(FLOAT_P))
        return out

    def packed_lab(self, payload: bytes, xs) -> np.ndarray:
        """``jf_host_packed_lab``: the chain on a payload's packed hardware tables."""
        xs = np.ascontiguousarray(xs, np.float32).reshape(-1, 3)
        out = np.empty_like(xs)
        self._lib.jf_host_packed_lab(bytes(payload), len(xs),
                                     xs.ctypes.data_as(FLOAT_P), out.ctypes.data_as(FLOAT_P))
        return out

    def packed_cost(self, payload: bytes, xs, want, w) -> float:
        xs = np.ascontiguousarray(xs, np.float32).reshape(-1, 3)
        want = np.ascontiguousarray(want, np.float32).reshape(-1, 3)
        w = np.ascontiguousarray(w, np.float32).reshape(-1)
        return float(self._lib.jf_host_packed_cost(bytes(payload), len(xs),
                                                   xs.ctypes.data_as(FLOAT_P),
                                                   want.ctypes.data_as(FLOAT_P),
                                                   w.ctypes.data_as(FLOAT_P)))

    # -- the fit ---------------------------------------------------------
    def _fit(self, name, P, base_tone, xs, want, w, iters=None, knee=None):
        P = np.ascontiguousarray(P, np.float32).reshape(JF_NP).copy()
        tone = np.ascontiguousarray(base_tone, np.float32).reshape(3, JF_NTONE)
        xs = np.ascontiguousarray(xs, np.float32).reshape(-1, 3)
        want = np.ascontiguousarray(want, np.float32).reshape(-1, 3)
        w = np.ascontiguousarray(w, np.float32).reshape(-1)
        evals = np.zeros(2, np.uint32)
        fn = getattr(self._lib, name)
        args = [P.ctypes.data_as(FLOAT_P), tone.ctypes.data_as(FLOAT_P), len(xs),
                xs.ctypes.data_as(FLOAT_P), want.ctypes.data_as(FLOAT_P), w.ctypes.data_as(FLOAT_P),
                0 if iters is None else iters, evals.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32))]
        if knee is not None:
            args.append(knee)
        cost = float(fn(*args))
        return cost, P, (int(evals[0]), int(evals[1]))

    def fit(self, P, base_tone, xs, want, w, iters=None):
        return self._fit("jf_host_fit", P, base_tone, xs, want, w, iters)

    def direct(self, P, base_tone, xs, want, w, iters=None):
        return self._fit("jf_host_direct", P, base_tone, xs, want, w, iters)

    def untied(self, P, base_tone, xs, want, w, iters=None, knee=True):
        return self._fit("jf_host_untied_k", P, base_tone, xs, want, w, iters, 1 if knee else 0)

    def normal(self, P, untied, base_tone, xs, want, w):
        """Cost, gradient J^T r and cost-only from the Gauss-Newton normal equations."""
        P = np.ascontiguousarray(P, np.float32).reshape(JF_NP)
        tone = np.ascontiguousarray(base_tone, np.float32).reshape(3, JF_NTONE)
        xs = np.ascontiguousarray(xs, np.float32).reshape(-1, 3)
        want = np.ascontiguousarray(want, np.float32).reshape(-1, 3)
        w = np.ascontiguousarray(w, np.float32).reshape(-1)
        nf = {0: 131, 1: 140, 2: 148}[untied]
        g = np.zeros(nf, np.float64)
        cost_only = ctypes.c_double(0.0)
        c = self._lib.jf_host_normal(P.ctypes.data_as(FLOAT_P), int(untied),
                                     tone.ctypes.data_as(FLOAT_P), len(xs),
                                     xs.ctypes.data_as(FLOAT_P), want.ctypes.data_as(FLOAT_P),
                                     w.ctypes.data_as(FLOAT_P),
                                     g.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                                     ctypes.byref(cost_only))
        return float(c), g, float(cost_only.value)


_DEFAULT: Oracle | None = None


def default() -> Oracle:
    global _DEFAULT
    if _DEFAULT is None:
        _DEFAULT = Oracle()
    return _DEFAULT
