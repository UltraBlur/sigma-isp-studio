#!/usr/bin/env python3
"""M1 benchmark: parity against the C Golden Oracle, and timing.

Writes ``artifacts/m1_parity.json`` and prints the table recorded in PROGRESS.md.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from core import isp_hw, isp_numpy, isp_params as K, oracle, synth  # noqa: E402


def de76(a, b):
    return np.sqrt(np.sum((np.asarray(a) - np.asarray(b)) ** 2, axis=-1))


def cases():
    rng = np.random.default_rng(20261207)
    tied = synth.random_legal_params(rng)
    tied[9:18] = tied[0:9]
    extreme = synth.random_legal_params(rng, hue_span=13.0, matrix_span=0.12, curve_span=0.12)
    out = {
        "neutral": synth.identity_hardware(),
        "tied": K.quantise(tied, K.linear_base_tone()),
        "untied": K.quantise(synth.random_legal_params(rng), K.linear_base_tone()),
        "cknee": K.quantise(synth.random_legal_params(rng, knee=True), K.linear_base_tone()),
        "ceq-extreme": K.quantise(extreme, K.linear_base_tone()),
    }
    for hw in out.values():
        hw["shift"] = 0
    return {name: K.payload(hw) for name, hw in out.items()}


def main() -> int:
    orc = oracle.default()
    rng = np.random.default_rng(99)
    n = 10000
    xs = np.concatenate([rng.random((n // 2, 3)),
                         orc.dense_samples().astype(np.float64)[: n - n // 2]]).astype(np.float32)

    rows = {}
    for name, pay in cases().items():
        t0 = time.perf_counter()
        want = orc.packed_lab(pay, xs)
        t_oracle = time.perf_counter() - t0
        t0 = time.perf_counter()
        got = isp_numpy.packed_lab(pay, xs)
        t_numpy = time.perf_counter() - t0
        t0 = time.perf_counter()
        hw = isp_hw.packed_lab(pay, xs)
        t_hw = time.perf_counter() - t0

        d_np = np.abs(got - want)
        d_hw = np.abs(hw - want)
        e_np, e_hw = de76(got, want), de76(hw, want)
        rows[name] = {
            "numpy_max_abs_lab": float(d_np.max()),
            "numpy_mean_de76": float(e_np.mean()),
            "numpy_p95_de76": float(np.percentile(e_np, 95)),
            "hw_max_abs_lab": float(d_hw.max()),
            "hw_mean_de76": float(e_hw.mean()),
            "hw_p95_de76": float(np.percentile(e_hw, 95)),
            "ms_oracle": round(1000 * t_oracle, 1),
            "ms_numpy": round(1000 * t_numpy, 1),
            "ms_hw": round(1000 * t_hw, 1),
        }

    print(f"{'payload':12s} {'numpy max':>10s} {'numpy dE76':>11s} {'hw max':>9s} {'hw dE76':>9s} {'ms':>6s}")
    for name, r in rows.items():
        print(f"{name:12s} {r['numpy_max_abs_lab']:10.2e} {r['numpy_mean_de76']:11.2e} "
              f"{r['hw_max_abs_lab']:9.2e} {r['hw_mean_de76']:9.2e} {r['ms_numpy']:6.1f}")

    out = ROOT / "artifacts"
    out.mkdir(exist_ok=True)
    (out / "m1_parity.json").write_text(json.dumps(
        {"samples": n, "oracle": str(orc.path), "rows": rows}, indent=2) + "\n")
    print(f"\nwrote {out / 'm1_parity.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
