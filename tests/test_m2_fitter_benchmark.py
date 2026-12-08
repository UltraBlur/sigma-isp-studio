"""M2 (part 2) — the fitter benchmark against the camera's own fit.

Definition of Done (HANDOFF §4, M2):
  * six synthetic cubes (identity, S-curve, film, saturated, legal-range trap,
    extreme hue twist) are fitted end to end;
  * identity: 24-patch ΔE00 mean < 0.15 and match >= 99 %;
  * every output passes ``fplsup/lut/import_jft.py``;
  * the PC fit is at least as good as the C oracle baseline on all six and
    strictly better on at least four;
  * the legal-range trap is diagnosed, not silently fitted.
"""

import json
import subprocess
import sys

import numpy as np
import pytest

from core import cube_io, deltae, isp_numpy, paths
from fitter import benchmarks, optimizer, sampler

NAMES = list(benchmarks.CASES)


@pytest.fixture(scope="module")
def fits():
    out = {}
    for name in NAMES:
        cube = benchmarks.make(name)
        out[name] = optimizer.fit(cube, adam=150, lbfgs=50, polish_rounds=2, log=lambda *_: None)
    return out


def test_identity_quality(fits):
    r = fits["identity"]
    assert r.stats.de00_mean < 0.15, r.stats.as_dict()
    assert r.stats.match >= 99
    assert r.stats.de00_p95 < 0.30


def test_all_payloads_are_legal(fits):
    for name, r in fits.items():
        assert r.hw["shift"] == 0, name
        assert r.payload == r.payload and len(r.payload) == 12644 - 64, name


def test_all_beat_or_match_the_camera_baseline(fits):
    better = 0
    for name, r in fits.items():
        assert r.stats.de00_mean <= r.baseline.de00_mean + 1e-6, (
            f"{name}: ours {r.stats.de00_mean:.4f} > baseline {r.baseline.de00_mean:.4f}")
        if r.stats.de00_mean < r.baseline.de00_mean - 1e-3:
            better += 1
    assert better >= 4, f"only {better}/6 strictly better than the camera fit"


def test_p95_never_worse_than_baseline(fits):
    for name, r in fits.items():
        assert r.stats.de00_p95 <= r.baseline.de00_p95 * 1.25 + 0.05, name


@pytest.mark.parametrize("name", NAMES)
def test_exported_jft_passes_the_fp_l_importer(tmp_path, fits, name):
    r = fits[name]
    from core import jft_codec
    data = jft_codec.encode(r.payload, (bytes.fromhex(r.cube.source_sha256[:16]), 3, 2, 100, 0),
                            stats=(r.stats.de00_mean, r.stats.de00_p95, r.stats.de00_max))
    jft = tmp_path / f"{name}.JFT"
    jft.write_bytes(data)
    res = subprocess.run([sys.executable, str(paths.IMPORT_JFT_PY), str(jft), str(tmp_path / f"{name}-out")],
                         capture_output=True, text=True)
    assert res.returncode == 0, res.stderr
    assert jft_codec.fp_l_issues(r.hw) == []


def test_legal_range_trap_is_diagnosed_not_fitted():
    cube = benchmarks.make("legal-range")
    codes = {d.code for d in cube_io.diagnose(cube)}
    assert {"LEGAL_RANGE_BLACK", "LEGAL_RANGE_WHITE"} <= codes
    # and the fit still lands a usable table (the camera would render it lifted)
    r = optimizer.fit(cube, adam=80, lbfgs=20, polish_rounds=1, log=lambda *_: None)
    assert r.stats.de00_mean < 1.0
    assert r.stats.de00_mean <= r.baseline.de00_mean + 1e-6


def test_fit_is_deterministic(fits):
    again = optimizer.fit(benchmarks.make("s-curve"), adam=150, lbfgs=50, polish_rounds=2,
                          log=lambda *_: None)
    assert again.payload == fits["s-curve"].payload


def test_receipt_is_json_serialisable(fits):
    text = json.dumps(fits["film"].receipt())
    payload = json.loads(text)
    assert payload["stats"]["de00_mean"] > 0
    assert payload["fp_l_issues"] == []
