"""M6.5 §7 — the exported companion cube bakes the target output encoding."""

import numpy as np
import pytest

from core import colorspace, cube_io
from fitter import benchmarks


def _identity_cube():
    return benchmarks.make("identity")


def test_bake_converts_the_table_once_and_keeps_metadata():
    cube = _identity_cube()
    baked = cube_io.bake_output_encoding(cube, "rec709-gamma24", "srgb-g22")
    assert baked is not None
    # the power curve is not linear between nodes, so the bake may refine the
    # grid; its declared resample error is the contract, not the node values
    assert baked.size3d >= cube.size3d
    assert baked.metadata["resample_error"] <= 8e-4
    probes = np.linspace(0.0, 1.0, 500)[:, None].repeat(3, axis=1)
    expected = np.power(probes, 2.4 / 2.2)
    assert np.abs(baked.apply(probes) - expected).max() <= 8e-4
    assert baked.metadata.get("output_space") == "srgb"
    assert baked.metadata.get("output_gamma") == "gamma22"


def test_bake_round_trips_through_cube_text():
    cube = _identity_cube()
    baked = cube_io.bake_output_encoding(cube, "rec709-gamma24", "srgb-g22")
    parsed = cube_io.Cube.parse(baked.to_text().encode())
    assert np.allclose(parsed.lut3d, baked.lut3d, atol=1e-6)
    assert parsed.size3d == baked.size3d


def test_no_bake_when_encodings_match_or_cube_missing():
    cube = _identity_cube()
    assert cube_io.bake_output_encoding(cube, "srgb-g22", "srgb-g22") is None
    assert cube_io.bake_output_encoding(None, "srgb-g22", "srgb-g22") is None


def test_bake_65_cube_stays_within_camera_size_and_16_mib_limit():
    """A 65^3 film-like LUT baked srgb-g22 -> rec709-gamma24 must not inflate to 129^3 (>16 MiB)."""
    n = 65
    axis = np.linspace(0.0, 1.0, n)
    b, g, r = np.meshgrid(axis, axis, axis, indexing="ij")
    # Steep shadow toe similar to a 65^3 film emulation LUT (triggers >8e-4 max residual at 65^3)
    table = np.clip(np.stack([r, g, b], axis=-1) ** 1.6, 0.0, 1.0)
    cube = cube_io.Cube(title="film65", lut1d=None, lut3d=table)
    baked = cube_io.bake_output_encoding(cube, "srgb-g22", "rec709-gamma24")
    assert baked is not None
    assert baked.size3d == 65
    raw = baked.to_text().encode("utf-8")
    assert len(raw) <= cube_io.MAX_SOURCE_BYTES
    parsed = cube_io.Cube.parse(raw)
    assert parsed.size3d == 65
