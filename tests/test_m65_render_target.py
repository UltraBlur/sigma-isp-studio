"""M6.5 — one render_target for target codes, source conversion and clipping."""

import numpy as np
import pytest

from core import colorspace, cube_io, isp_numpy
from fitter import benchmarks, sampler


def test_identity_cube_converts_24_source_to_22_target_once():
    cube = benchmarks.make("identity")
    xs = np.array([[0.5, 0.5, 0.5], [0.18, 0.18, 0.18], [0.9, 0.2, 0.1]])
    out = sampler.render_target(cube, xs, "camera-linear", "off",
                                source_output="rec709-gamma24", isp_output="srgb-g22")
    expected = np.power(xs, 2.4 / 2.2)
    assert np.allclose(out.codes, expected, rtol=1e-12)
    assert out.converted is True
    assert out.source_codes is not None and np.allclose(out.source_codes, xs)
    # target Lab is the configured 2.2 Lab, and equals the Lab of the linear light
    lab = sampler.target_lab(cube, xs, "camera-linear", "off",
                             source_output="rec709-gamma24", isp_output="srgb-g22")
    assert np.allclose(lab, isp_numpy.output_code_to_lab(expected, "srgb-g22"))


def test_same_encoding_passes_codes_through_unchanged():
    cube = benchmarks.make("film")
    xs = np.random.default_rng(2).random((32, 3))
    a = sampler.render_target(cube, xs, "camera-linear", "off",
                              source_output="srgb-g22", isp_output="srgb-g22")
    b = sampler.render_target(cube, xs, "camera-linear", "off",
                              source_output="rec709-gamma24", isp_output="rec709-gamma24")
    assert a.converted is False and b.converted is False
    assert np.allclose(a.codes, np.clip(cube.apply(xs), 0, 1))
    assert np.allclose(b.codes, np.clip(cube.apply(xs), 0, 1))


def test_declared_output_metadata_is_honoured_and_unset_is_flagged():
    cube = cube_io.Cube.parse(b'TITLE "x"\nLUT_3D_SIZE 2\n' + b"0 0 0\n" * 8)
    enc, declared, why = sampler.default_source_output(cube)
    assert enc == "srgb-g22" and declared is False and "not declared" in why
    tagged = cube_io.Cube.parse(
        b'# FPSUP_OUTPUT_COLOR_SPACE rec709\n# FPSUP_OUTPUT_GAMMA gamma24\n'
        b'TITLE "x"\nLUT_3D_SIZE 2\n' + b"0 0 0\n" * 8)
    enc, declared, why = sampler.default_source_output(tagged)
    assert enc == "rec709-gamma24" and declared is True


def test_cube_base_tone_is_converted_to_the_target_encoding():
    cube = benchmarks.make("identity")
    bt24 = sampler.cube_base_tone(cube, "camera-linear", "off",
                                 source_output="rec709-gamma24", isp_output="rec709-gamma24")
    bt22 = sampler.cube_base_tone(cube, "camera-linear", "off",
                                 source_output="rec709-gamma24", isp_output="srgb-g22")
    expected = np.power(bt24, 2.4 / 2.2)
    assert np.allclose(bt22, np.clip(expected, 0, 1), atol=1e-12)


def test_unknown_outputs_are_rejected():
    cube = benchmarks.make("identity")
    with pytest.raises(ValueError, match="output encoding"):
        sampler.render_target(cube, np.zeros((2, 3)), "camera-linear", "off",
                              source_output="709-24", isp_output="srgb-g22")
