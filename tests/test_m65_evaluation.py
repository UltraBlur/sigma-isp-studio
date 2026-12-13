"""M6.5 — evaluation carries the output configuration end to end."""

import numpy as np
import pytest

from core import cube_io, isp_numpy, isp_params as K, synth
from fitter import benchmarks, evaluation


def test_evaluation_uses_the_configured_22_output():
    cube = benchmarks.make("film")
    payload = synth.identity_payload()
    t22 = evaluation.Transform("camera-linear", "off",
                               source_output="srgb-g22", isp_output="srgb-g22")
    t24 = evaluation.Transform("camera-linear", "off",
                               source_output="rec709-gamma24", isp_output="rec709-gamma24")
    ev22 = evaluation.evaluate_export(payload, evaluation.EvaluationSource.from_cube(cube),
                                      transform=t22, include_chart=True)
    ev24 = evaluation.evaluate_export(payload, evaluation.EvaluationSource.from_cube(cube),
                                      transform=t24, include_chart=True)
    assert ev22.transform["isp_output"] == "srgb-g22"
    assert ev22.transform["source_output"] == "srgb-g22"
    assert ev22.metrics_version >= 3
    # the validation ΔE00 is computed under 2.2, not the legacy 2.4 function
    assert ev22.validation["de00_mean"] != pytest.approx(ev24.validation["de00_mean"], abs=1e-6)
    # the protocol metric keeps the codes and uses the upstream-compatible 2.4 Lab
    xs = __import__("core.checker", fromlist=["chart"]).chart()
    target = cube.apply(xs)
    fit = np.clip(isp_numpy.code_rgb(xs, *K.params_from_payload(payload)), 0, 1)
    d76 = np.sqrt(np.sum((isp_numpy.lab709(fit) - isp_numpy.lab709(np.clip(target, 0, 1))) ** 2, axis=-1))
    assert ev22.protocol["de76_mean"] == pytest.approx(float(d76.mean()), abs=1e-12)


def test_source_24_to_target_22_converts_the_chart_once():
    cube = benchmarks.make("identity")
    payload = synth.identity_payload()
    t = evaluation.Transform("camera-linear", "off",
                             source_output="rec709-gamma24", isp_output="srgb-g22")
    ev = evaluation.evaluate_export(payload, evaluation.EvaluationSource.from_cube(cube),
                                    transform=t, include_chart=False)
    assert ev.source["chart_source"] == "checker_q20"
    xs = __import__("core.checker", fromlist=["chart"]).chart()
    expected = np.power(np.clip(xs, 0, 1), 2.4 / 2.2)
    assert np.allclose(np.asarray(ev.per_sample["target_codes"]), expected, atol=1e-12)
    assert ev.clip["source_converted"] is True


def test_unscored_evaluation_still_records_the_outputs():
    ev = evaluation.evaluate_export(
        synth.identity_payload(), evaluation.EvaluationSource.none("no source"),
        transform=evaluation.Transform("camera-linear", "off",
                                       source_output="srgb-g22", isp_output="srgb-g22"),
        include_chart=True)
    assert ev.target_status == "no_reference_lut"
    assert ev.transform["isp_output"] == "srgb-g22"
