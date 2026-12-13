"""M6.5 — the fitter optimises and scores in the configured output domain."""

import numpy as np
import pytest
import torch

from core import colorspace, isp_numpy, isp_params as K
from fitter import benchmarks, optimizer, sampler


def test_fit_records_the_outputs_and_changes_with_them():
    cube = benchmarks.make("film")
    a = optimizer.fit(cube, adam=4, lbfgs=0, polish_rounds=0,
                      isp_output="srgb-g22", source_output="srgb-g22", log=lambda *_: None)
    b = optimizer.fit(cube, adam=4, lbfgs=0, polish_rounds=0,
                      isp_output="rec709-gamma24", source_output="rec709-gamma24",
                      log=lambda *_: None)
    assert a.isp_output == "srgb-g22" and b.isp_output == "rec709-gamma24"
    assert a.receipt()["isp_output"] == "srgb-g22"
    assert a.receipt()["source_output"] == "srgb-g22"
    assert (a.payload != b.payload) or (a.stats.de00_mean != pytest.approx(b.stats.de00_mean, abs=1e-9))


def test_c_hot_start_never_pairs_22_lab_with_c_24_predictions():
    cube = benchmarks.make("film")
    result = optimizer.fit(cube, adam=2, lbfgs=0, polish_rounds=0,
                           isp_output="srgb-g22", source_output="srgb-g22",
                           log=lambda *_: None)
    text = "\n".join(result.log)
    assert "source output: srgb-g22" in text and "isp output: srgb-g22" in text
    # the C start's own log is scored under the Studio 2.2 model afterwards
    assert "camera baseline" in text


def test_numpy_and_torch_objective_rank_real_candidates_the_same():
    cube = benchmarks.make("s-curve")
    set_ = sampler.samples("chart+dense")
    render = sampler.render_target(cube, set_.xs, "rec709-gamma24", "standard",
                                   source_output="srgb-g22", isp_output="srgb-g22")
    want = isp_numpy.output_code_to_lab(render.codes, "srgb-g22")
    cfg = __import__("fitter.objective", fromlist=["LossConfig"]).LossConfig()
    payloads = []
    for shift in (0, 7):
        hw = __import__("core.synth", fromlist=["identity_hardware"]).identity_hardware()
        hw["m2"][0] += shift
        payloads.append(K.payload(hw))
    np_scores = [optimizer.objective_numpy(p, set_.xs, want, set_.weights, set_.names,
                                           config=cfg)["color"] for p in payloads]
    torch_scores = []
    P, tone = K.params_from_payload(payloads[0])
    for payload in payloads:
        P, tone = K.params_from_payload(payload)
        with torch.no_grad():
            pred = isp_torch_lab(set_.xs, P, tone)
        de = torch.as_tensor(colorspace.delta_e2000(pred, want))
        terms = __import__("fitter.objective", fromlist=["color_terms"]).color_terms(
            de.numpy(), set_.weights, lab_delta=pred.numpy() - want,
            neutral_mask=np.asarray(set_.names) == "grey",
            skin_mask=np.asarray(set_.names) == "skin", config=cfg)
        torch_scores.append(terms["color"])
    assert (np_scores[0] < np_scores[1]) == (torch_scores[0] < torch_scores[1])
    for a, b in zip(np_scores, torch_scores):
        assert a == pytest.approx(b, rel=1e-9, abs=1e-12)


def isp_torch_lab(xs, P, tone):
    from core import isp_torch
    # build the payload's tone back from P exactly as the optimizer does
    return isp_torch.lab_from_params(xs, P, tone, encoding="srgb-g22")
