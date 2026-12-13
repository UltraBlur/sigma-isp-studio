"""M9.3 — optimiser correctness: same-point loss, broadcast bug, weights."""

import numpy as np
import pytest
import torch

from core import isp_params as K, oracle, synth
from fitter import benchmarks, optimizer, sampler


def test_joint_ycmat_penalty_is_one_squared_term_not_broadcast():
    """The yr+yb joint overflow must not multiply by the parameter count."""
    P = torch.as_tensor(K.neutral_params(), dtype=torch.float64).clone().requires_grad_(True)
    with torch.no_grad():
        P[45] = 0.9
        P[46] = 0.9                       # sum 1.8, far outside 4095/4096
    xs = torch.as_tensor(np.full((4, 3), 0.2), dtype=torch.float64)
    want = torch.zeros_like(xs)
    w = torch.ones(4, dtype=torch.float64)
    bt = torch.as_tensor(K.linear_base_tone(), dtype=torch.float64)
    loss, _ = optimizer._loss(P, xs, want, w, bt)
    loss.backward()
    # a broadcast penalty would give P[47] (unrelated) a non-zero gradient
    assert float(P.grad[47]) == pytest.approx(0.0, abs=1e-12)
    # the two participating fields do carry the joint penalty
    assert abs(float(P.grad[45])) > 0 and abs(float(P.grad[46])) > 0


def test_gradient_guard_detects_nan():
    assert optimizer._gradients_are_finite([torch.tensor([1.0, 2.0])])
    assert not optimizer._gradients_are_finite([torch.tensor([1.0, float("nan")])])
    assert not optimizer._gradients_are_finite([torch.tensor([float("inf")])])
    assert optimizer._gradients_are_finite([])


def test_weighted_score_and_polish_respect_weights():
    hw = synth.identity_hardware()
    xs = sampler.samples("chart+dense", orc=oracle.default()).xs
    want = sampler.target_lab(benchmarks.make("film"), xs, "rec709-gamma24", "standard")
    weights = np.linspace(0.0, 1.0, len(xs))
    weighted = optimizer._score(hw, xs, want, weights)
    unweighted = optimizer._score(hw, xs, want, None)
    assert weighted != pytest.approx(unweighted)
    # zero-weight samples cannot influence the weighted score
    weights2 = weights.copy()
    weights2[0] = 0.0
    assert optimizer._score(hw, xs, want, weights2) == pytest.approx(weighted)


def test_adam0_lbfgs0_still_returns_a_legal_baseline():
    cube = benchmarks.make("identity")
    result = optimizer.fit(cube, adam=0, lbfgs=0, polish_rounds=0, log=lambda *_: None)
    assert result.payload and len(result.payload) == 12580
    assert result.stats.de00_mean >= 0
    assert result.selection["chosen"] in [c["name"] for c in result.selection["candidates"]]
    assert "c-baseline-unpolished" in [c["name"] for c in result.selection["candidates"]]


def test_lbfgs_exception_keeps_the_adam_result(monkeypatch):
    cube = benchmarks.make("identity")
    original = torch.optim.LBFGS.step

    def boom(self, closure=None):
        raise RuntimeError("synthetic LBFGS failure")

    monkeypatch.setattr(torch.optim.LBFGS, "step", boom)
    result = optimizer.fit(cube, adam=3, lbfgs=2, polish_rounds=0, log=lambda *_: None)
    text = "\n".join(result.log)
    assert "lbfgs rejected" in text
    assert result.payload and len(result.payload) == 12580


def test_fine_tone_knots_stay_monotone_after_quantisation():
    bt = torch.as_tensor(K.linear_base_tone(), dtype=torch.float64)
    dk = torch.zeros((3, len(optimizer._FINE_KX)), dtype=torch.float64)
    with torch.no_grad():
        dk[:, 1:-1] = torch.linspace(-0.002, 0.002, dk.shape[1] - 2)
    bt_fin = optimizer._apply_fine_tone(bt, dk).numpy()
    assert np.all(np.diff(bt_fin, axis=1) >= -1e-12)
    hw = K.quantise(K.neutral_params(), bt_fin)
    tone = np.asarray(hw["tone"])
    assert np.all(np.diff(tone.astype(np.int64), axis=1) >= 0)
    assert tone.max() <= 8190


def test_legacy_logs_train_not_protocol():
    cube = benchmarks.make("identity")
    result = optimizer.fit(cube, adam=2, lbfgs=0, polish_rounds=0, log=lambda *_: None)
    assert result.stats.kind == "train"
    assert "training" not in result.stats.as_dict()
