"""Phase 0 — audit patches on top of M2.

Each test pins one of the fixes so a regression fails loudly instead of quietly
degrading a fit:

* ``_bounds`` knee slices must actually be populated (the old ``K.NK:K.NK:2``
  was empty, so the CKNEE was never bounded);
* the matrix bound is the fp L signed-11-bit Q9 range, so the quantiser can
  never pick another shift and nothing needs to be overwritten afterwards;
* ``_polish`` may not leave the hardware limits even when pushed to an edge;
* ΔE00 is exactly zero for identical colours and has finite gradients there.
"""

import copy

import numpy as np
import pytest
import torch

from core import colorspace as CS, deltae, isp_params as K
from fitter import benchmarks, optimizer, sampler


def test_knee_bounds_are_populated():
    lo, hi = optimizer._bounds()
    knees = slice(K.NK, K.NK + 8, 2)
    slopes = slice(K.NK + 1, K.NK + 8, 2)
    assert np.all(lo[knees] == 0.0) and np.all(hi[knees] == K.KMAX)
    assert np.all(lo[slopes] == 0.0) and np.all(hi[slopes] == K.SMAX)
    assert K.KMAX == 511 / 1024 and K.SMAX == 1.5


def test_matrix_bounds_are_the_fp_l_q9_range():
    lo, hi = optimizer._bounds()
    assert np.all(lo[:18] == -1024 / 512) and np.all(hi[:18] == 1023 / 512)
    # rounding at the bound still lands inside signed 11-bit
    assert int(np.floor(lo[0] * 512 + 0.5)) >= -1024
    assert int(np.floor(hi[0] * 512 + 0.5)) <= 1023


@pytest.mark.parametrize("extreme", [-1.0, 1.0])
def test_quantiser_never_needs_another_shift(extreme):
    """A parameter vector pinned at the matrix bound must still quantise at shift 0."""
    P = K.neutral_params()
    P[0:18] = extreme * (1024 / 512 if extreme < 0 else 1023 / 512)
    P[18:45] = 0.0
    hw = K.quantise(P, K.linear_base_tone())
    assert hw["shift"] == 0
    assert all(-1024 <= v <= 1023 for v in hw["m2"] + hw["m1"])


def test_fit_output_never_overwrites_the_shift():
    result = optimizer.fit(benchmarks.make("identity"), adam=40, lbfgs=10, polish_rounds=1,
                           log=lambda *_: None)
    assert result.hw["shift"] == 0
    # and the packaged payload really is a shift-0 file (no field rewrite)
    parsed = K.hw_from_payload(K.payload(result.hw))
    assert parsed["shift"] == 0


def test_polish_respects_limits_at_the_edges():
    """Start the polish at the boundary values; it must not walk outside them."""
    rng = np.random.default_rng(5)
    set_ = sampler.samples("chart")
    want = sampler.target_lab(benchmarks.make("identity"), set_.xs)
    hw = K.quantise(K.neutral_params(), K.linear_base_tone())
    hw = copy.deepcopy(hw)
    hw["ycmat"][0], hw["ycmat"][1] = 4095, 1          # yg = 0: one more and it breaks
    hw["ycmat"][2] = 0
    hw["ceq"][0][0] = 0
    hw["ceq"][1][0] = 65535
    out = optimizer._polish(hw, set_.xs, want, set_.weights, rounds=2)
    assert optimizer._in_hw_limits(out)
    assert sum(out["ycmat"][:3]) == 4096
    assert out["ceq"][0][0] >= 0 and out["ceq"][1][0] <= 65535


def test_polish_rejects_an_out_of_range_start():
    hw = K.quantise(K.neutral_params(), K.linear_base_tone())
    hw["ycmat"][0] = 5000
    assert optimizer._hw_violations(hw)


def test_deltae_self_is_exactly_zero():
    lab = np.array([[50.0, 0.0, 0.0], [30.0, 12.0, -8.0], [80.0, -40.0, 30.0]])
    assert np.all(CS.delta_e2000(lab, lab) == 0.0)
    t = torch.tensor(lab, dtype=torch.float64, requires_grad=True)
    delta = deltae.delta_e2000(t, torch.tensor(lab, dtype=torch.float64))
    assert torch.all(delta == 0.0)
    delta.sum().backward()
    assert torch.isfinite(t.grad).all()


def test_deltae_neutral_axis_gradient_is_finite():
    """Both endpoints on the neutral axis: C = 0, hypot(0,0) is the singular case."""
    grey = torch.tensor([[20.0, 0.0, 0.0], [50.0, 0.0, 0.0], [90.0, 0.0, 0.0]],
                        dtype=torch.float64, requires_grad=True)
    target = torch.tensor([[22.0, 0.0, 0.0], [50.0, 0.0, 0.0], [88.0, 0.0, 0.0]], dtype=torch.float64)
    delta = deltae.delta_e2000(grey, target)
    delta.sum().backward()
    assert torch.isfinite(grey.grad).all()
    assert grey.grad.abs().max() > 0
    # and the values stay the textbook ones
    assert abs(float(delta[1].detach())) < 1e-12   # identical neutral → 0
    assert float(delta[0].detach()) > float(delta[2].detach())   # 2 vs 2 L* units


def test_deltae_golden_pairs_unchanged_by_the_epsilon():
    for lab1, lab2, want in [
        ((50.0, 2.6772, -79.7751), (50.0, 0.0, -82.7485), 2.0425),
        ((50.0, 0.0, 0.0), (50.0, -1.0, 2.0), 2.3669),
        ((63.0109, -31.0961, -5.8663), (62.8187, -29.7946, -4.0864), 1.2630),
    ]:
        assert abs(float(CS.delta_e2000(np.array(lab1), np.array(lab2))) - want) < 1e-3
