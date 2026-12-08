"""M1 — bit-exact forward ISP engine.

Definition of Done (HANDOFF §4, M1):
  5 legal .jft payloads (neutral, M1=M2, M1!=M2, CKNEE on, extreme CEQ), each
  with 10 000 camera RGB points:
    * max |Lab_numpy - Lab_oracle| < 5e-3 and mean dE76 < 1e-4
    * max |Lab_torch - Lab_numpy| < 1e-5
    * every one of the 148 parameters has a finite gradient
"""

import numpy as np
import pytest
import torch

from core import isp_hw, isp_numpy, isp_params as K, isp_torch, oracle, synth


def de76(a, b):
    return np.sqrt(np.sum((np.asarray(a) - np.asarray(b)) ** 2, axis=-1))


def camera_points(rng, orc, n=10000):
    """Half uniform camera RGB, half the camera's own dense training set."""
    uniform = rng.random((n // 2, 3))
    dense = orc.dense_samples().astype(np.float64)
    idx = rng.integers(0, len(dense), n - n // 2)
    return np.concatenate([uniform, dense[idx]]).astype(np.float32)


def payload_cases():
    rng = np.random.default_rng(20261207)
    tied = synth.random_legal_params(rng)
    tied[9:18] = tied[0:9]                       # M1 == M2
    unequal = synth.random_legal_params(rng)     # M1 != M2 (decoupled luma)
    knee = synth.random_legal_params(rng, knee=True)
    extreme = synth.random_legal_params(rng, hue_span=13.0, matrix_span=0.12, curve_span=0.12)
    cases = {
        "neutral": synth.identity_hardware(),
        "tied": K.quantise(tied, K.linear_base_tone()),
        "untied": K.quantise(unequal, K.linear_base_tone()),
        "cknee": K.quantise(knee, K.linear_base_tone()),
        "ceq-extreme": K.quantise(extreme, K.linear_base_tone()),
    }
    out = {}
    for name, hw in cases.items():
        hw["shift"] = 0
        pay = K.payload(hw)
        assert not __import__("core.jft_codec", fromlist=["x"]).fp_l_issues(hw), name
        out[name] = pay
    return out


CASES = payload_cases()


@pytest.fixture(scope="module")
def orc():
    return oracle.default()


@pytest.mark.parametrize("name", list(CASES))
def test_numpy_parity_with_oracle(orc, name):
    pay = CASES[name]
    rng = np.random.default_rng(abs(hash(name)) % 2 ** 32)
    xs = camera_points(rng, orc)

    want = orc.packed_lab(pay, xs)
    got = isp_numpy.packed_lab(pay, xs)

    assert np.abs(got - want).max() < 5e-3
    assert de76(got, want).mean() < 1e-4
    assert np.all(np.isfinite(got))


@pytest.mark.parametrize("name", list(CASES))
def test_float32_twin_is_tighter(orc, name):
    """The float32 hardware twin: same payload, four orders tighter."""
    pay = CASES[name]
    rng = np.random.default_rng(1234)
    xs = camera_points(rng, orc)
    want = orc.packed_lab(pay, xs)
    got = isp_hw.packed_lab(pay, xs)
    assert np.abs(got - want).max() < 2e-4
    assert de76(got, want).mean() < 2e-5


@pytest.mark.parametrize("name", list(CASES))
def test_torch_matches_numpy(orc, name):
    pay = CASES[name]
    rng = np.random.default_rng(4321)
    xs = camera_points(rng, orc, 4000)
    P, tone = K.params_from_payload(pay)
    np_lab = isp_numpy.lab(xs.astype(np.float64), P, tone)
    th_lab = isp_torch.lab(xs, P, tone).detach().numpy()
    assert np.abs(th_lab - np_lab).max() < 1e-5
    assert np.all(np.isfinite(th_lab))


def test_gradients_and_directional_finite_difference():
    rng = np.random.default_rng(77)
    P0 = synth.random_legal_params(rng)
    # stay away from the M1 == M2 tie: jfit.c's jf_split compares exactly and
    # the luma-preserve branch switches discontinuously there
    P0[9:18] = (np.eye(3) + rng.uniform(-0.05, 0.05, (3, 3))).reshape(9)
    bt = K.linear_base_tone()
    xs = torch.tensor(rng.random((64, 3)), dtype=torch.float64)

    def cost(p):
        return isp_torch.lab_from_params(xs, p, bt).sum()

    P = torch.tensor(P0, dtype=torch.float64, requires_grad=True)
    value = cost(P)
    value.backward()
    g = P.grad
    assert g is not None and torch.isfinite(g).all()
    assert g.abs().max() > 0

    # central finite difference along random unit directions (float64: eps 1e-6)
    for _ in range(4):
        v = torch.tensor(rng.normal(size=K.NP), dtype=torch.float64)
        v = v / v.norm()
        eps = 1e-6
        plus = cost(P.detach() + eps * v)
        minus = cost(P.detach() - eps * v)
        numeric = float((plus - minus) / (2 * eps))
        analytic = float(torch.dot(g, v))
        assert abs(numeric - analytic) <= 1e-4 * max(1.0, abs(analytic))


def test_neutral_grey_backward_is_finite():
    """The chroma axis (cb = cr = 0) must not poison the gradient.

    ``d/dx sqrt(x)`` is infinite at 0, so a neutral grey pixel used to send NaN
    back into every parameter.  The chroma floor in isp_torch keeps the forward
    value identical and the gradient finite.
    """
    bt = K.linear_base_tone()
    # 0.5 / 1.0 are exact powers of two: the camera's jf_log2 splits the mantissa
    # in [1,2), so its series is ~2.7e-6 less accurate just below a power of two
    # than exactly on one, and a 1-ulp wobble in the code value flips that side.
    # That is a camera property (the C code does the same); keep the strict
    # forward comparison off those points.
    levels = np.array([0.0, 0.02, 0.18, 0.37, 0.5, 0.61, 0.82, 1.0])
    strict_levels = np.array([0.0, 0.02, 0.18, 0.37, 0.61, 0.82])
    grey = np.repeat(levels[:, None], 3, axis=1)
    xs = torch.tensor(grey, dtype=torch.float64)

    # 1) neutral parameters: cb = cr = 0 exactly, so this is the real axis case
    P0 = K.neutral_params()
    code = isp_torch.code_rgb(xs, P0, bt).detach().numpy()
    assert np.abs(code[:, 0] - code[:, 1]).max() < 1e-12
    assert np.abs(code[:, 1] - code[:, 2]).max() < 1e-12

    P = torch.tensor(P0, dtype=torch.float64, requires_grad=True)
    isp_torch.lab_from_params(xs, P, bt).sum().backward()
    g = P.grad
    assert g is not None
    assert torch.isfinite(g).all(), "NaN/Inf gradient on the neutral grey axis"
    assert g.abs().max() > 0

    # The floor is far below one code value, so the forward result is unchanged.
    below = np.repeat(strict_levels[:, None], 3, axis=1)
    assert np.abs(isp_torch.lab(torch.tensor(below), P0, bt).detach().numpy()
                  - isp_numpy.lab(below, P0, bt)).max() < 1e-9

    # 2) a de-tuned chain lands just off the axis on grey input; still finite
    rng = np.random.default_rng(2026)
    P1 = synth.random_legal_params(rng, knee=True)
    P1[9:18] = (np.eye(3) + rng.uniform(-0.05, 0.05, (3, 3))).reshape(9)
    P = torch.tensor(P1, dtype=torch.float64, requires_grad=True)
    isp_torch.lab_from_params(xs, P, bt).sum().backward()
    assert torch.isfinite(P.grad).all()
    assert np.abs(isp_torch.lab(xs, P1, bt).detach().numpy()
                  - isp_numpy.lab(grey, P1, bt)).max() < 1e-9
