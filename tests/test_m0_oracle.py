"""M0 — the C Golden Oracle harness.

Definition of Done (HANDOFF §4, M0):
  * ``jfit_host.c`` compiles and loads as a shared library;
  * neutral parameters return the identity Lab output with max error < 1e-4.

The identity check is run twice on purpose:

* ``core.isp_hw`` (float32, the camera's own polynomial transcendentals) must
  agree with the oracle to < 1e-4 -- that is the real DoD number;
* ``core.isp_numpy`` (float64, exact transcendentals) is the *ideal* chain and
  by construction sits ~5e-3 away from the camera, because ``jf_pow24`` /
  ``jf_exp2`` are only good to ~1e-4 relative.  The bound is asserted so the
  gap is a measured, documented number rather than a surprise later.
"""

import numpy as np
import pytest

from core import isp_hw, isp_numpy, isp_params as K, oracle, synth


@pytest.fixture(scope="module")
def orc():
    return oracle.default()


def test_library_builds_and_exports(orc):
    assert orc.ndx() == oracle.JF_NDX == 3357
    xs = orc.dense_samples()
    assert xs.shape == (oracle.JF_NDX, 3)
    assert np.all(np.isfinite(xs))
    # the camera's own dense set: camera RGB, can dip slightly negative through the
    # 709->camera matrix of the HSV block, but stays a sane magnitude
    assert np.abs(xs).max() < 4.0


def test_hsv_samples(orc):
    xs = orc.hsv_samples()
    assert xs.shape == (oracle.JF_NHSV, 3)
    assert np.all(np.isfinite(xs))
    assert np.all(xs >= -0.05)


def test_neutral_identity_against_oracle(orc):
    """Neutral P + linear base tone: the hardware chain must reproduce the oracle's Lab."""
    rng = np.random.default_rng(20261207)
    xs = rng.random((4000, 3)).astype(np.float32)
    P = K.neutral_params()
    tone = K.linear_base_tone()

    got = orc.lab(P, tone, xs)
    hw = isp_hw.lab(xs, P, tone)
    want = isp_numpy.lab709(xs.astype(np.float64))

    # the DoD number: the hardware chain against the C oracle
    assert np.abs(hw - got).max() < 1e-4, f"hardware identity {np.abs(hw - got).max():.3e}"

    # against exact mathematics the chain is only as good as the camera's own
    # polynomials (jf_pow24/jf_cbrt), i.e. the ~5e-3 VFP floor documented above
    assert np.abs(hw - want).max() < 1e-2

    # the code-RGB round trip is the identity within the tone grid
    code = isp_hw.code_rgb(xs, P, tone)
    assert np.abs(code - xs).max() < 1e-5


def test_exact_math_vs_camera_is_the_vfp_floor(orc):
    """Documented gap: true libm maths differs from the camera's polynomials by ~5e-3."""
    rng = np.random.default_rng(11)
    xs = rng.random((2000, 3)).astype(np.float32)
    P = K.neutral_params()
    tone = K.linear_base_tone()
    diff = np.abs(isp_numpy.lab(xs.astype(np.float64), P, tone, exact=True)
                  - orc.lab(P, tone, xs)).max()
    assert 1e-4 < diff < 1e-2, f"unexpected exact-vs-camera gap {diff:.3e}"


def test_packed_lab_identity_and_parity(orc):
    """The packed path (what the ISP actually runs), payload -> P/tone -> Lab."""
    rng = np.random.default_rng(7)
    xs = rng.random((3000, 3)).astype(np.float32)

    pay = synth.identity_payload()
    P, tone = K.params_from_payload(pay)
    hw = isp_hw.lab(xs, P, tone)
    assert np.abs(hw - orc.packed_lab(pay, xs)).max() < 1e-4

    # A quantised "identity" is not mathematically the identity: the YCbCr and
    # tone fields are integers, so the chain lands a fraction of a code away.
    code = isp_hw.code_rgb(xs, P, tone)
    assert np.abs(code - xs).max() < 5e-3
    assert np.abs(hw - isp_numpy.lab709(xs.astype(np.float64))).max() < 0.5
