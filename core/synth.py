"""Synthetic-but-legal parameter/payload builders for tests and benchmarks.

Everything produced here is inside the hardware limits the camera enforces, so
it can be quantised to a real payload and re-imported by
``fplsup/lut/import_jft.py`` without special-casing.
"""

from __future__ import annotations

import numpy as np

from . import isp_params as K


def random_legal_params(rng: np.random.Generator, *, knee: bool = False,
                        hue_span: float = 8.0, matrix_span: float = 0.06,
                        curve_span: float = 0.05) -> np.ndarray:
    """A random P that quantises: matrices near identity, in-order CEQ, monotone YGAM."""
    P = K.neutral_params()

    m2 = np.eye(3) + rng.uniform(-matrix_span, matrix_span, (3, 3))
    m2[0, 0] = 1.0 + rng.uniform(-matrix_span, matrix_span)
    split = rng.random() < 0.5
    P[0:9] = m2.reshape(9)
    P[9:18] = (np.eye(3) + rng.uniform(-matrix_span, matrix_span, (3, 3))).reshape(9) if split else m2.reshape(9)

    # tone knots: keep the curve monotone by construction (small deltas)
    P[18:45] = rng.uniform(-curve_span, curve_span, 27)

    P[45], P[46] = 0.299 + rng.uniform(-0.01, 0.01), 0.114 + rng.uniform(-0.01, 0.01)
    P[47:51] = np.asarray(K.YC_NEUTRAL[2:]) + rng.uniform(-0.02, 0.02, 4)

    # CEQ hue shifts: bounded so the fit stays in order; hue_safe still applies
    dh = rng.uniform(-hue_span, hue_span, 24)
    P[51:75] = K.hue_safe(dh - dh.mean())
    P[75:99] = 1.0 + rng.uniform(-0.1, 0.1, 24)      # saturation gains
    P[99:123] = 1.0 + rng.uniform(-0.05, 0.05, 24)   # luma gains

    nodes = np.linspace(0.0, 1.0, 17) + np.cumsum(rng.uniform(0.0, 0.004, 17))
    nodes = np.clip(np.maximum.accumulate(nodes), 0.0, 1.0)
    nodes[0], nodes[-1] = 0.0, 1.0
    P[123:140] = nodes

    if knee:
        P[K.NK:K.NK + 8] = [rng.uniform(0.05, 0.2), rng.uniform(0.3, 1.2)] * 4
    else:
        P[K.NK:] = [K.KNEE_OFF, 1.0] * 4
    return P


def hardware_payload(rng: np.random.Generator, *, knee: bool = False, shift: int = 0) -> bytes:
    """A quantised payload; ``shift`` is forced to 0 afterwards for fp L legality."""
    P = random_legal_params(rng, knee=knee)
    hw = K.quantise(P, K.linear_base_tone())
    hw["shift"] = shift
    return K.payload(hw)


def identity_hardware() -> dict:
    """The exact neutral payload: identity matrices, linear tone, flat CEQ, linear YGAM."""
    hw = K.quantise(K.neutral_params(), K.linear_base_tone())
    hw["shift"] = 0
    return hw


def identity_payload() -> bytes:
    return K.payload(identity_hardware())
