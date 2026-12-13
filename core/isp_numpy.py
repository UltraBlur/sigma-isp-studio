"""High-precision NumPy front-end of the SIGMA ISP chain.

Structure follows ``jf_chain_t`` / ``jf_rgb_lab`` in
``fpSup/fpSup/lut/native/jfit.c`` stage by stage.

The transcendentals are :mod:`core.hwmath`: the camera's own polynomials
evaluated in float64.  That reproduces the camera's systematic error (so the
result agrees with it, instead of drifting 5e-3 away the way exact ``pow``/
``atan2`` would) while keeping the arithmetic noise at 1e-15.  Passing
``exact=True`` switches to true libm-equivalent maths.

Stages
------
1. M2 (chroma) / M1 (luma) 3x3 matrices + three 2048-point tone tables
2. optional luma-preserve blend (JFIT v5, when M1 != M2)
3. YCMAT (BT.601 form)                          y, Cb, Cr
4. CKNEE (four half-axis knees)                 Cb, Cr
5. CEQ (24 hue anchors, linear in angle, pair forward mod 360)
6. YGAM (17 nodes, monotone)
7. inverse BT.601 -> Rec.709 code RGB, then Lab(D65) of the 2.4 gamma code
"""

from __future__ import annotations

import numpy as np

from . import hwmath, isp_params as K


def _tone_at(tone: np.ndarray, idx: np.ndarray) -> np.ndarray:
    """``jf_tone_at``: linear interpolation on the 2048-point table, clipped at both ends."""
    i = np.clip(np.floor(idx), 0, K.NTONE - 2).astype(np.int64)
    f = idx - i
    return tone[i] + (tone[i + 1] - tone[i]) * f


def interp_lin(x: np.ndarray, ys) -> np.ndarray:
    """Vectorised ``jf_interp_lin(x, ys, n, 1)`` for a single shared node table."""
    ys = np.asarray(ys, np.float64)
    n = ys.shape[-1]
    t = np.clip(x, 0.0, 1.0) * (n - 1)
    i = np.floor(t).astype(np.int64)
    i = np.minimum(i, n - 2)
    f = t - i
    return ys[i] + (ys[i + 1] - ys[i]) * f


def knee(v: np.ndarray, kn) -> np.ndarray:
    """``jf_knee``: kn = (k+, m+, k-, m-)."""
    kp, mp, km, mm = (float(x) for x in kn)
    x = np.abs(v)
    kk = np.where(v < 0, km, kp)
    mm_ = np.where(v < 0, mm, mp)
    out = np.where(x > kk, kk + (x - kk) * mm_, v)
    return np.where(v < 0, -np.abs(out), out)


def _xyz_to_lab(xyz: np.ndarray, exact: bool = False) -> np.ndarray:
    if exact:
        f = np.where(xyz > 0.008856, np.cbrt(xyz), 7.787 * xyz + 16.0 / 116.0)
    else:
        f = np.where(xyz > 0.008856, hwmath.cbrt(xyz), 7.787 * xyz + 16.0 / 116.0)
    return np.stack([116.0 * f[..., 1] - 16.0,
                     500.0 * (f[..., 0] - f[..., 1]),
                     200.0 * (f[..., 1] - f[..., 2])], axis=-1)


def lab709(rgb: np.ndarray, exact: bool = False) -> np.ndarray:
    """``jf_rgb_lab``: 709 code RGB (gamma 2.4, clipped) -> Lab (D65)."""
    c = np.clip(rgb, 0.0, 1.0)
    lin = np.power(c, 2.4) if exact else hwmath.pow24(c)
    xyz = lin @ K.M_RGB2XYZ.T / K.WHITE_XYZ
    return _xyz_to_lab(xyz, exact=exact)


def output_code_to_lab(code: np.ndarray, encoding: str = "srgb-g22",
                       exact: bool = False) -> np.ndarray:
    """Output code value -> Lab (D65) under the declared output encoding.

    This is the Studio evaluation path (M6.5).  ``lab709`` remains the
    upstream-compatible 709/Gamma 2.4 function and is not changed.
    """
    from . import colorspace
    lin = colorspace.decode_output(np.clip(code, 0.0, 1.0), encoding)
    xyz = lin @ K.M_RGB2XYZ.T / K.WHITE_XYZ
    return _xyz_to_lab(xyz, exact=exact)


def lab_output(xs: np.ndarray, P, tone, split: bool | None = None,
               encoding: str = "srgb-g22", exact: bool = False) -> np.ndarray:
    """The chain followed by the configured output-code -> Lab conversion."""
    return output_code_to_lab(code_rgb(xs, P, tone, split), encoding, exact=exact)


def packed_output_lab(pay: bytes, xs: np.ndarray, encoding: str = "srgb-g22",
                      exact: bool = False) -> np.ndarray:
    """Payload -> (P, tone) -> Lab under the configured output encoding."""
    P, tone = K.params_from_payload(pay)
    return lab_output(xs, P, tone, encoding=encoding, exact=exact)


def linear709_to_lab(linear: np.ndarray, exact: bool = False) -> np.ndarray:
    """**Linear** Rec.709/D65 light -> Lab (D65), the twin of :func:`lab709`.

    ``lab709`` takes Gamma 2.4 *code* values.  Handing it linear light (the old
    calibration bug) maps 0.18 to L* = 13.42 instead of 49.50.  Both functions
    share the same XYZ white point and Lab formula; only the input encoding
    differs.
    """
    lin = np.asarray(linear, np.float64)
    xyz = np.clip(lin, 0.0, 1.0) @ K.M_RGB2XYZ.T / K.WHITE_XYZ
    return _xyz_to_lab(xyz, exact=exact)


def code_rgb(xs: np.ndarray, P, tone, split: bool | None = None) -> np.ndarray:
    """The full chain up to (unclipped) Rec.709 code RGB.

    ``xs``: (..., 3) white-balanced linear camera RGB.
    ``P``: 148 parameters.  ``tone``: 3 x 2048 tables in 0..1.
    """
    P = np.asarray(P, np.float64)
    tone = np.asarray(tone, np.float64).reshape(3, K.NTONE)
    xs = np.asarray(xs, np.float64)

    if split is None:
        split = bool(np.any(P[9:18] != P[0:9]))

    M2 = P[0:9].reshape(3, 3)
    rgb = np.empty(xs.shape, np.float64)
    for k in range(3):
        idx = np.clip((xs @ M2[k]) * K.WHITE, 0.0, K.NTONE - 1)
        rgb[..., k] = np.clip(_tone_at(tone[k], idx), 0.0, 1.0)

    if split:
        M1 = P[9:18].reshape(3, 3)
        sh = np.zeros(xs.shape[:-1], np.float64)
        for k, w in enumerate((0.299, 0.587, 0.114)):
            idx = np.clip((xs @ M1[k]) * K.WHITE, 0.0, K.NTONE - 1)
            t1 = np.clip(_tone_at(tone[k], idx), 0.0, 1.0)
            sh = sh + w * (t1 - rgb[..., k])
        rgb = np.clip(rgb + sh[..., None], 0.0, 1.0)

    q = P[45:]
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    y = q[0] * r + (1.0 - q[0] - q[1]) * g + q[1] * b
    cb = q[2] * (r - g) + q[3] * (b - g)
    cr = q[4] * (r - g) + q[5] * (b - g)

    cb = knee(cb, P[K.NK:K.NK + 4])
    cr = knee(cr, P[K.NK + 4:K.NK + 8])

    th = hwmath.atan2deg(cr, cb)
    ch = np.sqrt(cb * cb + cr * cr)

    dh, gs, gl = q[6:30], q[30:54], q[54:78]
    t = th / 15.0
    a = np.minimum(np.floor(t).astype(np.int64), 23)
    f = t - a
    a1 = (a + 1) % 24

    dd = dh[a1] - dh[a]
    dd = np.where(dd < -15.0, dd + 360.0, dd)
    c2 = ch * (gs[a] + (gs[a1] - gs[a]) * f)
    h2 = th + dh[a] + dd * f
    y2 = y + (gl[a] + (gl[a1] - gl[a]) * f - 1.0) * ch

    nodes = np.maximum.accumulate(q[78:95])
    y2 = interp_lin(y2, nodes)

    sn, cs = hwmath.sincos_deg(h2)
    cb2 = c2 * cs
    cr2 = c2 * sn
    kr, kb = K.K601
    kg = K.KG601
    R = y2 + 2.0 * (1.0 - kr) * cr2
    B = y2 + 2.0 * (1.0 - kb) * cb2
    G = (y2 - kr * R - kb * B) / kg
    return np.stack([R, G, B], axis=-1)


def lab(xs: np.ndarray, P, tone, split: bool | None = None, exact: bool = False) -> np.ndarray:
    """The chain followed by ``jf_rgb_lab``: Lab(D65) of the Rec.709 code output."""
    return lab709(code_rgb(xs, P, tone, split), exact=exact)


def packed_lab(pay: bytes, xs: np.ndarray) -> np.ndarray:
    """Convenience: payload -> (P, tone) -> Lab, the NumPy twin of ``jf_host_packed_lab``."""
    P, tone = K.params_from_payload(pay)
    return lab(xs, P, tone)


def render_image(image: np.ndarray, P, tone) -> np.ndarray:
    """Render an H x W x 3 float image (camera RGB) to H x W x 3 code RGB."""
    flat = np.asarray(image, np.float64).reshape(-1, 3)
    return code_rgb(flat, P, tone).reshape(image.shape[:2] + (3,))
