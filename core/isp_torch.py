"""Differentiable SIGMA ISP chain in PyTorch (float64).

Same stage order and same equations as :mod:`core.isp_numpy`, expressed with
autograd-friendly ops so the fitter can optimise all 148 hardware parameters
directly.  The parity test asserts it agrees with the NumPy engine to 1e-5 in
Lab and that every parameter has a finite gradient.
"""

from __future__ import annotations

import numpy as np
import torch

from . import isp_params as K

DT = torch.float64

#: Floor added inside the chroma magnitude.  ``sqrt(0)`` has an infinite
#: derivative, so a neutral grey pixel (cb = cr = 0) sends NaN back through
#: every upstream parameter.  The floor is 1e-30 in chroma units -- fifteen
#: orders below one code value -- so the forward result is unchanged while the
#: gradient at the axis is a clean zero.
CHROMA_FLOOR = 1e-30


# ------------------------------------------------------------------ camera maths
# The same polynomials as core/hwmath (and jfit.c), in float64 torch ops, so the
# differentiable engine reproduces the camera's systematic error and still agrees
# with the NumPy engine to ~1e-13.
def _log2(x):
    safe = torch.where(x > 0, x, torch.ones_like(x))
    mant, e = torch.frexp(safe)
    m = mant * 2.0
    e = e.to(DT) - 1.0
    t = (m - 1.0) / (m + 1.0)
    t2 = t * t
    poly = 0.33333333 + t2 * (0.2 + t2 * (0.14285714 + t2 * 0.11111111))
    return e + 2.8853900817779268 * t * (1.0 + t2 * poly)


def _exp2(x):
    i = torch.floor(x)
    f = x - i
    p = 1.0 + f * (0.69314718 + f * (0.24022651 + f * (0.05550411
        + f * (0.00961813 + f * 0.00133336))))
    return torch.pow(torch.tensor(2.0, dtype=DT), i) * p


def _pow24(x):
    return torch.where(x <= 0, torch.zeros_like(x), _exp2(2.4 * _log2(torch.where(x > 0, x, torch.ones_like(x)))))


def _cbrt(x):
    safe = torch.where(x > 0, x, torch.ones_like(x))
    y = _exp2(_log2(safe) * 0.33333334)
    y = y - (y * y * y - x) / (3.0 * y * y)
    return torch.where(x <= 0, torch.zeros_like(x), y)


def _atan01(t):
    t2 = t * t
    return t * (0.99997726 + t2 * (-0.33262347 + t2 * (0.19354346 + t2 * (-0.11643287
        + t2 * (0.05265332 + t2 * -0.01172120)))))


def _atan2deg(y, x):
    ax, ay = torch.abs(x), torch.abs(y)
    low = ay <= ax
    num = torch.where(low, ay, ax)
    den = torch.where(low, torch.where(ax == 0, torch.ones_like(ax), ax),
                      torch.where(ay == 0, torch.ones_like(ay), ay))
    at = _atan01(num / den)
    a = torch.where(low, at, 1.5707963267948966 - at)
    a = torch.where(x < 0, 3.141592653589793 - a, a)
    a = torch.where(y < 0, -a, a)
    a = a * 57.29577951308232
    a = torch.where(a < 0, a + 360.0, a)
    return torch.where((ax == 0) & (ay == 0), torch.zeros_like(a), a)


def _sincos_deg(d):
    d = torch.where(d >= 180.0, d - 360.0, d)
    d = torch.where(d < -180.0, d + 360.0, d)
    sgn = torch.where((d > 90.0) | (d < -90.0), torch.full_like(d, -1.0), torch.ones_like(d))
    d = torch.where(d > 90.0, 180.0 - d, d)
    d = torch.where(d < -90.0, -180.0 - d, d)
    x = d * 0.017453292519943295
    x2 = x * x
    sn = x * (1.0 - x2 * (0.16666667 - x2 * (0.0083333310 - x2 * (0.00019840874
        - x2 * 2.7525562e-6))))
    cs = 1.0 - x2 * (0.5 - x2 * (0.041666638 - x2 * (0.0013888378
        - x2 * (2.4760495e-5 - x2 * 2.6051615e-7))))
    return sn, sgn * cs


def as_tensor(x, dtype=DT):
    if isinstance(x, torch.Tensor):
        return x.to(dtype)
    return torch.as_tensor(np.asarray(x), dtype=dtype)


def tone_at(tone, idx):
    """``jf_tone_at``: tone is (3, NTONE), idx is (3, n)."""
    i = torch.clamp(torch.floor(idx), 0, K.NTONE - 2).to(torch.long)
    f = idx - i.to(DT)
    lo = torch.gather(tone, 1, i)
    hi = torch.gather(tone, 1, i + 1)
    return lo + (hi - lo) * f


def interp_lin(x, ys):
    n = ys.shape[0]
    t = torch.clamp(x, 0.0, 1.0) * (n - 1)
    i = torch.clamp(torch.floor(t), 0, n - 2).to(torch.long)
    f = t - i.to(DT)
    return ys[i] + (ys[i + 1] - ys[i]) * f


def knee(v, kn):
    kp, mp = kn[0], kn[1]
    km, mm = kn[2], kn[3]
    neg = v < 0
    x = torch.abs(v)
    kk = torch.where(neg, km, kp)
    mmv = torch.where(neg, mm, mp)
    bent = kk + (x - kk) * mmv
    out = torch.where(x > kk, bent, x)
    return torch.where(neg, -out, out)


def output_code_to_lab(rgb, encoding: str = "srgb-g22"):
    """Differentiable output code -> Lab (D65) under the declared encoding."""
    from . import colorspace as _cs
    if encoding == "srgb-g22":
        c = torch.clamp(rgb, 0.0, 1.0)
        lin = torch.pow(c, 2.2)
    elif encoding == "rec709-gamma24":
        c = torch.clamp(rgb, 0.0, 1.0)
        lin = _pow24(c)
    elif encoding == "srgb":
        c = torch.clamp(rgb, 0.0, 1.0)
        lin = torch.where(c <= 0.04045, c / 12.92, torch.pow((c + 0.055) / 1.055, 2.4))
    else:
        raise ValueError(f"unknown output encoding {encoding!r}")
    M = as_tensor(K.M_RGB2XYZ)
    W = as_tensor(K.WHITE_XYZ)
    xyz = lin @ M.T / W
    f = torch.where(xyz > 0.008856, _cbrt(xyz), 7.787 * xyz + 16.0 / 116.0)
    return torch.stack([116.0 * f[..., 1] - 16.0,
                        500.0 * (f[..., 0] - f[..., 1]),
                        200.0 * (f[..., 1] - f[..., 2])], dim=-1)


def lab709(rgb):
    c = torch.clamp(rgb, 0.0, 1.0)
    lin = _pow24(c)
    M = as_tensor(K.M_RGB2XYZ)
    W = as_tensor(K.WHITE_XYZ)
    xyz = lin @ M.T / W
    f = torch.where(xyz > 0.008856, _cbrt(xyz), 7.787 * xyz + 16.0 / 116.0)
    return torch.stack([116.0 * f[..., 1] - 16.0,
                        500.0 * (f[..., 0] - f[..., 1]),
                        200.0 * (f[..., 1] - f[..., 2])], dim=-1)


def code_rgb(xs, P, tone, split: bool | None = None):
    P = as_tensor(P)
    tone = as_tensor(tone).reshape(3, K.NTONE)
    xs = as_tensor(xs)

    if split is None:
        split = bool(torch.any(P[9:18] != P[0:9]).item())

    M2 = P[0:9].reshape(3, 3)
    idx = torch.clamp((xs @ M2.T) * K.WHITE, 0.0, K.NTONE - 1)          # (..., 3)
    shape = idx.shape
    rgb = torch.clamp(tone_at(tone, idx.movedim(-1, 0).reshape(3, -1)), 0.0, 1.0)
    rgb = rgb.reshape(3, *shape[:-1]).movedim(0, -1)

    if split:
        M1 = P[9:18].reshape(3, 3)
        idx1 = torch.clamp((xs @ M1.T) * K.WHITE, 0.0, K.NTONE - 1)
        t1 = torch.clamp(tone_at(tone, idx1.movedim(-1, 0).reshape(3, -1)), 0.0, 1.0)
        t1 = t1.reshape(3, *shape[:-1]).movedim(0, -1)
        w = as_tensor([0.299, 0.587, 0.114])
        sh = ((t1 - rgb) * w).sum(-1)
        rgb = torch.clamp(rgb + sh[..., None], 0.0, 1.0)

    q = P[45:]
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    y = q[0] * r + (1.0 - q[0] - q[1]) * g + q[1] * b
    cb = q[2] * (r - g) + q[3] * (b - g)
    cr = q[4] * (r - g) + q[5] * (b - g)
    cb = knee(cb, P[K.NK:K.NK + 4])
    cr = knee(cr, P[K.NK + 4:K.NK + 8])

    th = _atan2deg(cr, cb)
    ch = torch.sqrt(cb * cb + cr * cr + CHROMA_FLOOR)

    dh, gs, gl = q[6:30], q[30:54], q[54:78]
    t = th / 15.0
    a = torch.clamp(torch.floor(t), 0, 23).to(torch.long)
    f = t - a.to(DT)
    a1 = (a + 1) % 24
    dd = dh[a1] - dh[a]
    dd = torch.where(dd < -15.0, dd + 360.0, dd)
    c2 = ch * (gs[a] + (gs[a1] - gs[a]) * f)
    h2 = th + dh[a] + dd * f
    y2 = y + (gl[a] + (gl[a1] - gl[a]) * f - 1.0) * ch

    nodes = torch.cummax(q[78:95], dim=0).values
    y2 = interp_lin(y2, nodes)

    sn, cs = _sincos_deg(h2)
    cb2 = c2 * cs
    cr2 = c2 * sn
    kr, kb = K.K601
    kg = K.KG601
    R = y2 + 2.0 * (1.0 - kr) * cr2
    B = y2 + 2.0 * (1.0 - kb) * cb2
    G = (y2 - kr * R - kb * B) / kg
    return torch.stack([R, G, B], dim=-1)


def lab(xs, P, tone, split: bool | None = None, encoding: str = "rec709-gamma24"):
    return output_code_to_lab(code_rgb(xs, P, tone, split), encoding)


def build_tone(P, base_tone):
    """``jf_build_tone`` differentiably.

    jfit.c clamps every entry and then enforces ``v[i] >= v[i-1]`` in one pass.
    The two commute here (clamp is monotone and bounds-preserving), but the
    order is kept explicit so it cannot drift from the C code.
    """
    P = as_tensor(P)
    bt = as_tensor(base_tone).reshape(3, K.NTONE)
    knots_per_channel = K.KFIT_KN
    grid = torch.arange(K.NTONE, dtype=DT)
    d = P[18:45].reshape(3, knots_per_channel)

    # the 9 knots sit on the 2048-entry grid; linear in index space
    pos = grid / (K.NTONE - 1) * (knots_per_channel - 1)
    i = torch.clamp(torch.floor(pos), 0, knots_per_channel - 2).to(torch.long)
    f = pos - i.to(DT)
    knots = d[:, i] + (d[:, i + 1] - d[:, i]) * f

    v = torch.clamp(bt + knots, 0.0, 1.0)          # jf_build_tone's jf_clamp
    v = torch.cummax(v, dim=1).values               # np.maximum.accumulate
    return torch.clamp(v, 0.0, 1.0)                 # bounded by construction


def lab_from_params(xs, P, base_tone, split=None, encoding: str = "rec709-gamma24"):
    """The whole chain as a function of P alone (tone rebuilt from P's knots)."""
    tone = build_tone(P, base_tone)
    return lab(xs, P, tone, split, encoding=encoding)
