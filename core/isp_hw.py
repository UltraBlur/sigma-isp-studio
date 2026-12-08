"""float32 port of the camera's VFP math primitives and the jfit.c chain.

Why this module exists: the camera does **not** evaluate ``pow(x, 2.4)``,
``atan2`` or ``cbrt``.  ``jfit.c`` carries its own polynomial approximations
(``jf_log2``/``jf_exp2``/``jf_atan01``/``jf_sincos_deg``/``jf_cbrt``) that are
good to roughly 1e-4 relative -- which moves Lab by several 1e-3 near neutral.
An "exact math" simulator therefore cannot agree with the camera better than
~5e-3 by construction, no matter how well it is written.

``isp_numpy`` (float64, exact transcendentals) is the *ideal* chain used for
fitting and quality metrics.  This module is the *hardware* chain: same float32
arithmetic, same operation order, same approximations, so it can be held to a
much tighter bound against the C Golden Oracle and is what a "what will the
camera actually show" question must be answered with.
"""

from __future__ import annotations

import numpy as np

from . import isp_params as K

F = np.float32


def _f32(x) -> np.ndarray:
    return np.asarray(x, dtype=np.float32)


# ------------------------------------------------------------------ primitives
def log2(x: np.ndarray) -> np.ndarray:
    """jf_log2: exponent from the bit pattern, mantissa by a 5-term atanh series."""
    x = _f32(x)
    u = x.view(np.uint32)
    e = ((u >> 23) & 0xFF).astype(np.int32) - 127
    u = (u & np.uint32(0x007FFFFF)) | np.uint32(0x3F800000)
    m = u.view(np.float32)
    t = (m - F(1)) / (m + F(1))
    t2 = t * t
    poly = F(0.33333333) + t2 * (F(0.2) + t2 * (F(0.14285714) + t2 * F(0.11111111)))
    return e.astype(np.float32) + F(2.8853900817779268) * t * (F(1) + t2 * poly)


def exp2(x: np.ndarray) -> np.ndarray:
    """jf_exp2: integer exponent by bit pattern, 5-term Taylor on the fraction."""
    raw = _f32(x).copy()
    x = np.where(raw < F(-126), F(-126), raw)
    x = np.where(x > F(127), F(127), x)
    i = np.trunc(x).astype(np.int32)
    i = np.where(i > x, i - 1, i)
    f = x - i.astype(np.float32)
    p = F(1) + f * (F(0.69314718) + f * (F(0.24022651) + f * (F(0.05550411)
        + f * (F(0.00961813) + f * F(0.00133336)))))
    scale = ((i + 127).astype(np.uint32) << np.uint32(23)).view(np.float32)
    return np.where(raw < F(-126), F(0), scale * p)


def pow24(x: np.ndarray) -> np.ndarray:
    """jf_pow24: x <= 0 -> 0 else exp2(2.4 * log2(x))."""
    x = _f32(x)
    out = exp2(F(2.4) * log2(np.where(x > 0, x, F(1))))
    return np.where(x <= 0, F(0), out)


def cbrt(x: np.ndarray) -> np.ndarray:
    """jf_cbrt: exp2(log2(x)/3) then one Newton step."""
    x = _f32(x)
    y = exp2(log2(np.where(x > 0, x, F(1))) * F(0.33333334))
    y = y - (y * y * y - x) / (F(3) * y * y)
    return np.where(x <= 0, F(0), y)


def atan01(t: np.ndarray) -> np.ndarray:
    t = _f32(t)
    t2 = t * t
    return t * (F(0.99997726) + t2 * (F(-0.33262347) + t2 * (F(0.19354346)
        + t2 * (F(-0.11643287) + t2 * (F(0.05265332) + t2 * F(-0.01172120))))))


def atan2deg(y: np.ndarray, x: np.ndarray) -> np.ndarray:
    y, x = _f32(y), _f32(x)
    ax, ay = np.abs(x), np.abs(y)
    low = ay <= ax
    num = np.where(low, ay, ax)
    den = np.where(low, np.where(ax == 0, F(1), ax), np.where(ay == 0, F(1), ay))
    at = atan01(num / den)
    a = np.where(low, at, F(1.5707963267948966) - at)
    a = np.where(x < 0, F(3.141592653589793) - a, a)
    a = np.where(y < 0, -a, a)
    a = a * F(57.29577951308232)
    a = np.where(a < 0, a + F(360), a)
    return np.where((ax == 0) & (ay == 0), F(0), a)


def sincos_deg(d: np.ndarray):
    d = _f32(d).copy()
    d = np.where(d >= 180, d - 360, d)
    d = np.where(d < -180, d + 360, d)
    sgn = np.where((d > 90) | (d < -90), F(-1), F(1))
    d = np.where(d > 90, F(180) - d, d)
    d = np.where(d < -90, F(-180) - d, d)
    x = d * F(0.017453292519943295)
    x2 = x * x
    sn = x * (F(1) - x2 * (F(0.16666667) - x2 * (F(0.0083333310) - x2 * (F(0.00019840874)
        - x2 * F(2.7525562e-6)))))
    cs = F(1) - x2 * (F(0.5) - x2 * (F(0.041666638) - x2 * (F(0.0013888378)
        - x2 * (F(2.4760495e-5) - x2 * F(2.6051615e-7)))))
    return sn, sgn * cs


# ------------------------------------------------------------------ chain bits
def tone_at(tone: np.ndarray, idx: np.ndarray) -> np.ndarray:
    """jf_tone_at on one channel's table."""
    i = np.clip(np.trunc(idx), 0, K.NTONE - 2).astype(np.int64)
    f = idx - i.astype(np.float32)
    return tone[i] + (tone[i + 1] - tone[i]) * f


def interp_lin(x: np.ndarray, ys: np.ndarray) -> np.ndarray:
    """jf_interp_lin(x, ys, n, 1)."""
    n = ys.shape[0]
    t = x * F(n - 1)
    t = np.clip(t, F(0), F(n - 1))
    i = np.minimum(np.trunc(t).astype(np.int64), n - 2)
    f = t - i.astype(np.float32)
    return ys[i] + (ys[i + 1] - ys[i]) * f


def knee(v: np.ndarray, kn) -> np.ndarray:
    kp, mp, km, mm = (F(x) for x in kn)
    neg = v < 0
    x = np.where(neg, -v, v)
    p0 = np.where(neg, km, kp)
    p1 = np.where(neg, mm, mp)
    bent = p0 + (x - p0) * p1
    out = np.where(x > p0, bent, v)
    return np.where(neg & (x > p0), -bent, out)


# ------------------------------------------------------------------ the chain
def code_rgb(xs, P, tone, split: bool | None = None) -> np.ndarray:
    """jf_chain_t in float32 with the camera's own approximations."""
    P = _f32(P)
    tone = _f32(tone).reshape(3, K.NTONE)
    xs = _f32(xs)
    if split is None:
        split = bool(np.any(P[9:18] != P[0:9]))

    rgb = np.empty(xs.shape, np.float32)
    for k in range(3):
        idx = (P[3 * k] * xs[..., 0] + P[3 * k + 1] * xs[..., 1] + P[3 * k + 2] * xs[..., 2]) * F(K.WHITE)
        idx = np.clip(idx, F(0), F(K.NTONE - 1))
        rgb[..., k] = np.clip(tone_at(tone[k], idx), F(0), F(1))

    if split:
        sh = np.zeros(xs.shape[:-1], np.float32)
        for k, w in enumerate((F(0.299), F(0.587), F(0.114))):
            idx = (P[9 + 3 * k] * xs[..., 0] + P[9 + 3 * k + 1] * xs[..., 1]
                   + P[9 + 3 * k + 2] * xs[..., 2]) * F(K.WHITE)
            idx = np.clip(idx, F(0), F(K.NTONE - 1))
            t1 = np.clip(tone_at(tone[k], idx), F(0), F(1))
            sh = sh + w * (t1 - rgb[..., k])
        rgb = np.clip(rgb + sh[..., None], F(0), F(1))

    q = P[45:]
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    y = q[0] * r + (F(1) - q[0] - q[1]) * g + q[1] * b
    cb = q[2] * (r - g) + q[3] * (b - g)
    cr = q[4] * (r - g) + q[5] * (b - g)
    cb = knee(cb, P[K.NK:K.NK + 4])
    cr = knee(cr, P[K.NK + 4:K.NK + 8])

    th = atan2deg(cr, cb)
    ch = np.sqrt(cb * cb + cr * cr)

    dh, gs, gl = q[6:30], q[30:54], q[54:78]
    t = th / F(15)
    a = np.minimum(np.trunc(t).astype(np.int64), 23)
    f = t - a.astype(np.float32)
    a1 = (a + 1) % 24
    dd = dh[a1] - dh[a]
    dd = np.where(dd < F(-15), dd + F(360), dd)
    c2 = ch * (gs[a] + (gs[a1] - gs[a]) * f)
    h2 = th + dh[a] + dd * f
    y2 = y + (gl[a] + (gl[a1] - gl[a]) * f - F(1)) * ch

    nodes = np.maximum.accumulate(q[78:95])
    y2 = interp_lin(y2, nodes)

    sn, cs = sincos_deg(h2)
    cb2 = c2 * cs
    cr2 = c2 * sn
    kr, kb = F(0.299), F(0.114)
    kg = F(1) - kr - kb
    R = y2 + F(2) * (F(1) - kr) * cr2
    B = y2 + F(2) * (F(1) - kb) * cb2
    G = (y2 - kr * R - kb * B) / kg
    return np.stack([R, G, B], axis=-1)


def lab709(rgb) -> np.ndarray:
    """jf_rgb_lab with the camera's pow24/cbrt."""
    c = np.clip(_f32(rgb), F(0), F(1))
    lin = pow24(c)
    X = (F(0.4123907993) * lin[..., 0] + F(0.3575843394) * lin[..., 1]
         + F(0.1804807884) * lin[..., 2]) / F(0.95047)
    Y = F(0.2126390059) * lin[..., 0] + F(0.7151686788) * lin[..., 1] + F(0.0721923154) * lin[..., 2]
    Z = (F(0.0193308187) * lin[..., 0] + F(0.1191947798) * lin[..., 1]
         + F(0.9505321522) * lin[..., 2]) / F(1.08883)
    thr = F(0.008856)
    fx = np.where(X > thr, cbrt(X), F(7.787) * X + F(16.0) / F(116))
    fy = np.where(Y > thr, cbrt(Y), F(7.787) * Y + F(16.0) / F(116))
    fz = np.where(Z > thr, cbrt(Z), F(7.787) * Z + F(16.0) / F(116))
    return np.stack([F(116) * fy - F(16), F(500) * (fx - fy), F(200) * (fy - fz)], axis=-1).astype(np.float64)


def lab(xs, P, tone, split: bool | None = None) -> np.ndarray:
    return lab709(code_rgb(xs, P, tone, split))


def packed_lab(pay: bytes, xs) -> np.ndarray:
    P, tone = K.params_from_payload(pay)
    return lab(xs, P, tone)
