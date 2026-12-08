"""float64 form of the camera's ``jfit.c`` transcendental approximations.

The camera does not call libm.  ``jf_log2`` splits the float and runs a 5-term
atanh series; ``jf_exp2`` takes the integer part from the exponent bits and a
5-term Taylor on the fraction; ``jf_cbrt`` is ``exp2(log2/3)`` plus one Newton
step; ``jf_atan01`` and ``jf_sincos_deg`` are their own polynomials.

Those truncations cost ~1e-4 relative accuracy, which moves Lab by several
1e-3 near neutral.  Using *mathematically exact* transcendentals therefore
cannot match the camera by more than ~5e-3 no matter how careful the code is.

This module evaluates the **same polynomials in float64**: the truncation error
is reproduced (so the result agrees with the camera) while the arithmetic noise
drops to 1e-15 (so the engines agree with each other).  ``isp_hw`` keeps the
float32 version for the last few digits of fidelity.
"""

from __future__ import annotations

import numpy as np


def log2(x):
    x = np.asarray(x, np.float64)
    mant, e = np.frexp(np.where(x > 0, x, 1.0))       # x = mant * 2**e, mant in [0.5, 1)
    m = mant * 2.0                                    # m in [1, 2)
    e = e - 1
    t = (m - 1.0) / (m + 1.0)
    t2 = t * t
    poly = 0.33333333 + t2 * (0.2 + t2 * (0.14285714 + t2 * 0.11111111))
    return e + 2.8853900817779268 * t * (1.0 + t2 * poly)


def exp2(x):
    x = np.asarray(x, np.float64)
    i = np.floor(x)
    f = x - i
    p = 1.0 + f * (0.69314718 + f * (0.24022651 + f * (0.05550411
         + f * (0.00961813 + f * 0.00133336))))
    return np.ldexp(p, i.astype(np.int64))


def pow24(x):
    x = np.asarray(x, np.float64)
    out = exp2(2.4 * log2(np.where(x > 0, x, 1.0)))
    return np.where(x <= 0, 0.0, out)


def cbrt(x):
    x = np.asarray(x, np.float64)
    y = exp2(log2(np.where(x > 0, x, 1.0)) * 0.33333334)
    y = y - (y * y * y - x) / (3.0 * y * y)
    return np.where(x <= 0, 0.0, y)


def atan01(t):
    t = np.asarray(t, np.float64)
    t2 = t * t
    return t * (0.99997726 + t2 * (-0.33262347 + t2 * (0.19354346 + t2 * (-0.11643287
        + t2 * (0.05265332 + t2 * -0.01172120)))))


def atan2deg(y, x):
    y = np.asarray(y, np.float64)
    x = np.asarray(x, np.float64)
    ax, ay = np.abs(x), np.abs(y)
    low = ay <= ax
    num = np.where(low, ay, ax)
    den = np.where(low, np.where(ax == 0, 1.0, ax), np.where(ay == 0, 1.0, ay))
    at = atan01(num / den)
    a = np.where(low, at, 1.5707963267948966 - at)
    a = np.where(x < 0, 3.141592653589793 - a, a)
    a = np.where(y < 0, -a, a)
    a = a * 57.29577951308232
    a = np.where(a < 0, a + 360.0, a)
    return np.where((ax == 0) & (ay == 0), 0.0, a)


def sincos_deg(d):
    d = np.asarray(d, np.float64).copy()
    d = np.where(d >= 180.0, d - 360.0, d)
    d = np.where(d < -180.0, d + 360.0, d)
    sgn = np.where((d > 90.0) | (d < -90.0), -1.0, 1.0)
    d = np.where(d > 90.0, 180.0 - d, d)
    d = np.where(d < -90.0, -180.0 - d, d)
    x = d * 0.017453292519943295
    x2 = x * x
    sn = x * (1.0 - x2 * (0.16666667 - x2 * (0.0083333310 - x2 * (0.00019840874
        - x2 * 2.7525562e-6))))
    cs = 1.0 - x2 * (0.5 - x2 * (0.041666638 - x2 * (0.0013888378
        - x2 * (2.4760495e-5 - x2 * 2.6051615e-7))))
    return sn, sgn * cs
