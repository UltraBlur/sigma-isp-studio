"""fp L "native controls": the stock Contrast and TONE the new LUT can ride on.

Ported from the read-only fp L port:

* ``fplsup/lut/native_lut_contrast.h`` — 11 stock contrast curves (levels -5..+5,
  index 5 neutral) and the integer map that applies one to a fitted RGB table;
* ``fplsup/lut/native_standard_tone.h`` — the stock YGAM curve decode, its
  Hermite evaluation and the composition with a fitted curve.

The contrast curves are read out of the fp L 3.02 MAIN image exactly the way
``fplsup/lut/native_controls_profile.py`` verifies its donor table: an 11-entry
directory at ``0xC09A6D44`` whose key must equal its index, pointing at
2048-entry uint16 curves (monotone, ending at 8190, the neutral one starting at
0).  Nothing is approximated here; the integer arithmetic is a line-by-line port.
"""

from __future__ import annotations

import os
import struct
from pathlib import Path

import numpy as np

from . import isp_params as K

MAIN_BASE = 0xC0000000
DATA_BASE = 0xC2F06A00
LVB_CURVES = 0xC09A6D44
DONOR_CURVE = 16
CONTRAST_LEVELS = 11
NEUTRAL_LEVEL = 5
TONE_N = 2048
TONE_MAX = 8190

#: where a local fp L 3.02 MAIN image is usually found; also honour $FPL_MAIN
DEFAULT_MAIN_CANDIDATES = (
    "fpSup-private/MAIN_c0000000.bin",
    "firmware/MAIN_c0000000.bin",
)

#: where a local fp L 3.02 DATA image is usually found; also honour $FPL_DATA
DEFAULT_DATA_CANDIDATES = (
    "fpSup-private/DATA_c2f06a00.bin",
    "firmware/DATA_c2f06a00.bin",
)


class NativeLimitsError(ValueError):
    """The supplied image does not carry the verified fp L contrast directory."""


# ------------------------------------------------------------------ locating
def _find_image(env_var: str, defaults: tuple[str, ...]) -> Path | None:
    env = os.environ.get(env_var)
    candidates = ([env] if env else []) + list(defaults)
    here = Path(__file__).resolve().parents[1]
    for candidate in candidates:
        try:
            path = Path(candidate).expanduser()
            if not path.is_absolute():
                path = (here / path).resolve()
            if path.is_file():
                return path
        except OSError:
            continue
    return None


def find_main_image() -> Path | None:
    """The first existing candidate for the fp L 3.02 MAIN image, else None."""
    return _find_image("FPL_MAIN", DEFAULT_MAIN_CANDIDATES)


def find_data_image() -> Path | None:
    """The first existing candidate for the fp L 3.02 DATA image, else None."""
    return _find_image("FPL_DATA", DEFAULT_DATA_CANDIDATES)


# ------------------------------------------------------------------ contrast
def contrast_curves(image: bytes) -> np.ndarray:
    """The 11 stock contrast curves, shape (11, 2048) uint16, as the ISP holds them."""
    curves = []
    for index in range(DONOR_CURVE - NEUTRAL_LEVEL, DONOR_CURVE + NEUTRAL_LEVEL + 1):
        at = LVB_CURVES + index * 8
        offset = at - MAIN_BASE
        if offset < 0 or offset + 8 > len(image):
            raise NativeLimitsError(f"contrast directory entry {index} is outside the image")
        key, pointer = struct.unpack_from("<II", image, offset)
        if key != index:
            raise NativeLimitsError(f"contrast directory entry {index} has key {key}")
        start = pointer - MAIN_BASE
        if start < 0 or start + 2 * TONE_N > len(image):
            raise NativeLimitsError(f"contrast curve {index} points outside the image")
        curve = np.frombuffer(image, "<u2", TONE_N, start).astype(np.int32)
        if curve[-1] != TONE_MAX or np.any(curve[1:] < curve[:-1]):
            raise NativeLimitsError(f"contrast curve {index} is not monotone up to {TONE_MAX}")
        curves.append(curve)
    curves = np.stack(curves)
    if curves[NEUTRAL_LEVEL][0] != 0:
        raise NativeLimitsError("the neutral contrast curve must start at zero")
    return curves.astype(np.uint16)


def contrast_map(base: np.ndarray, curve: np.ndarray) -> np.ndarray:
    """``lvb_native_contrast_map``: base table -> the code map for one level.

    The camera walks the code range and steps the output by rounded integer
    division; the port below keeps that exact arithmetic (including the
    remainder carry) so the map is identical, not merely close.
    """
    base = np.asarray(base, np.int64)
    curve = np.asarray(curve, np.int64)
    out = np.empty(TONE_MAX + 1, np.uint16)
    code = 0
    n = len(base)
    for i in range(n - 1):
        high = int(base[i + 1])
        if high <= code:
            continue
        low = int(base[i])
        span = high - low
        value = int(curve[i])
        rise = int(curve[i + 1]) - value
        remainder = span // 2 + (code - low) * rise
        while code < high:
            while remainder >= span:
                remainder -= span
                value += 1
            out[code] = value
            code += 1
            remainder += rise
    for rest in range(code, TONE_MAX + 1):
        out[rest] = curve[-1]
    return out


def apply_contrast(tone: np.ndarray, level: int, curves: np.ndarray) -> np.ndarray:
    """Add the stock contrast of ``level`` (-5..+5) to a fitted 3 x 2048 table."""
    if not 0 <= level < CONTRAST_LEVELS:
        raise ValueError(f"contrast level must be 0..{CONTRAST_LEVELS - 1}")
    tone = np.asarray(tone)
    if tone.shape != (3, TONE_N):
        raise ValueError("expected a 3 x 2048 tone table")
    if level == NEUTRAL_LEVEL:
        return tone.copy()
    mapping = contrast_map(curves[NEUTRAL_LEVEL], curves[level])
    clamped = np.clip(tone, 0, TONE_MAX).astype(np.int64)
    return mapping[clamped]


# ------------------------------------------------------------------ native tone
def tone_decode(words) -> tuple[np.ndarray, np.ndarray]:
    """``native_tone_decode``: 18 YGAM words -> (17 knots, 17 slopes)."""
    words = [int(w) & 0xFFFFFFFF for w in words]
    if len(words) < 18:
        raise ValueError("a YGAM curve is 18 words")
    if words[0] & 0xFFFF != 1 or words[0] >> 16 > 4095 or words[17] > 1023:
        raise ValueError("invalid YGAM words")
    knots = np.zeros(17, np.int64)
    slopes = np.zeros(17, np.int64)
    knots[0] = words[0] >> 16
    for i in range(16):
        knot = (words[1 + i // 2] >> (16 * (i & 1))) & 0xFFFF
        slope = (words[9 + i // 2] >> (16 * (i & 1))) & 0xFFFF
        if knot > 4096 or knot < knots[i] or slope > 1023:
            raise ValueError("invalid YGAM knot or slope")
        knots[i + 1] = knot
        slopes[i] = 2 * slope
    slopes[16] = 2 * words[17]
    return knots, slopes


def tone_eval(knots: np.ndarray, slopes: np.ndarray, x: int) -> int:
    """``native_tone_eval``: Hermite interpolation, knots every 256 codes."""
    if x >= 4096:
        return int(knots[16])
    segment = (x >> 8) & 0xF
    t = x & 255
    left = int(slopes[segment])
    right = int(slopes[segment + 1])
    delta = int(knots[segment + 1]) - int(knots[segment])
    cubic = left + right - 2 * delta
    quadratic = 3 * delta - 2 * left - right
    inner = (t * (quadratic + ((t * cubic) >> 8))) >> 8
    return int(knots[segment]) + ((t * (left + inner)) >> 8)


def tone_compose(native_words, lut_words) -> list[int]:
    """``native_tone_compose``: run the fitted curve through the stock tone curve."""
    native = [int(w) & 0xFFFFFFFF for w in native_words]
    lut = [int(w) & 0xFFFFFFFF for w in lut_words]
    if not native[0] & 1:
        return lut
    stock_knots, stock_slopes = tone_decode(native)
    look_knots, look_slopes = tone_decode(lut)
    # JFT's endpoint convention keeps the final fitted point
    look_knots[16] = look_knots[15] + look_slopes[15] // 2 + lut[17] - 1
    points = []
    for i in range(17):
        x = int(np.clip(look_knots[i], 0, 4095))
        y = int(np.clip(tone_eval(stock_knots, stock_slopes, x), 0, 4095))
        if i and y < points[-1]:
            y = points[-1]
        points.append(y)
    return K.ygam_words(points)


def stock_tone_words() -> list[int]:
    """A neutral (linear) stock tone curve, used when no camera curve is supplied.

    This is the identity reference: composing with it changes nothing, which is
    what the camera's "Standard" tone is relative to the fitted curve.
    """
    return K.ygam_words([int(round(4095 * v)) for v in np.linspace(0.0, 1.0, 17)])


# ------------------------------------------------------------------ UI helpers
def blend(original: np.ndarray, fitted: np.ndarray, amount: float) -> np.ndarray:
    """The camera's LUT amount: 0 % = untouched input, 100 % = the fitted chain."""
    if not 0.0 <= amount <= 1.0:
        raise ValueError("amount must be 0..1")
    return np.asarray(original) * (1.0 - amount) + np.asarray(fitted) * amount
