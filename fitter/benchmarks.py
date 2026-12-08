"""Six synthetic benchmark cubes, each probing a different part of the chain."""

from __future__ import annotations

import numpy as np

from core import cube_io


def _build(fn, size: int, title: str) -> cube_io.Cube:
    lines = [f'TITLE "{title}"', f"LUT_3D_SIZE {size}"]
    grid = np.linspace(0.0, 1.0, size)
    for b in grid:
        for g in grid:
            for r in grid:
                value = np.array([r, g, b])
                out = np.clip(fn(value), -1.0, 2.0)
                lines.append(" ".join(f"{v:.6f}" for v in out))
    return cube_io.Cube.parse(("\n".join(lines) + "\n").encode())


def identity(v):
    return v


def s_curve(v, strength: float = 0.55):
    """A filmic S-curve around mid-grey, per channel."""
    x = np.clip(v, 0.0, 1.0)
    smooth = x * x * (3.0 - 2.0 * x)
    return x + strength * (smooth - x)


def film(v):
    """S-curve plus a warm lift and a shadow desaturation, the usual 'film' look."""
    y = s_curve(v, 0.6)
    lift = 0.012
    y = y + lift * (1.0 - y)
    y[..., 0] = y[..., 0] + 0.02 * (1.0 - y[..., 0])
    y[..., 2] = y[..., 2] - 0.015 * y[..., 2]
    lum = y @ np.array([0.2126, 0.7152, 0.0722])
    shadow = np.clip(1.0 - lum * 2.5, 0.0, 1.0)[..., None]
    return y * (1.0 - 0.12 * shadow) + lum[..., None] * 0.12 * shadow


def saturated(v, gain: float = 1.45):
    lum = v @ np.array([0.2126, 0.7152, 0.0722])
    return lum[..., None] + (v - lum[..., None]) * gain


def legal_range(v):
    """A video/legal-range export: black at 16/255, white at 235/255."""
    return 16.0 / 255.0 + v * (235.0 - 16.0) / 255.0


def hue_twist(v, degrees: float = 25.0):
    """Rotation about the neutral axis (a deliberately hard, out-of-gamut look)."""
    lum = v @ np.array([0.2126, 0.7152, 0.0722])
    chroma = v - lum[..., None]
    a = np.radians(degrees)
    c, s = np.cos(a), np.sin(a)
    rot = np.array([[0.213 + 0.787 * c - 0.213 * s, 0.715 - 0.715 * c - 0.715 * s, 0.072 - 0.072 * c + 0.928 * s],
                    [0.213 - 0.213 * c + 0.143 * s, 0.715 + 0.285 * c + 0.140 * s, 0.072 - 0.072 * c - 0.283 * s],
                    [0.213 - 0.213 * c - 0.787 * s, 0.715 - 0.715 * c + 0.715 * s, 0.072 + 0.928 * c + 0.072 * s]])
    return lum[..., None] + chroma @ rot.T


CASES = {
    "identity": (identity, 17),
    "s-curve": (s_curve, 17),
    "film": (film, 17),
    "saturated": (saturated, 17),
    "legal-range": (legal_range, 17),
    "hue-twist": (hue_twist, 17),
}


def make(name: str) -> cube_io.Cube:
    if name not in CASES:
        raise ValueError(f"unknown benchmark {name!r}; known: {', '.join(CASES)}")
    fn, size = CASES[name]
    return _build(fn, size, name)


def all_cases() -> dict:
    return {name: make(name) for name in CASES}
