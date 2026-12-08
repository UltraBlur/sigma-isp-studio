"""Sample sets and target construction for the fitter.

Two things are decided here and must stay visible in every report:

1. **What the samples are.**  Camera RGB, white-normalised (1.0 = D65 white),
   treated as linear Rec.709 light.  The default set is the camera's own dense
   training set (``jf_dense_samples``, 3357 points) plus the 24-patch chart at
   -1/0/+1 EV, a grey ramp and a skin ramp.
2. **How a ``.cube`` is read.**  By default the camera's own conversion is
   mirrored: the cube is looked up at the camera RGB itself (``lvb_render``'s
   Q20-rounded input, white = 1.0) and its output is read as Rec.709 code
   (gamma 2.4) and converted to Lab with the camera's own ``jf_rgb_lab``.
   When the cube carries ``FPSUP_INPUT_GAMMA`` / ``FPSUP_INPUT_COLOR_SPACE``
   (or the user passes ``--input-space``), the input is encoded/gamut-mapped
   first, exactly as that metadata declares.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from core import colorspace, cube_io, isp_numpy, isp_params as K, oracle

#: 24-patch chart as sRGB *codes* (the classic chart values)
CHART_SRGB = np.array([
    [115, 82, 68], [194, 150, 130], [98, 122, 157], [87, 108, 67],
    [133, 128, 177], [103, 189, 170], [214, 126, 44], [80, 91, 166],
    [193, 90, 99], [94, 60, 108], [157, 188, 64], [224, 163, 46],
    [56, 61, 150], [70, 148, 73], [175, 54, 60], [231, 199, 31],
    [187, 86, 149], [8, 133, 161], [243, 243, 242], [200, 200, 200],
    [160, 160, 160], [122, 122, 121], [85, 85, 85], [52, 52, 52],
], np.float64) / 255.0


@dataclass
class SampleSet:
    xs: np.ndarray            # (n, 3) camera RGB
    names: list[str]          # per-sample group tag
    weights: np.ndarray       # (n,) fit weights (>= 0)

    def __len__(self):
        return len(self.xs)

    def groups(self) -> dict:
        out = {}
        for name in dict.fromkeys(self.names):
            mask = np.array([n == name for n in self.names])
            out[name] = int(mask.sum())
        return out


def chart_linear(rows: slice | None = None) -> np.ndarray:
    """The chart patches as linear light (sRGB decode), 24 x 3."""
    codes = CHART_SRGB if rows is None else CHART_SRGB[rows]
    return colorspace.decode(codes, "srgb")


def grey_ramp(n: int = 17) -> np.ndarray:
    return np.repeat(np.linspace(0.0, 1.0, n)[:, None], 3, axis=1)


def skin_ramp(n: int = 9) -> np.ndarray:
    """A few plausible skin tones (linear), varied in lightness."""
    base = np.array([0.42, 0.24, 0.19])
    return np.stack([base * (0.35 + 0.9 * i / (n - 1)) for i in range(n)])


def samples(kind: str = "chart+dense", orc=None) -> SampleSet:
    """Build a named sample set.  Unknown names raise rather than silently fitting air."""
    parts: list[tuple[str, np.ndarray, float]] = []
    dense_all = None
    if "dense" in kind:
        orc = orc or oracle.default()
        dense_all = orc.dense_samples().astype(np.float64)
        parts.append(("dense", dense_all, 1.0))
    if "chart" in kind:
        chart = chart_linear()
        for ev, tag in ((0.5, "chart-ev-1"), (1.0, "chart-ev0"), (1.5, "chart-ev+1")):
            parts.append((tag, np.clip(chart * ev, 0.0, 1.2), 4.0))
    if "grey" in kind:
        parts.append(("grey", grey_ramp(), 4.0))
    if "skin" in kind:
        parts.append(("skin", skin_ramp(), 3.0))
    # Anchor black point and dark shadow toe (matching upstream jft.py 0.1.7test dark_samples)
    # so the spline knots never lift pure black [0, 0, 0] into grey shadows.
    dark_levels = np.array([0.0, 0.001, 0.003, 0.006, 0.01, 0.02, 0.04, 0.07], np.float64)
    dark_rgb = np.repeat(dark_levels[:, None], 3, axis=1)
    dark_w = np.array([16.0, 8.0, 6.0, 5.0, 4.0, 4.0, 3.0, 3.0], np.float64)
    if not parts:
        raise ValueError(f"no samples selected for {kind!r}")
    parts.append(("dark", dark_rgb, dark_w))
    xs = np.concatenate([p[1] for p in parts])
    names = [p[0] for p in parts for _ in range(len(p[1]))]
    weights = np.concatenate([
        p[2] if isinstance(p[2], np.ndarray) else np.full(len(p[1]), p[2])
        for p in parts
    ])
    return SampleSet(xs=xs, names=names, weights=weights)


# ------------------------------------------------------------------ the cube
CAMERA_LINEAR = "camera-linear"


def cube_input(xs: np.ndarray, space: str = CAMERA_LINEAR,
               color_matrix: str = "off") -> np.ndarray:
    """Camera RGB -> the cube's input code values.

    ``camera-linear`` with ``color_matrix="off"`` is the raw pass-through: the
    table is looked up at the camera RGB with no pre-encoding.  With
    ``color_matrix="standard"``, camera sensor RGB is converted to XYZ via
    ``CAM_TO_XYZ_STD`` and mapped into Rec.709 (or the declared authoring
    gamut), matching ``lvb.c lvb_c2x``.
    """
    x = np.asarray(xs, np.float64)
    if color_matrix not in ("standard", "off"):
        raise ValueError(f"unknown color_matrix {color_matrix!r}; expected 'standard' or 'off'")
    if space == CAMERA_LINEAR:
        if color_matrix == "standard":
            xyz = x @ colorspace.CAM_TO_XYZ_STD.T
            return xyz @ colorspace.from_xyz_matrix("709").T
        return x
    try:
        gamut, curve = colorspace.resolve_space(space)
    except ValueError as exc:
        raise ValueError(f"unknown input space {space!r}") from exc
    xyz = x @ colorspace.camera_to_xyz_matrix(color_matrix, gamut=gamut).T
    rgb = xyz @ colorspace.from_xyz_matrix(gamut).T
    return colorspace.transfer(rgb, curve)


def target_lab(cube: cube_io.Cube, xs: np.ndarray, space: str = CAMERA_LINEAR,
               color_matrix: str = "off") -> np.ndarray:
    """Camera RGB -> the cube's rendered Rec.709 code -> Lab (camera's own conversion)."""
    code = cube_input(xs, space, color_matrix=color_matrix)
    rendered = cube.apply(code)
    if np.any(rendered < -1e-6) or np.any(rendered > 1 + 1e-6):
        # the camera clips at the gamut edge; clamping is the camera's behaviour,
        # recorded here so a report can show it rather than hide it
        rendered = np.clip(rendered, 0.0, 1.0)
    return isp_numpy.lab709(rendered)


def default_color_matrix(cube: cube_io.Cube) -> str:
    """Honour ``FPSUP_COLOR_MATRIX`` when ``off``/``standard``, else default to ``standard``."""
    mat = cube.metadata.get("color_matrix")
    if mat in ("off", "standard"):
        return mat
    return "standard"


def default_input_space(cube: cube_io.Cube) -> str:
    """Honour the author's FPSUP_INPUT_* tags when present, else the camera's own path."""
    space = cube.metadata.get("input_space")
    gamma = cube.metadata.get("input_gamma")
    if space == "unset":
        space = None
    if gamma == "unset":
        gamma = None
    if not space and not gamma:
        return CAMERA_LINEAR
    if gamma in ("blackmagic-film", "blackmagic-extended-video") and not space:
        space = "blackmagic-design"
    if space == "blackmagic-design" and not gamma:
        gamma = "blackmagic-film"
    eff_space = space or "rec709"
    eff_gamma = gamma or "gamma24"
    gamut = colorspace.FPSUP_GAMUTS.get(eff_space, "709")
    curve = colorspace.FPSUP_CURVES.get(eff_gamma, "gamma24")
    for key, (g, c) in colorspace.SPACES.items():
        if g == gamut and c == curve:
            return key
    if eff_space in colorspace.FPSUP_GAMUTS and eff_gamma in colorspace.FPSUP_CURVES:
        return f"{eff_space}/{eff_gamma}"
    return CAMERA_LINEAR


def measure(cube: cube_io.Cube, set_: SampleSet, space: str = CAMERA_LINEAR,
            color_matrix: str = "off"):
    """Targets for a cube: (Lab, Rec.709 code, input code)."""
    code_in = cube_input(set_.xs, space, color_matrix=color_matrix)
    code_out = np.clip(cube.apply(code_in), 0.0, 1.0)
    return isp_numpy.lab709(code_out), code_out, code_in


def neutral_tone_axis() -> np.ndarray:
    return K.linear_base_tone()


def cube_base_tone(cube: cube_io.Cube, space: str = CAMERA_LINEAR,
                   color_matrix: str = "off") -> np.ndarray:
    """The cube's own 3 x 2048 monotone neutral grey curve (matching upstream jft.py).

    Starting from the cube's exact 2048-point neutral response preserves the
    black point, steep shadow toe (indices 0..256), and highlight roll-off,
    instead of asking 9 linear knots to bend a straight line into Gamma 2.4.
    """
    t = np.arange(K.NTONE, dtype=np.float64) / K.WHITE
    grey = np.repeat(t[:, None], 3, axis=1)
    code_in = cube_input(grey, space, color_matrix=color_matrix)
    out = np.clip(cube.apply(code_in), 0.0, 1.0)
    return np.maximum.accumulate(out, axis=0).T.copy()
