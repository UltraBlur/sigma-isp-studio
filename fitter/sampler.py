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

import hashlib
from dataclasses import dataclass, field

import numpy as np
import torch

from core import checker, colorspace, cube_io, isp_numpy, isp_params as K, oracle

#: 24-patch chart as sRGB *codes* (the classic chart values)
CHART_SRGB = np.array([
    [115, 82, 68], [194, 150, 130], [98, 122, 157], [87, 108, 67],
    [133, 128, 177], [103, 189, 170], [214, 126, 44], [80, 91, 166],
    [193, 90, 99], [94, 60, 108], [157, 188, 64], [224, 163, 46],
    [56, 61, 150], [70, 148, 73], [175, 54, 60], [231, 199, 31],
    [187, 86, 149], [8, 133, 161], [243, 243, 242], [200, 200, 200],
    [160, 160, 160], [122, 122, 121], [85, 85, 85], [52, 52, 52],
], np.float64) / 255.0


#: cube output tag -> Studio output encoding
_OUTPUT_FROM_TAGS = {
    ("rec709", "gamma24"): "rec709-gamma24",
    ("srgb", "srgb"): "srgb",
    ("srgb", "gamma24"): "rec709-gamma24",
    ("rec709", "srgb"): "srgb",
    ("srgb", "gamma22"): "srgb-g22",
}


def default_source_output(cube: cube_io.Cube) -> tuple[str, bool, str]:
    """The source LUT's declared output encoding.

    ``(encoding, declared, reason)``.  An untagged cube is interpreted under the
    project default (srgb-g22) and reported as *not declared*, never silently
    presented as a measured property of the LUT.
    """
    space = cube.metadata.get("output_space")
    gamma = cube.metadata.get("output_gamma")
    if space in (None, "unset") and gamma in (None, "unset"):
        return (colorspace.DEFAULT_OUTPUT, False,
                "source output not declared; interpreted with the project default")
    pair = (space or "srgb", gamma or "gamma24")
    if pair in _OUTPUT_FROM_TAGS:
        return (_OUTPUT_FROM_TAGS[pair], True, f"declared by FPSUP_OUTPUT_* {pair[0]}/{pair[1]}")
    return (colorspace.DEFAULT_OUTPUT, False,
            f"unmapped source output tags {pair[0]}/{pair[1]}; using the project default")


@dataclass(frozen=True)
class TargetRender:
    """Target codes in ``isp_output`` plus the provenance of the conversion."""

    codes: np.ndarray              # (n, 3) target display codes in isp_output
    source_codes: np.ndarray       # the cube's output under source_output
    source_output: str
    isp_output: str
    converted: bool
    clipped_fraction: float        # display-domain clipping of the cube output
    source_declared: bool
    source_reason: str


@dataclass
class SampleSet:
    xs: np.ndarray            # (n, 3) camera RGB
    names: list[str]          # per-sample group tag
    weights: np.ndarray       # (n,) fit weights (>= 0)
    meta: dict = field(default_factory=dict)
    seed: int | None = None
    split: str = "train"       # "train" | "selection" | "test"
    version: str = "sampler-v1"
    index_digest: str = ""
    source_ids: list[str] | None = None

    def __len__(self):
        return len(self.xs)

    def groups(self) -> dict:
        out = {}
        for name in dict.fromkeys(self.names):
            mask = np.array([n == name for n in self.names])
            out[name] = int(mask.sum())
        return out

    def duplicates(self) -> dict:
        """How many rows repeat a previous row, per group."""
        seen = {}
        dup = {}
        for name, row in zip(self.names, self.xs):
            key = (name, row[0], row[1], row[2])
            if key in seen:
                dup[name] = dup.get(name, 0) + 1
            else:
                seen[key] = True
        return dup

    def summary(self) -> dict:
        groups = self.groups()
        weights = {}
        for name in groups:
            mask = np.array([n == name for n in self.names])
            weights[name] = float(np.sum(self.weights[mask]))
        return dict(total=int(len(self)), groups=groups, group_weights=weights,
                    split=self.split, seed=self.seed, version=self.version,
                    index_digest=self.index_digest[:16], meta=self.meta)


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


def render_target(cube: cube_io.Cube, xs: np.ndarray, space: str = CAMERA_LINEAR,
                  color_matrix: str = "off", *,
                  source_output: str | None = None,
                  isp_output: str = colorspace.DEFAULT_OUTPUT) -> TargetRender:
    """Camera RGB -> LUT input -> Cube.apply -> output conversion -> target codes.

    This is the single target path M6.5 requires: the cube's output is declared
    in ``source_output`` and re-encoded **once** into ``isp_output``.  Display
    clipping is recorded, never hidden.
    """
    declared = True
    reason = ""
    if source_output is None:
        source_output, declared, reason = default_source_output(cube)
    colorspace.decode_output([0.0], source_output)      # validate early
    colorspace.decode_output([0.0], isp_output)
    code_in = cube_input(xs, space, color_matrix=color_matrix)
    rendered = np.asarray(cube.apply(code_in), np.float64)
    clipped = np.any(rendered < -1e-6, axis=-1) | np.any(rendered > 1 + 1e-6, axis=-1)
    source_codes = np.clip(rendered, 0.0, 1.0)
    converted = source_output != isp_output
    codes = (colorspace.convert_output_code(source_codes, source_output, isp_output)
             if converted else source_codes.copy())
    return TargetRender(codes=np.clip(codes, 0.0, 1.0), source_codes=source_codes,
                        source_output=source_output, isp_output=isp_output,
                        converted=converted,
                        clipped_fraction=float(clipped.mean()) if len(clipped) else 0.0,
                        source_declared=declared, source_reason=reason)


def target_lab(cube: cube_io.Cube, xs: np.ndarray, space: str = CAMERA_LINEAR,
               color_matrix: str = "off", *, source_output: str | None = None,
               isp_output: str = colorspace.DEFAULT_OUTPUT) -> np.ndarray:
    """Camera RGB -> target code in ``isp_output`` -> Lab (configured EOTF)."""
    render = render_target(cube, xs, space, color_matrix,
                           source_output=source_output, isp_output=isp_output)
    return isp_numpy.output_code_to_lab(render.codes, isp_output)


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
                   color_matrix: str = "off", *, source_output: str | None = None,
                   isp_output: str = colorspace.DEFAULT_OUTPUT) -> np.ndarray:
    """The cube's own 3 x 2048 monotone neutral grey curve (matching upstream jft.py).

    Starting from the cube's exact 2048-point neutral response preserves the
    black point, steep shadow toe (indices 0..256), and highlight roll-off,
    instead of asking 9 linear knots to bend a straight line into Gamma 2.4.
    """
    t = np.arange(K.NTONE, dtype=np.float64) / K.WHITE
    grey = np.repeat(t[:, None], 3, axis=1)
    code_in = cube_input(grey, space, color_matrix=color_matrix)
    out = np.clip(cube.apply(code_in), 0.0, 1.0)
    if source_output is None:
        source_output = default_source_output(cube)[0]
    if source_output != isp_output:
        out = colorspace.convert_output_code(out, source_output, isp_output)
    return np.maximum.accumulate(np.clip(out, 0.0, 1.0), axis=0).T.copy()


# ------------------------------------------------------------------ M9 sampling
#: balanced/adaptive group budgets: count, group weight, description (M9.2)
GROUPS = {
    "dense": (3357, 0.25, "oracle.dense_samples, original values"),
    "uniform": (2048, 0.15, "SobolEngine cube, scrambled, fixed seed"),
    "exposure": (1024, 0.10, "peak = 0.18 x 2^EV, EV -8..+2 stratified"),
    "highlight": (1024, 0.12, "peak 1..2047/1918, above to 2, 2..4; single/multi channel"),
    "grey": (256, 0.10, "black point, dark anchors, linear/log ramps, near-neutral jitter"),
    "chart": (72, 0.08, "native Q20 chart (training only, never independent validation)"),
    "skin": (512, 0.06, "chart skin patches + skin_ramp perturbation (proxy)"),
    "gamut": (512, 0.04, "six faces, edges, corners, near-boundary"),
    "real": (1024, 0.10, "scene images, scene-equal, luminance/saturation strata"),
}
LEGACY_N = 3437


@dataclass(frozen=True)
class SamplingConfig:
    """Everything that decides what the fitter trains on."""

    profile: str = "balanced"
    seed: int = 302
    split: str = "train"
    counts: dict | None = None             # group -> count overrides
    group_weights: dict | None = None      # group -> weight overrides
    exposure_ev: tuple = (-8.0, 2.0)
    images: tuple = ()                     # real camera RGB arrays for adaptive
    include_real: bool = True

    def count(self, group: str) -> int:
        return int((self.counts or {}).get(group, GROUPS[group][0]))

    def weight(self, group: str) -> float:
        return float((self.group_weights or {}).get(group, GROUPS[group][1]))


class SamplingError(ValueError):
    """A sample set that cannot be used: empty, non-finite, tiny or all-black."""


def _validate_image(image, label: str) -> np.ndarray:
    arr = np.asarray(image, np.float64)
    if arr.ndim != 2 or arr.shape[1] != 3:
        raise SamplingError(f"{label}: expected an N x 3 camera-RGB array, got {arr.shape}")
    if arr.shape[0] < 16:
        raise SamplingError(f"{label}: image too small ({arr.shape[0]} pixels, need >= 16)")
    if not np.isfinite(arr).all():
        raise SamplingError(f"{label}: non-finite samples")
    if float(np.abs(arr).max()) <= 1e-9:
        raise SamplingError(f"{label}: all-black image")
    return arr


def _scaled_to_peak(direction: np.ndarray, peak) -> np.ndarray:
    """Scale a positive RGB direction so its maximum channel is ``peak``."""
    d = np.clip(direction, 1e-6, None)
    return d / d.max(axis=-1, keepdims=True) * np.asarray(peak)[..., None]


def _group_dense(orc) -> np.ndarray:
    return np.asarray((orc or oracle.default()).dense_samples(), np.float64)


def _group_uniform(n: int, seed: int) -> np.ndarray:
    if n <= 0:
        return np.empty((0, 3))
    engine = torch.quasirandom.SobolEngine(dimension=3, scramble=True, seed=seed)
    return engine.draw(n).numpy().astype(np.float64)


def _group_exposure(n: int, seed: int, ev_range=(-8.0, 2.0)) -> np.ndarray:
    rng = np.random.default_rng(seed)
    ev = np.linspace(ev_range[0], ev_range[1], n)
    rng.shuffle(ev)
    peak = 0.18 * np.power(2.0, ev)
    direction = rng.uniform(0.0, 1.0, (n, 3))
    # keep a share of near-neutral samples so the exposure group also covers greys
    neutral = rng.random(n) < 0.25
    direction[neutral] = 1.0
    out = _scaled_to_peak(direction, peak)
    jitter = rng.normal(0.0, 0.02, out.shape)
    out = np.clip(out + jitter, 0.0005, 4.0)
    return _scaled_to_peak(out, peak)


def _group_highlight(n: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    edges = (1.0, 2047.0 / 1918.0, 2.0, 4.0)
    out = np.empty((n, 3))
    for i in range(n):
        band = i % 3
        if band == 0:      # 1 .. 2047/1918
            peak = rng.uniform(edges[0], edges[1])
        elif band == 1:    # above the tone table's 1918 point, up to 2
            peak = rng.uniform(edges[1], edges[2])
        else:              # 2 .. 4, outside the camera's own numeric range
            peak = rng.uniform(edges[2], edges[3])
        if i % 2 == 0:     # single channel
            ch = rng.integers(0, 3)
            vec = np.full(3, rng.uniform(0.001, 0.35))
            vec[ch] = peak
        else:              # multi channel
            vec = rng.uniform(0.2, 1.0, 3)
            vec = vec / vec.max() * peak
        out[i] = vec
    return out


def _group_grey(n: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    dark = np.array([0.0, 0.001, 0.003, 0.006, 0.01, 0.02, 0.04, 0.07])
    rest = max(0, n - len(dark))
    linear = np.linspace(0.0, 1.0, rest - rest // 2)
    log = np.power(10.0, np.linspace(-3.0, 0.0, rest // 2))
    jitter_levels = np.clip(np.concatenate([dark, linear, log]), 0.0, 1.0)
    grey = np.repeat(jitter_levels[:, None], 3, axis=1)
    jitter = rng.normal(0.0, 0.0015, grey.shape)
    grey = np.clip(grey + jitter, 0.0, 1.0)
    return grey[:n]


def _group_chart() -> np.ndarray:
    return checker.chart()


def _group_skin(n: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    base = checker.chart()[[0, 1]]                     # dark skin / light skin
    ramp = skin_ramp(9)
    pool = np.vstack([base, ramp])
    picks = rng.integers(0, len(pool), n)
    scale = np.power(2.0, rng.uniform(-1.5, 1.0, n))
    out = pool[picks] * scale[:, None]
    out = out + rng.normal(0.0, 0.004, out.shape)
    return np.clip(out, 0.0, 4.0)


def _group_gamut(n: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    out = np.empty((n, 3))
    for i in range(n):
        kind = i % 3
        v = rng.random(3)
        if kind == 0:          # a face
            v[rng.integers(0, 3)] = rng.integers(0, 2)
        elif kind == 1:        # an edge: two coordinates pinned
            idx = rng.choice(3, size=2, replace=False)
            v[idx] = rng.integers(0, 2, 2)
        else:                  # corner / near boundary
            if i % 2 == 0:
                v = rng.integers(0, 2, 3).astype(np.float64)
            else:
                v = v / v.max()
                v = np.clip(v * rng.uniform(0.92, 1.0), 0.0, 1.0)
        out[i] = v
    return out


def _stratify_real(arr: np.ndarray, n: int, rng: np.random.Generator) -> np.ndarray:
    """Scene-internal strata by luma x saturation, proportional and logged."""
    luma = arr @ np.array([0.2126, 0.7152, 0.0722])
    mx, mn = arr.max(axis=1), arr.min(axis=1)
    sat = (mx - mn) / np.maximum(mx, 1e-9)
    lb = np.clip((luma / max(float(luma.max()), 1e-9) * 3).astype(int), 0, 2)
    sb = np.clip((sat * 2).astype(int), 0, 1)
    strata = lb * 2 + sb
    chosen = []
    for band in range(6):
        members = np.flatnonzero(strata == band)
        take = int(round(n * len(members) / len(arr)))
        if len(members) and take:
            chosen.append(rng.choice(members, min(take, len(members)), replace=False))
    if not chosen:
        return arr[rng.choice(len(arr), min(n, len(arr)), replace=False)]
    idx = np.concatenate(chosen)
    if len(idx) < n:
        rest = np.setdiff1d(np.arange(len(arr)), idx)
        idx = np.concatenate([idx, rng.choice(rest, min(n - len(idx), len(rest)), replace=False)])
    return arr[idx[:n]]


def _group_real(images, n: int, seed: int):
    rng = np.random.default_rng(seed)
    count = n if images else 0
    per = max(1, count // max(1, len(images)))
    parts, info = [], []
    for i, image in enumerate(images):
        arr = _validate_image(image, f"image[{i}]")
        want = per if i < len(images) - 1 else max(1, count - per * (len(images) - 1))
        sample = _stratify_real(arr, want, rng)
        parts.append(sample)
        over = float((sample.max(axis=1) > 1.0).mean())
        info.append(dict(source_id=f"image[{i}]", n=int(len(sample)),
                         over_white_fraction=over,
                         max=float(sample.max())))
    return (np.vstack(parts) if parts else np.empty((0, 3))), info


def _base_weights(group: str, n: int, xs: np.ndarray) -> np.ndarray:
    """Within-group importance ``a_i`` (dark emphasis, scene uniformity)."""
    if group == "grey":
        a = np.ones(n)
        # the first 8 rows are the legacy dark anchors: keep their emphasis
        a[:8] = np.array([16.0, 8.0, 6.0, 5.0, 4.0, 4.0, 3.0, 3.0])[: n]
        return a
    return np.ones(n)


def build(config: SamplingConfig, orc=None) -> SampleSet:
    """Build a train/selection/test sample set for the requested profile."""
    if config.profile not in ("balanced", "adaptive"):
        raise SamplingError(f"build() handles balanced/adaptive, not {config.profile!r}")
    counts = {g: config.count(g) for g in GROUPS}
    if config.profile == "adaptive":
        images = tuple(config.images or ())
        if not images:
            raise SamplingError("profile 'adaptive' requires at least one selected sample image")
        counts["real"] = max(1, counts["real"])
    else:
        images = tuple()
        counts["real"] = 0

    xs_parts, names, base_weights, meta = [], [], [], {}
    def add(group, xs):
        xs = np.asarray(xs, np.float64).reshape(-1, 3)
        if not len(xs):
            raise SamplingError(f"group {group!r} is empty")
        if not np.isfinite(xs).all():
            raise SamplingError(f"group {group!r} has non-finite samples")
        xs_parts.append(xs)
        names.extend([group] * len(xs))
        base_weights.append(_base_weights(group, len(xs), xs))
        meta[group] = dict(n=int(len(xs)), weight=config.weight(group),
                           note=GROUPS[group][2])

    add("dense", _group_dense(orc)[: counts["dense"]])
    add("uniform", _group_uniform(counts["uniform"], config.seed + 1))
    add("exposure", _group_exposure(counts["exposure"], config.seed + 2, config.exposure_ev))
    add("highlight", _group_highlight(counts["highlight"], config.seed + 3))
    add("grey", _group_grey(counts["grey"], config.seed + 4))
    add("chart", _group_chart()[: counts["chart"]])
    add("skin", _group_skin(counts["skin"], config.seed + 5))
    add("gamut", _group_gamut(counts["gamut"], config.seed + 6))
    if counts["real"]:
        real, real_info = _group_real(images, counts["real"], config.seed + 7)
        add("real", real)
        meta["real"]["sources"] = real_info

    weights = [np.asarray(w, np.float64) for w in base_weights]
    total_weight = sum(config.weight(g) for g in meta)
    for i, group in enumerate(meta):
        a = weights[i]
        p = config.weight(group)
        if config.profile == "balanced" and group != "real":
            p = p / (1.0 - GROUPS["real"][1])
        weights[i] = p * a / a.sum()
    xs = np.vstack(xs_parts)
    weights = np.concatenate(weights)
    weights = weights / weights.sum()
    if len(xs) < 2:
        raise SamplingError("sample set needs at least two points")
    set_ = SampleSet(xs=xs, names=names, weights=weights, meta=meta,
                     seed=config.seed, split=config.split, version="sampler-v2")
    set_.index_digest = hashlib.sha256(np.asarray(xs, "<f8").tobytes()).hexdigest()
    return set_


def _row_keys(xs: np.ndarray) -> set:
    """Exact-identity keys for overlap detection (camera RGB at 1e-12)."""
    arr = np.round(np.asarray(xs, np.float64), 12)
    return {tuple(row) for row in arr}


def overlap_report(train: SampleSet, valid: SampleSet,
                   ignore_names: tuple = ()) -> dict:
    """How much of ``valid`` is literally in ``train`` (and how much is the chart)."""
    keys = _row_keys(train.xs)
    ignore = set(ignore_names)
    overlap = 0
    for name, row in zip(valid.names, valid.xs):
        if name in ignore:
            continue
        if tuple(np.round(row, 12)) in keys:
            overlap += 1
    return dict(train=int(len(train)), validation=int(len(valid)),
                exact_rgb_overlap=int(overlap),
                chart_rows=int(sum(1 for n in valid.names if n == "chart")))


def validation_set(seed: int = 911, n: int = 4096, *,
                   exclude: SampleSet | None = None,
                   include_chart: bool = False) -> SampleSet:
    """A generic validation set that never contains a training row.

    The v1 validation set reused ``checker.chart()``, which is also a *training*
    group in balanced/adaptive mode: 72/72 rows overlapped.  Chart rows are now
    only included when explicitly asked for (and are then labelled ``chart`` so
    a gate can ignore them); every random row that happens to match a training
    row is removed.
    """
    rng = np.random.default_rng(seed)
    parts = [_group_uniform(n // 2, seed + 1),
             _group_highlight(n // 4, seed + 2), _group_exposure(n // 4, seed + 3),
             _group_grey(64, seed + 4)]
    names = (["uniform"] * (n // 2) + ["highlight"] * (n // 4)
             + ["exposure"] * (n // 4) + ["grey"] * 64)
    if include_chart:
        parts.insert(0, checker.chart())
        names = ["chart"] * 72 + names
    xs = np.vstack(parts)
    excluded = 0
    if exclude is not None:
        keys = _row_keys(exclude.xs)
        # the chart block may stay for a separately-labelled chart metric, but it
        # is never part of the independent validation used by the gate
        keep = np.array([(name == "chart") or (tuple(np.round(row, 12)) not in keys)
                         for name, row in zip(names, xs)])
        excluded = int((~keep).sum())
        xs = xs[keep]
        names = [name for name, keep_row in zip(names, keep) if keep_row]
    if len(xs) < 2:
        raise SamplingError("validation set is empty after removing training rows")
    w = np.full(len(xs), 1.0 / len(xs))
    set_ = SampleSet(xs=xs, names=names, weights=w, seed=seed, split="test",
                     version="sampler-v3")
    set_.index_digest = hashlib.sha256(np.asarray(xs, "<f8").tobytes()).hexdigest()
    remaining = 0
    if exclude is not None:
        keys = _row_keys(exclude.xs)
        remaining = sum(1 for name, row in zip(names, xs)
                        if name != "chart" and tuple(np.round(row, 12)) in keys)
    set_.meta["overlap"] = dict(excluded=int(excluded), remaining=int(remaining),
                                include_chart=bool(include_chart),
                                chart_excluded_from_gate=bool(include_chart))
    return set_


def audit(set_: SampleSet, *, clip_limit: float = 1.0) -> dict:
    """Structural checks a training set must pass before an expensive fit.

    Reports (never silently repairs): non-finite rows, empty groups, duplicate
    rows, out-of-hardware-range points, and the pre/post clip counts.
    """
    issues = []
    xs = np.asarray(set_.xs, np.float64)
    if not np.isfinite(xs).all():
        issues.append("non-finite samples")
    groups = set_.groups()
    empty = [g for g, n in groups.items() if n == 0]
    if empty:
        issues.append(f"empty groups: {empty}")
    if len(set_) < 2:
        issues.append("fewer than two samples")
    w = np.asarray(set_.weights, np.float64)
    if not np.isfinite(w).all() or np.any(w < 0):
        issues.append("invalid weights")
    over = xs.max(axis=1) > clip_limit
    return dict(n=int(len(set_)), groups=groups, duplicates=set_.duplicates(),
                nonfinite=not bool(np.isfinite(xs).all()),
                over_white=int(over.sum()),
                over_white_fraction=float(over.mean()) if len(xs) else 0.0,
                max=float(xs.max()) if len(xs) else None,
                min=float(xs.min()) if len(xs) else None,
                issues=issues)
