"""Colour spaces, transfer curves and CIEDE2000.

The gamut primaries and transfer functions are **not** re-typed here: they are
loaded from the pinned upstream ``fpSup/fpSup/lut/color.py`` (SHA-256 checked on
every import), so the numbers the fitter uses are the same ones the camera's
conversion was validated against.  This module adds:

* ``acescct`` — the ACEScct log curve (published ACES constants), which upstream
  does not model;
* ``encode``/``decode`` with the sign-preserving behaviour upstream documents;
* ``CIEDE2000`` in NumPy and (via :mod:`core.deltae`) PyTorch.
"""

from __future__ import annotations

import hashlib
import importlib.util
from functools import lru_cache

import numpy as np

from . import paths

#: sha256 of fpSup/fpSup/lut/color.py at the pinned revision
COLOR_PY_SHA256 = "dd0134ac6e110cc02e3e0443f9480512495c5dac770e1d1d7a1748d7094910ae"

#: ACES AP1 primaries with the ACES white point (D60).  The upstream model has
#: AP0 only, so AP1 is built here from the published primaries and the *same*
#: Bradford D60->D65 adaptation the upstream keeps in :func:`to_xyz_matrix`.
#: This is used by the ACEScct preset, which is defined on AP1, not AP0.
ACES_AP1_PRIMARIES = ((0.713, 0.293), (0.165, 0.830), (0.128, 0.044))
ACES_WHITE = (0.32168, 0.33767)

#: ACES S-2014-004 "AP0 to AP1" matrix (D60 in, D60 out).  The Studio never
#: applies it directly (everything goes through XYZ), but it is the reference
#: the AP0 -> AP1 conversion is tested against.
AP0_TO_AP1 = np.array([
    [1.4514393161, -0.2365107469, -0.2149285693],
    [-0.0765537734, 1.1762296998, -0.0996759264],
    [0.0083161484, -0.0060324498, 0.9977163014],
], np.float64)
AP0_TO_AP1.flags.writeable = False

# fpSup/fpSup/lut/native/lvb.c L286-291: camera RGB (Q20) -> XYZ D65
CAM_TO_XYZ_STD = np.array(
    [[570889, 124374, 301362],
     [238996, 755001, 54578],
     [76447, -296584, 1362098]],
    np.float64,
) / (2 ** 20)
CAM_TO_XYZ_STD.flags.writeable = False

CAM_TO_XYZ_OFF = np.array(
    [[432423, 374954, 189248],
     [222968, 749909, 75699],
     [20270, 124985, 996705]],
    np.float64,
) / (2 ** 20)
CAM_TO_XYZ_OFF.flags.writeable = False

# ACEScct (ACES 1.3, S-2016-001): log-ish curve on AP1 linear
_CCT_A = 10.5402377416545
_CCT_B = 0.0729055341958355
_CCT_CUT = 0.0078125
_CCT_CUT_CODE = _CCT_A * _CCT_CUT + _CCT_B       # 0.155251141552511
_CCT_LOGS = 17.52
_CCT_LOGO = 9.72


@lru_cache(None)
def _upstream():
    paths.require(paths.COLOR_PY)
    data = paths.COLOR_PY.read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    if digest != COLOR_PY_SHA256:
        raise ValueError(f"fpSup color.py changed: {digest} != the pinned {COLOR_PY_SHA256}")
    spec = importlib.util.spec_from_file_location("fpupstream_color", paths.COLOR_PY)
    if spec is None or spec.loader is None:
        raise ValueError("cannot load the upstream colour model")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def gamuts() -> dict:
    return dict(_upstream().GAMUTS)


@lru_cache(None)
def _aces_ap1_to_xyz() -> np.ndarray:
    """AP1 (D60) -> XYZ D65, with the upstream's Bradford adaptation."""
    upstream = _upstream()
    primaries = np.array([[x, y, 1.0 - x - y] for x, y in ACES_AP1_PRIMARIES], np.float64).T
    white = upstream.xyz_white(ACES_WHITE)
    matrix = primaries * np.linalg.solve(primaries, white)
    matrix = upstream.adaptation(ACES_WHITE, (0.3127, 0.3290)) @ matrix
    matrix.flags.writeable = False
    return matrix


@lru_cache(None)
def _aces_ap1_from_xyz() -> np.ndarray:
    matrix = np.linalg.inv(_aces_ap1_to_xyz())
    matrix.flags.writeable = False
    return matrix


def to_xyz_matrix(gamut: str) -> np.ndarray:
    if gamut == "aces-ap1":
        return _aces_ap1_to_xyz()
    return _upstream().to_xyz_matrix(gamut)


def from_xyz_matrix(gamut: str) -> np.ndarray:
    if gamut == "aces-ap1":
        return _aces_ap1_from_xyz()
    return _upstream().from_xyz_matrix(gamut)


def camera_to_xyz_matrix(color_matrix: str = "standard", *, gamut: str | None = None) -> np.ndarray:
    """Camera RGB -> XYZ D65 matrix, matching ``lvb.c lvb_c2x`` (L322-326)."""
    if gamut == "fp-sensor":
        return CAM_TO_XYZ_STD
    if color_matrix == "off":
        return CAM_TO_XYZ_OFF
    if color_matrix == "standard":
        return CAM_TO_XYZ_STD
    raise ValueError(f"unknown color_matrix {color_matrix!r}; expected 'standard' or 'off'")


def transfer(values, curve: str, inverse: bool = False):
    """Linear <-> code.  ``acescct`` is local; everything else is upstream's."""
    x = np.asarray(values, dtype=np.float64)
    if curve == "acescct":
        if inverse:
            lo = x <= _CCT_CUT_CODE
            return np.where(lo, (x - _CCT_B) / _CCT_A,
                            2.0 ** (x * _CCT_LOGS - _CCT_LOGO))
        lo = x <= _CCT_CUT
        return np.where(lo, _CCT_A * x + _CCT_B,
                        (np.log2(np.maximum(x, _CCT_CUT)) + _CCT_LOGO) / _CCT_LOGS)
    return _upstream().transfer(x, curve, inverse=inverse)


def encode(linear, curve: str = "gamma24"):
    """Linear light -> code value."""
    return transfer(linear, curve, inverse=False)


def decode(code, curve: str = "gamma24"):
    """Code value -> linear light."""
    return transfer(code, curve, inverse=True)


CURVES = ("linear", "gamma24", "gamma26", "adobe-rgb", "bt709", "srgb", "acescct",
          "logc3-ei800", "logc4", "slog3", "vlog", "film5", "bmd-film", "intermediate")

FPSUP_GAMUTS = {
    "rec709": "709",
    "srgb": "709",
    "p3-d65": "p3d65",
    "p3-d60": "p3d60",
    "rec2020": "2020",
    "adobe-rgb": "adobe-rgb",
    "aces": "aces-ap0",
    "blackmagic-design": "fp-sensor",
}
FPSUP_CURVES = {
    "gamma24": "gamma24",
    "gamma26": "gamma26",
    "linear": "linear",
    "srgb": "srgb",
    "rec709": "bt709",
    "adobe-rgb": "adobe-rgb",
    "blackmagic-film": "bmd-film",
    "blackmagic-extended-video": "bmd-film",
}

SPACES = {
    "rec709-gamma24": ("709", "gamma24"),
    "srgb": ("709", "srgb"),
    "p3d65": ("p3d65", "gamma24"),
    "p3d60": ("p3d60", "gamma24"),
    "linear-709": ("709", "linear"),
    "linear-p3d60": ("p3d60", "linear"),
    "linear-2020": ("2020", "linear"),
    "linear-dwg": ("dwg", "linear"),
    "linear-aces-ap0": ("aces-ap0", "linear"),
    "adobe-rgb": ("adobe-rgb", "adobe-rgb"),
    "blackmagic-design": ("fp-sensor", "bmd-film"),
    "arri-logc3-ei800": ("awg3", "logc3-ei800"),
    "arri-logc4": ("awg4", "logc4"),
    "sony-slog3-cine": ("sgamut3cine", "slog3"),
    "sony-slog3": ("sgamut3", "slog3"),
    "panasonic-vlog": ("vgamut", "vlog"),
    "blackmagic-film-gen5": ("bmwg5", "film5"),
    "davinci-intermediate": ("dwg", "intermediate"),
    # ACEScct is a log curve on AP1 linear, not AP0.  The old binding used
    # AP0, which distorted every non-neutral colour before the curve.
    "acescct": ("aces-ap1", "acescct"),
}


def resolve_space(space: str) -> tuple[str, str]:
    """Resolve either a named :data:`SPACES` key or an ``<fpsup_space>/<fpsup_gamma>`` pair."""
    if space in SPACES:
        return SPACES[space]
    if "/" in space:
        fpsup_space, fpsup_gamma = space.split("/", 1)
        if fpsup_space in FPSUP_GAMUTS and fpsup_gamma in FPSUP_CURVES:
            gamut = FPSUP_GAMUTS[fpsup_space]
            curve = FPSUP_CURVES[fpsup_gamma]
            if (fpsup_space == "blackmagic-design") != (curve == "bmd-film"):
                raise ValueError(f"incompatible input space/gamma pair {space!r}")
            return gamut, curve
    raise ValueError(f"unknown space {space!r}; known: {', '.join(sorted(SPACES))}")


def to_xyz(values, space: str) -> np.ndarray:
    """Code values in ``space`` -> XYZ (D65-adapted, as upstream defines it)."""
    if space == "xyz-d65":
        return np.asarray(values, np.float64).copy()
    gamut, curve = resolve_space(space)
    return decode(values, curve) @ to_xyz_matrix(gamut).T


def from_xyz(values, space: str) -> np.ndarray:
    if space == "xyz-d65":
        return np.asarray(values, np.float64).copy()
    gamut, curve = resolve_space(space)
    return encode(np.asarray(values, np.float64) @ from_xyz_matrix(gamut).T, curve)


def convert(values, source: str, destination: str) -> np.ndarray:
    return from_xyz(to_xyz(values, source), destination)


# ------------------------------------------------------------------ CIEDE2000
DELTA_E_EPS = 1e-30
_DELTA_E_EPS_SQRT = DELTA_E_EPS ** 0.5       # subtracted back: ΔE(x, x) is exactly 0


def delta_e2000(lab1, lab2) -> np.ndarray:
    """CIE ΔE00 (kL = kC = kH = 1), vectorised over the leading axes.

    ``DELTA_E_EPS`` mirrors ``core.deltae``: it keeps the square roots defined at
    ΔE = 0 / the neutral axis (a no-op at 1e-15 scale on the value)."""
    a = np.asarray(lab1, np.float64)
    b = np.asarray(lab2, np.float64)
    L1, a1, b1 = a[..., 0], a[..., 1], a[..., 2]
    L2, a2, b2 = b[..., 0], b[..., 1], b[..., 2]

    C1 = np.sqrt(a1 * a1 + b1 * b1 + DELTA_E_EPS)
    C2 = np.sqrt(a2 * a2 + b2 * b2 + DELTA_E_EPS)
    Cb = (C1 + C2) / 2.0
    Cb7 = Cb ** 7
    G = 0.5 * (1.0 - np.sqrt(Cb7 / (Cb7 + 25.0 ** 7) + DELTA_E_EPS))
    a1p = (1.0 + G) * a1
    a2p = (1.0 + G) * a2
    C1p = np.sqrt(a1p * a1p + b1 * b1 + DELTA_E_EPS)
    C2p = np.sqrt(a2p * a2p + b2 * b2 + DELTA_E_EPS)
    h1p = np.where((b1 == 0) & (a1p == 0), 0.0, np.degrees(np.arctan2(b1, a1p)) % 360.0)
    h2p = np.where((b2 == 0) & (a2p == 0), 0.0, np.degrees(np.arctan2(b2, a2p)) % 360.0)

    dLp = L2 - L1
    dCp = C2p - C1p
    dhp = h2p - h1p
    dhp = np.where(dhp > 180.0, dhp - 360.0, dhp)
    dhp = np.where(dhp < -180.0, dhp + 360.0, dhp)
    dhp = np.where(C1p * C2p == 0, 0.0, dhp)
    dHp = 2.0 * np.sqrt(C1p * C2p + DELTA_E_EPS) * np.sin(np.radians(dhp / 2.0))

    Lbp = (L1 + L2) / 2.0
    Cbp = (C1p + C2p) / 2.0
    hsum = h1p + h2p
    habs = np.abs(h1p - h2p)
    hbp = np.where(C1p * C2p == 0, hsum,
                   np.where(habs <= 180.0, hsum / 2.0,
                            np.where(hsum < 360.0, (hsum + 360.0) / 2.0, (hsum - 360.0) / 2.0)))

    T = (1.0
         - 0.17 * np.cos(np.radians(hbp - 30.0))
         + 0.24 * np.cos(np.radians(2.0 * hbp))
         + 0.32 * np.cos(np.radians(3.0 * hbp + 6.0))
         - 0.20 * np.cos(np.radians(4.0 * hbp - 63.0)))
    dtheta = 30.0 * np.exp(-((hbp - 275.0) / 25.0) ** 2)
    Cbp7 = Cbp ** 7
    RC = 2.0 * np.sqrt(Cbp7 / (Cbp7 + 25.0 ** 7) + DELTA_E_EPS)
    SL = 1.0 + (0.015 * (Lbp - 50.0) ** 2) / np.sqrt(20.0 + (Lbp - 50.0) ** 2)
    SC = 1.0 + 0.045 * Cbp
    SH = 1.0 + 0.015 * Cbp * T
    RT = -np.sin(np.radians(2.0 * dtheta)) * RC

    tL = dLp / SL
    tC = dCp / SC
    tH = dHp / SH
    return (np.sqrt(np.maximum(tL * tL + tC * tC + tH * tH + RT * tC * tH, 0.0) + DELTA_E_EPS)
            - _DELTA_E_EPS_SQRT)


# ------------------------------------------------------------------ output encoding (M6.5)
#: Studio output encodings.  All three share sRGB/Rec.709 primaries and D65, so
#: a change of exponent never requires a new RGB->XYZ matrix.
OUTPUT_ENCODINGS = ("srgb-g22", "rec709-gamma24", "srgb")
DEFAULT_OUTPUT = "srgb-g22"
#: Camera compatibility evaluation (JFT protocol header, jf_rgb_lab) is fixed here.
PROTOCOL_ENCODING = "rec709-gamma24"

_OUTPUT_G22 = 2.2
_OUTPUT_G24 = 2.4


def _check_output(encoding: str) -> str:
    if encoding not in OUTPUT_ENCODINGS:
        raise ValueError(f"unknown output encoding {encoding!r}; expected one of {OUTPUT_ENCODINGS}")
    return encoding


def encode_output(linear, encoding: str = DEFAULT_OUTPUT) -> np.ndarray:
    """Display-linear light -> output code (V = L^(1/g), sign-preserving)."""
    _check_output(encoding)
    x = np.asarray(linear, np.float64)
    if encoding == "srgb-g22":
        return np.sign(x) * np.abs(x) ** (1.0 / _OUTPUT_G22)
    if encoding == "rec709-gamma24":
        return np.sign(x) * np.abs(x) ** (1.0 / _OUTPUT_G24)
    return _upstream().transfer(x, "srgb", inverse=False)


def decode_output(code, encoding: str = DEFAULT_OUTPUT) -> np.ndarray:
    """Output code -> display-linear light (L = V^g, sign-preserving)."""
    _check_output(encoding)
    x = np.asarray(code, np.float64)
    if encoding == "srgb-g22":
        return np.sign(x) * np.abs(x) ** _OUTPUT_G22
    if encoding == "rec709-gamma24":
        return np.sign(x) * np.abs(x) ** _OUTPUT_G24
    return _upstream().transfer(x, "srgb", inverse=True)


def convert_output_code(code, source: str, target: str) -> np.ndarray:
    """Re-encode codes from one output definition to another, exactly once.

    The primaries are shared, so this is a transfer-function change only:
    ``V_target = encode(decode(V_source))``.  Keeping it in one place is what
    prevents a double 2.4/2.2 conversion in the viewer or the exporter.
    """
    _check_output(source)
    _check_output(target)
    if source == target:
        return np.asarray(code, np.float64).copy()
    return encode_output(decode_output(code, source), target)


def display_code(code, output_encoding: str = DEFAULT_OUTPUT, canvas: str = "srgb",
                 inverse: bool = False) -> np.ndarray:
    """Map output code <-> what the Viewer canvas expects.

    The Viewer target is pure Gamma 2.2 on sRGB primaries (canvas label
    ``srgb``) or on P3-D65 (canvas label ``display-p3``).  On the sRGB canvas
    the 2.2 code is passed through unchanged; only a P3 canvas needs the
    linear-light matrix.  ``inverse`` is the eyedropper direction.
    """
    _check_output(output_encoding)
    x = np.asarray(code, np.float64)
    if canvas not in ("srgb", "display-p3"):
        raise ValueError(f"unknown canvas {canvas!r}; expected 'srgb' or 'display-p3'")
    if canvas == "srgb":
        if inverse:
            # canvas code is 2.2; recover the configured output code
            return convert_output_code(x, "srgb-g22", output_encoding)
        return convert_output_code(x, output_encoding, "srgb-g22")

    m709_to_p3 = from_xyz_matrix("p3d65") @ to_xyz_matrix("709")
    if inverse:
        lin_p3 = np.sign(x) * np.abs(x) ** _OUTPUT_G22
        lin709 = lin_p3 @ np.linalg.inv(m709_to_p3).T
        return encode_output(lin709, output_encoding)
    lin709 = decode_output(x, output_encoding)
    lin_p3 = lin709 @ m709_to_p3.T
    return np.sign(lin_p3) * np.abs(lin_p3) ** (1.0 / _OUTPUT_G22)
