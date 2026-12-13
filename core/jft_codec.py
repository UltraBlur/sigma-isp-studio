"""JFT1 core + JFC1 chart codec.

Byte-for-byte compatible with ``fpSup/fpSup/lut/jft.py`` (``pack``/``unpack``)
and with the camera's ``native/lvb.c`` acceptance rules.  The fp L 3.02 layer
(``fplsup/lut/import_jft.py``) adds further restrictions; ``fp_l_issues``
reports them, it never silently repairs a file.
"""

from __future__ import annotations

import hashlib
import struct

import numpy as np

from . import isp_params as K

HEADER_STRUCT = struct.Struct("<4I8s5I3I2I")

COLOR_SPACES = (
    "aces",
    "adobe-rgb",
    "blackmagic-design",
    "p3-d60",
    "p3-d65",
    "rec2020",
    "rec709",
    "srgb",
)
COMMON_GAMMAS = (
    "adobe-rgb",
    "gamma24",
    "gamma26",
    "linear",
    "rec709",
    "srgb",
)
BLACKMAGIC_GAMMAS = ("blackmagic-film",)
LEGACY_GAMMAS = {"blackmagic-extended-video": "blackmagic-film"}
MATRICES = ("standard", "off", "custom")
INPUT_RANGES = ("fp", "unit")


def fnv1a(data: bytes) -> int:
    h = 2166136261
    for b in data:
        h = ((h ^ b) * 16777619) & 0xFFFFFFFF
    return h


# ------------------------------------------------------------------ chart
def chart_block(core: bytes, chart: dict) -> bytes:
    patches = [int(v) & 0xFFFFFFFF for v in chart["patches"]]
    if len(patches) != K.CHART_PATCHES or not 0 <= int(chart["match"]) <= 100:
        raise ValueError("a chart is 48 halves and a match 0..100")
    b = struct.pack("<4I48I", K.CHART_MAGIC, K.CHART_BYTES, int(chart["match"]),
                    struct.unpack_from("<I", core, 56)[0], *patches)
    return b + struct.pack("<I", fnv1a(b))


def read_chart(data: bytes, core: int = K.HEADER + K.PAYLOAD):
    if len(data) == core:
        return None
    if len(data) != core + K.CHART_BYTES:
        raise ValueError("JFT length")
    b = data[core:]
    magic, size, match, core_fnv = struct.unpack_from("<4I", b)
    if (magic != K.CHART_MAGIC or size != K.CHART_BYTES or match > 100
            or core_fnv != struct.unpack_from("<I", data, 56)[0]
            or fnv1a(b[:-4]) != struct.unpack_from("<I", b, K.CHART_BYTES - 4)[0]):
        raise ValueError("JFT chart block")
    return dict(match=match, patches=list(struct.unpack_from("<48I", b, 16)))


def round_half_up(value: float) -> int:
    """``conv.c conv_round``: non-negative half-up (never Python's banker's rounding).

    The header stores ``round(100 * dE)`` and the match uses the same rounding;
    at exact halves ``round()`` would round to even and disagree with the camera
    by one unit (e.g. 0.025 -> 3 on the camera, 2 in Python).
    """
    value = float(value)
    if not np.isfinite(value):
        raise ValueError(f"cannot round non-finite {value!r}")
    return int(np.floor(value + 0.5)) if value >= 0 else -int(np.floor(-value + 0.5))


def chart_values(target_rgb, fit_rgb, mean_de) -> dict:
    """Target/fit display RGB (0..1) and the mean dE76 -> a chart dict."""
    def rgba(rgb):
        q = np.floor(np.clip(np.asarray(rgb, float), 0, 1) * 255 + 0.5).astype(int)
        return [int(r) << 24 | int(g) << 16 | int(b) << 8 | 0xFF for r, g, b in q]

    t, f = rgba(target_rgb), rgba(fit_rgb)
    return dict(match=match_percent(mean_de), patches=[v for p in zip(t, f) for v in p])


def match_percent(mean_de: float) -> int:
    """``jft.match_percent`` / native conv.c conv_pct."""
    m100 = round_half_up(100 * mean_de)
    tenth = (m100 * 6554 + 32768) >> 16
    return 0 if tenth >= 100 else 100 - tenth


# ------------------------------------------------------------------ codec
def encode(payload: bytes, key, stats=(0.0, 0.0, 0.0), *, jfit_version: int = K.JFIT_VERSION,
           axis: int = 1, chart: dict | None = None) -> bytes:
    """Payload + identity -> a complete JFT1 file (header + payload [+ JFC1])."""
    if len(payload) != K.PAYLOAD:
        raise ValueError(f"payload must be {K.PAYLOAD} bytes")
    if axis not in (1, K.AXIS_WIDE):
        raise ValueError("axis is 1 or 8")
    sha, color, gamma, amount, matrix = key
    sha = bytes(sha)
    if len(sha) < 8:
        raise ValueError("the identity sha is 8 bytes")
    version = K.VERSION if axis == 1 else K.VERSION_WIDE
    head = HEADER_STRUCT.pack(K.MAGIC, version, K.HEADER, K.HEADER + K.PAYLOAD, sha[:8],
                              int(color), int(gamma), int(amount), int(matrix),
                              int(jfit_version), *(round_half_up(100 * v) for v in stats),
                              fnv1a(payload), 0 if axis == 1 else axis)
    assert len(head) == K.HEADER
    core = head + payload
    return core + chart_block(core, chart) if chart is not None else core


def decode(data: bytes) -> dict:
    """Validate and split a JFT1 file; returns the same view as ``jft.unpack``."""
    if len(data) < K.HEADER:
        raise ValueError("JFT truncated header")
    magic, version, header_len, total = struct.unpack_from("<4I", data)
    if (magic != K.MAGIC or header_len != K.HEADER
            or total not in (K.HEADER + K.PAYLOAD, K.HEADER + K.PAYLOAD_V5, K.HEADER + K.PAYLOAD_V4)
            or len(data) not in (total, total + K.CHART_BYTES)):
        raise ValueError("not a JFT1 file")
    if version not in (K.VERSION, 3, 2):
        raise ValueError("JFT version")
    chart = read_chart(data, total)
    core = data[:total]
    (sha, color, gamma, amount, matrix, jv, e0, e1, e2, checksum, wide) = \
        struct.unpack_from("<8s5I3I2I", core, 16)
    if (version == K.VERSION) != (wide == 0) or wide not in (0, 8):
        raise ValueError("JFT axis word")
    payload = core[K.HEADER:]
    if fnv1a(payload) != checksum:
        raise ValueError("JFT payload checksum")
    hw = K.hw_from_payload(payload)
    return dict(key=(sha, color, gamma, amount, matrix), jfit_version=jv,
                stats=(e0 / 100, e1 / 100, e2 / 100), chart=chart, axis=wide or 1,
                version=version, hw=hw, payload=payload)


def encode_from_decode(parsed: dict) -> bytes:
    """Re-emit a parsed file byte-for-byte (the round-trip half of the codec test)."""
    return encode(parsed["payload"], parsed["key"], parsed["stats"],
                  jfit_version=parsed["jfit_version"], axis=parsed["axis"], chart=parsed["chart"])


# ------------------------------------------------------------------ fp L rules
def fp_l_issues(hw: dict, jfit_version: int = K.JFIT_VERSION, axis: int = 1) -> list[str]:
    """Every reason ``fplsup/lut/import_jft.py`` would reject these tables."""
    issues = []
    if axis != 1:
        issues.append("wide-axis (8x) curve: the fp L still-develop tables carry no axis metadata")
    if jfit_version not in (7, 8):
        issues.append(f"JFIT v{jfit_version}: fp L accepts only v7/v8")
    if hw["shift"] != 0:
        issues.append(f"matrix shift {hw['shift']}: the fp L still-develop path has only shift 0")
    for name in ("m1", "m2"):
        if not all(-1024 <= int(v) <= 1023 for v in hw[name]):
            issues.append(f"{name} beyond signed 11-bit")
    tone = np.asarray(hw["tone"])
    if tone.max() > 8190:
        issues.append("RGB curve value above 8190")
    hue = list(hw["ceq"][2])
    knee = hw.get("knee")
    if knee is not None:
        if max(knee[0], knee[2], knee[4], knee[6]) > 511:
            issues.append("CKNEE knee code above 511")
        if max(knee[1], knee[3], knee[5], knee[7]) > 24:
            issues.append("CKNEE slope code above 24")
    # one check for both rules (every forward step >= 683 words, exactly one turn)
    if not K.hue_in_order(hue):
        issues.append("CEQ destination hue angles do not follow the colour ring")
    return issues


def sha_prefix(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def camera_identity(cube_filename: str, cube_size: int) -> bytes:
    """``native/import.c imp_identity``: 32-byte CAM1 identity (zero dates)."""
    if not 0 <= cube_size <= 0xFFFFFFFF:
        raise ValueError(f"cube_size out of uint32 range: {cube_size}")
    sha = bytearray(32)
    sha[0:4] = b"CAM1"
    struct.pack_into("<I", sha, 4, cube_size)
    struct.pack_into("<I", sha, 20, fnv1a(cube_filename.encode("utf-8")))
    return bytes(sha)


def camera_jft_key(cube_filename: str, cube_size: int, *, color: int, gamma: int,
                   amount: int = 100, matrix: int = 1) -> tuple[bytes, int, int, int, int]:
    """Return ``(sha[:8], color, gamma, amount, matrix)`` for a CAM1 ``.cube``."""
    sha = camera_identity(cube_filename, cube_size)
    return (sha[:8], int(color), int(gamma), int(amount), int(matrix))


def map_camera_enums(input_space: str = "rec709", input_gamma: str = "gamma24",
                     color_matrix: str = "off", input_range: str = "unit") -> tuple[int, int, int, bool]:
    """Map ``FPSUP_*`` names to ``(color, gamma, matrix, is_fp_range)`` matching ``library.py`` / ``import.c``."""
    if input_space not in COLOR_SPACES:
        raise ValueError(f"unsupported input_space {input_space!r}")
    norm_gamma = LEGACY_GAMMAS.get(input_gamma, input_gamma)
    color = COLOR_SPACES.index(input_space)
    gammas = BLACKMAGIC_GAMMAS if color == 2 else COMMON_GAMMAS
    if norm_gamma not in gammas:
        raise ValueError(f"input_gamma {input_gamma!r} is incompatible with {input_space!r}")
    gamma = gammas.index(norm_gamma)
    if color_matrix not in MATRICES:
        raise ValueError(f"unsupported color_matrix {color_matrix!r}")
    matrix = MATRICES.index(color_matrix)
    if input_range not in INPUT_RANGES:
        raise ValueError(f"unsupported input_range {input_range!r}")
    return color, gamma, matrix, (input_range == "fp")


def _q20(token: str) -> int:
    from fractions import Fraction
    return round(Fraction(token) * (1 << 20))


def is_plain_3d_cube(cube_bytes: bytes) -> bool:
    """Mirror ``import.c imp_author``'s ``RNG_PLAIN`` check on the first 4095 bytes."""
    head = cube_bytes[:4095]
    if head.startswith(b"\xef\xbb\xbf"):
        head = head[3:]
    three = False
    flat = True
    q20_one = 1 << 20
    for raw in head.decode("latin-1").split("\n"):
        s = raw.rstrip("\r").lstrip(" \t")
        if s.startswith("LUT_3D_SIZE"):
            three = True
        elif s.startswith(("LUT_1D_SIZE", "LUT_1D_INPUT_RANGE")):
            flat = False
        elif s.startswith(("LUT_3D_INPUT_RANGE", "DOMAIN_MIN", "DOMAIN_MAX")):
            key = next(k for k in ("LUT_3D_INPUT_RANGE", "DOMAIN_MIN", "DOMAIN_MAX") if s.startswith(k))
            want = [0, q20_one] if key == "LUT_3D_INPUT_RANGE" else [q20_one if key == "DOMAIN_MAX" else 0] * 3
            vals = s[len(key):].split()
            try:
                if len(vals) < len(want) or [_q20(v) for v in vals[:len(want)]] != want:
                    flat = False
            except (ValueError, ZeroDivisionError):
                flat = False
    return three and flat


def sd_path(sha_hex: str, fp: bool = False) -> str:
    """``jft.path_for``: where the camera caches the converted LUT."""
    tail = "_fp.JFT" if fp else ".JFT"
    if sha_hex[:8].lower() == "43414d31":
        if len(sha_hex) < 48:
            raise ValueError("a camera identity needs bytes 20..23 (the name)")
        return f"fpSup/LUTDATA/{sha_hex[8:16]}{sha_hex[40:48]}{tail}"
    return f"fpSup/LUTDATA/{sha_hex[:16]}{tail}"
