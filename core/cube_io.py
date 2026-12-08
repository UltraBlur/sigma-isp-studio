"""Strict ``.cube`` import, tetrahedral interpolation and diagnostic reporting.

Semantics follow the upstream ``fpSup/fpSup/lut/cube.py`` and the camera's
conversion: table rows have **red changing fastest** (indexed
``table[blue, green, red]``), a 1D shaper (when present) is applied before the
3D table, and ``DOMAIN_MIN``/``DOMAIN_MAX`` (or the newer
``LUT_*_INPUT_RANGE``) define the input coordinate.  The ``FPSUP_*`` comment
protocol is read exactly as ``fpSup/lut/library.py`` defines it.

Nothing here is "repaired" silently: every suspicious property of an import
becomes a :class:`Diagnostic` with a concrete fix hint.
"""

from __future__ import annotations

import hashlib
import shlex
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

MAX_SOURCE_BYTES = 16 * 1024 * 1024
HEADER_TAGS = {"TITLE", "LUT_1D_SIZE", "LUT_3D_SIZE", "DOMAIN_MIN", "DOMAIN_MAX",
               "LUT_1D_INPUT_RANGE", "LUT_3D_INPUT_RANGE"}
FPSUP_TAGS = {"FPSUP_INPUT_COLOR_SPACE": "input_space",
              "FPSUP_INPUT_GAMMA": "input_gamma",
              "FPSUP_OUTPUT_COLOR_SPACE": "output_space",
              "FPSUP_OUTPUT_GAMMA": "output_gamma",
              "FPSUP_COLOR_MATRIX": "color_matrix",
              "FPSUP_INPUT_RANGE": "input_range"}
FPSUP_MATRIX_TAGS = {"FPSUP_COLOR_MATRIX1": "matrix1", "FPSUP_COLOR_MATRIX2": "matrix2"}


@dataclass
class Diagnostic:
    code: str
    severity: str            # "error" | "warning" | "info"
    message: str
    hint: str = ""

    def as_dict(self) -> dict:
        return dict(code=self.code, severity=self.severity, message=self.message, hint=self.hint)


@dataclass
class Cube:
    title: str
    lut1d: np.ndarray | None                 # (N, 3)
    lut3d: np.ndarray | None                 # (N, N, N, 3), indexed [b, g, r]
    domain_min: np.ndarray = field(default_factory=lambda: np.zeros(3))
    domain_max: np.ndarray = field(default_factory=lambda: np.ones(3))
    input_range_1d: tuple = (0.0, 1.0)
    input_range_3d: tuple = (0.0, 1.0)
    metadata: dict = field(default_factory=dict)
    source_sha256: str = ""
    path: str = ""

    # -- construction ---------------------------------------------------
    @classmethod
    def read(cls, path) -> "Cube":
        path = Path(path)
        if path.stat().st_size > MAX_SOURCE_BYTES:
            raise ValueError(".cube exceeds 16 MiB")
        return cls.parse(path.read_bytes(), path=str(path))

    @classmethod
    def parse(cls, source: bytes, path: str = "") -> "Cube":
        if len(source) > MAX_SOURCE_BYTES:
            raise ValueError(".cube exceeds 16 MiB")
        text = source.decode("utf-8-sig")
        headers, values, metadata = {}, [], {}
        for line_no, line in enumerate(text.splitlines(), 1):
            stripped = line.strip()
            if stripped.startswith("#"):
                # FPSUP_* metadata lives in comments; a comment is never data
                parts = shlex.split(stripped[1:], comments=False)
            else:
                parts = shlex.split(line, comments=True)
            if not parts:
                continue
            key = parts[0]
            if key in HEADER_TAGS:
                if values:
                    raise ValueError(f"line {line_no}: header after the data")
                if key in headers:
                    raise ValueError(f"line {line_no}: duplicate {key}")
                headers[key] = parts[1:]
            elif key in FPSUP_TAGS or key in FPSUP_MATRIX_TAGS:
                name = (FPSUP_TAGS | FPSUP_MATRIX_TAGS)[key]
                if name in metadata:
                    raise ValueError(f"line {line_no}: duplicate {key}")
                metadata[name] = parts[1:]
            else:
                try:
                    values.append([float(v) for v in parts])
                except ValueError:
                    raise ValueError(f"line {line_no}: unexpected token {key!r}") from None

        lut1d, lut3d = None, None
        if "LUT_1D_SIZE" in headers:
            n = int(headers["LUT_1D_SIZE"][0])
            if n < 2:
                raise ValueError("LUT_1D_SIZE must be >= 2")
            block = np.asarray(values[:n], np.float64)
            if block.shape != (n, 3):
                raise ValueError("wrong number of 1D entries")
            lut1d = block
            values = values[n:]
        if "LUT_3D_SIZE" in headers:
            n = int(headers["LUT_3D_SIZE"][0])
            if not 2 <= n <= 129:
                raise ValueError("LUT_3D_SIZE out of range")
            block = np.asarray(values, np.float64)
            if block.shape != (n ** 3, 3):
                raise ValueError(f"expected {n ** 3} 3D entries, got {block.shape[0]}")
            lut3d = block.reshape(n, n, n, 3)     # [b, g, r] -- red fastest
            values = []
        if values:
            raise ValueError("trailing data beyond the declared table")
        if lut1d is None and lut3d is None:
            raise ValueError("a .cube needs LUT_1D_SIZE or LUT_3D_SIZE")

        domain_min = np.array([float(v) for v in headers.get("DOMAIN_MIN", ["0", "0", "0"])])
        domain_max = np.array([float(v) for v in headers.get("DOMAIN_MAX", ["1", "1", "1"])])
        if domain_min.shape != (3,) or domain_max.shape != (3,):
            raise ValueError("DOMAIN_MIN/MAX need three numbers")
        if np.any(domain_max <= domain_min):
            raise ValueError("DOMAIN_MAX must exceed DOMAIN_MIN")
        r1d = tuple(float(v) for v in headers.get("LUT_1D_INPUT_RANGE", [domain_min[0], domain_max[0]]))
        r3d = tuple(float(v) for v in headers.get("LUT_3D_INPUT_RANGE", [domain_min[0], domain_max[0]]))

        meta = {}
        for name, parts in metadata.items():
            if name in ("matrix1", "matrix2"):
                if len(parts) != 9:
                    raise ValueError(f"{name} needs nine coefficients")
                meta[name] = [float(v) for v in parts]
            else:
                if len(parts) != 1:
                    raise ValueError(f"{name} needs one value")
                meta[name] = parts[0]
        return cls(title=headers.get("TITLE", [""])[0], lut1d=lut1d, lut3d=lut3d,
                   domain_min=domain_min, domain_max=domain_max,
                   input_range_1d=r1d, input_range_3d=r3d, metadata=meta,
                   source_sha256=hashlib.sha256(source).hexdigest(), path=path)

    # -- queries --------------------------------------------------------
    @property
    def size3d(self) -> int:
        return 0 if self.lut3d is None else self.lut3d.shape[0]

    @property
    def size1d(self) -> int:
        return 0 if self.lut1d is None else self.lut1d.shape[0]

    @property
    def shaper(self) -> bool:
        return self.lut1d is not None and self.lut3d is not None

    def summary(self) -> dict:
        return dict(title=self.title, path=self.path, sha256=self.source_sha256,
                    size1d=self.size1d, size3d=self.size3d, shaper=self.shaper,
                    domain_min=self.domain_min.tolist(), domain_max=self.domain_max.tolist(),
                    input_range_1d=list(self.input_range_1d),
                    input_range_3d=list(self.input_range_3d),
                    metadata=self.metadata)

    # -- evaluation -----------------------------------------------------
    def _interp1d(self, rgb: np.ndarray) -> np.ndarray:
        n = self.size1d
        lo, hi = self.input_range_1d
        t = np.clip((rgb - lo) / (hi - lo) * (n - 1), 0.0, n - 1)
        i = np.minimum(np.floor(t).astype(np.int64), n - 2)
        f = t - i
        table = self.lut1d
        out = np.empty_like(t)
        for c in range(3):                      # each channel is an independent 1D table
            out[..., c] = table[i[..., c], c] * (1.0 - f[..., c]) + table[i[..., c] + 1, c] * f[..., c]
        return out

    def _interp3d(self, rgb: np.ndarray) -> np.ndarray:
        """Tetrahedral interpolation (the highest-accuracy .cube evaluation)."""
        n = self.size3d
        lo, hi = self.input_range_3d
        t = np.clip((rgb - lo) / (hi - lo) * (n - 1), 0.0, n - 1)
        i = np.minimum(np.floor(t).astype(np.int64), n - 2)
        f = t - i
        table = self.lut3d

        def corner(dr, dg, db):
            return table[i[..., 2] + db, i[..., 1] + dg, i[..., 0] + dr]

        c000 = corner(0, 0, 0)
        c100, c010, c001 = corner(1, 0, 0), corner(0, 1, 0), corner(0, 0, 1)
        c110, c101, c011 = corner(1, 1, 0), corner(1, 0, 1), corner(0, 1, 1)
        c111 = corner(1, 1, 1)

        fr, fg, fb = f[..., 0:1], f[..., 1:2], f[..., 2:3]
        # The six tetrahedra around the r=g=b diagonal.  Each case is written as
        # a full-array candidate and selected with np.where, so the conditions
        # stay (..., 1) and broadcast cleanly.
        out = c000
        cases = (
            ((fr >= fg) & (fg >= fb),
             c000 + fr * (c100 - c000) + fg * (c110 - c100) + fb * (c111 - c110)),
            ((fr >= fb) & (fb > fg),
             c000 + fr * (c100 - c000) + fb * (c101 - c100) + fg * (c111 - c101)),
            ((fg > fr) & (fr >= fb),
             c000 + fg * (c010 - c000) + fr * (c110 - c010) + fb * (c111 - c110)),
            ((fg >= fb) & (fb > fr),
             c000 + fg * (c010 - c000) + fb * (c011 - c010) + fr * (c111 - c011)),
            ((fb > fr) & (fr >= fg),
             c000 + fb * (c001 - c000) + fr * (c101 - c001) + fg * (c111 - c101)),
            ((fb > fg) & (fg > fr),
             c000 + fb * (c001 - c000) + fg * (c011 - c001) + fr * (c111 - c011)),
        )
        for condition, candidate in cases:
            out = np.where(condition, candidate, out)
        return out

    def apply(self, rgb) -> np.ndarray:
        """Evaluate the cube on code values (1D shaper first, then the 3D table)."""
        x = np.asarray(rgb, np.float64)
        if x.shape[-1] != 3:
            raise ValueError("cube input must be RGB")
        y = self._interp1d(x) if self.lut1d is not None else x
        if self.lut3d is not None:
            y = self._interp3d(y)
        return y


# ------------------------------------------------------------------ diagnostics
def _patch_set() -> np.ndarray:
    """0 / +-1 EV 24-patch code values (Rec.709, from the classic ColorChecker sRGB chart)."""
    base = np.array([
        [115, 82, 68], [194, 150, 130], [98, 122, 157], [87, 108, 67],
        [133, 128, 177], [103, 189, 170], [214, 126, 44], [80, 91, 166],
        [193, 90, 99], [94, 60, 108], [157, 188, 64], [224, 163, 46],
        [56, 61, 150], [70, 148, 73], [175, 54, 60], [231, 199, 31],
        [187, 86, 149], [8, 133, 161], [243, 243, 242], [200, 200, 200],
        [160, 160, 160], [122, 122, 121], [85, 85, 85], [52, 52, 52],
    ], np.float64) / 255.0
    return np.concatenate([np.clip(base * ev, 0.0, 1.0) for ev in (0.5, 1.0, 1.5)])


def _mean_chroma(rgb: np.ndarray) -> float:
    mx = rgb.max(axis=-1)
    mn = rgb.min(axis=-1)
    denom = np.maximum(mx, 1e-9)
    return float(np.mean((mx - mn) / denom))


def diagnose(cube: Cube) -> list[Diagnostic]:
    """Everything a user needs to know before fitting, plus the fix hint."""
    out: list[Diagnostic] = []
    patches = _patch_set()

    if not 2 <= cube.size3d <= 65:
        out.append(Diagnostic("SIZE_3D", "warning",
                              f"3D table of {cube.size3d} entries is unusual",
                              "65 is the camera's maximum; 17-33 is the practical range"))
    if cube.shaper:
        out.append(Diagnostic("SHAPER", "info",
                              f"1D shaper ({cube.size1d}) followed by 3D ({cube.size3d})",
                              "applied shaper-first, as the camera does"))

    if cube.lut3d is not None:
        rendered = cube.apply(patches)
        black = cube.apply(np.zeros((1, 3)))[0]
        white = cube.apply(np.ones((1, 3)))[0]
        if black.min() > 0.04:
            out.append(Diagnostic("LEGAL_RANGE_BLACK", "warning",
                                  f"black maps to {black.round(4).tolist()} (not 0)",
                                  "looks like video/legal range (16/255 = 0.0627); "
                                  "re-export as full/data range or the shadows will be lifted"))
        if white.max() < 0.94:
            out.append(Diagnostic("LEGAL_RANGE_WHITE", "warning",
                                  f"white maps to {white.round(4).tolist()} (not 1)",
                                  "looks like video/legal range (235/255 = 0.9216); "
                                  "re-export as full/data range or the highlights will be crushed"))

        target_chroma = _mean_chroma(patches)
        fit_chroma = _mean_chroma(rendered)
        ratio = fit_chroma / max(target_chroma, 1e-9)
        if ratio < 0.78:
            out.append(Diagnostic("LOW_SATURATION", "warning",
                                  f"mean chroma drops to {ratio:.2f}x the input",
                                  "the LUT was almost certainly authored in a wider space "
                                  "(P3 / ACES / DWG) or with RCM/ACES output; re-export for "
                                  "Rec.709 or re-fit it with --input-space of the authoring space"))
        elif ratio > 1.35:
            out.append(Diagnostic("HIGH_SATURATION", "info",
                                  f"mean chroma rises to {ratio:.2f}x the input",
                                  "expected for a saturation look; the fitter will cap it at the gamut edge"))

        outside = float(np.mean((rendered < -1e-4) | (rendered > 1 + 1e-4)))
        if outside > 0.02:
            out.append(Diagnostic("OUT_OF_RANGE", "warning",
                                  f"{100 * outside:.1f}% of the rendered patches leave 0..1",
                                  "the camera clips at the gamut edge; expect hue/saturation loss there"))

    if cube.metadata.get("output_space", "rec709") != "rec709" or \
            cube.metadata.get("output_gamma", "gamma24") != "gamma24":
        out.append(Diagnostic("OUTPUT_SPACE", "error",
                              "FPSUP_* metadata declares a non Rec.709 / Gamma 2.4 output",
                              "the camera's LUT path is Rec.709 / Gamma 2.4; re-export or drop the metadata"))
    if cube.metadata.get("input_space") and cube.metadata["input_space"] not in ("rec709", "srgb"):
        out.append(Diagnostic("INPUT_SPACE", "info",
                              f"author declares input {cube.metadata['input_space']}",
                              "pass the matching --input-space so the samples are read correctly"))

    if cube.lut3d is not None and patch_delta(cube) < 1e-6:
        out.append(Diagnostic("IDENTITY", "info", "the table is an identity LUT",
                              "nothing to fit, but it is a useful regression target"))
    return out


def patch_delta(cube: Cube) -> float:
    """Largest deviation from identity on the 24-patch 0 EV set."""
    base = _patch_set()[:24]
    return float(np.abs(cube.apply(base) - base).max())


def _safe_cube_title(title: str) -> str:
    cleaned = "".join(ch for ch in (title or "") if ord(ch) >= 32 and ch != '"').strip()
    return cleaned[:63] or "studio"


def ensure_fpsup_comments(
    cube_bytes: bytes | None,
    *,
    title: str,
    input_space: str = "rec709",
    input_gamma: str = "gamma24",
    color_matrix: str = "off",
    input_range: str = "unit",
    override_metadata: bool = False,
) -> tuple[bytes, dict]:
    """Ensure a ``.cube`` carries valid ``# FPSUP_*`` author comments and return its camera enums.

    - When ``cube_bytes`` is ``None``, synthesise a valid 2x2x2 identity ``.cube``
      with all four ``# FPSUP_*`` comments.
    - When ``cube_bytes`` already has both ``FPSUP_INPUT_COLOR_SPACE`` and
      ``FPSUP_INPUT_GAMMA`` and ``override_metadata`` is ``False``, keep the
      original bytes untouched and resolve the exact camera enums.
    - Otherwise (missing tags or ``override_metadata=True`` with changed values),
      rewrite/prepend the ``# FPSUP_*`` comment lines at the top (after any UTF-8
      BOM) so camera import matches the ``.JFT`` header 100%.
    """
    from . import jft_codec

    if cube_bytes is None:
        color, gamma, matrix, wants_fp = jft_codec.map_camera_enums(
            input_space, input_gamma, color_matrix, input_range
        )
        safe_title = _safe_cube_title(title)
        lines = [
            f'TITLE "{safe_title}"',
            f"# FPSUP_INPUT_COLOR_SPACE {input_space}",
            f"# FPSUP_INPUT_GAMMA {input_gamma}",
            f"# FPSUP_COLOR_MATRIX {color_matrix}",
            f"# FPSUP_INPUT_RANGE {input_range}",
            "LUT_3D_SIZE 2",
            "0.000000 0.000000 0.000000",
            "1.000000 0.000000 0.000000",
            "0.000000 1.000000 0.000000",
            "1.000000 1.000000 0.000000",
            "0.000000 0.000000 1.000000",
            "1.000000 0.000000 1.000000",
            "0.000000 1.000000 1.000000",
            "1.000000 1.000000 1.000000",
        ]
        final_bytes = ("\n".join(lines) + "\n").encode("utf-8")
        return final_bytes, dict(
            input_space=input_space,
            input_gamma=input_gamma,
            color_matrix=color_matrix,
            input_range=input_range,
            color=color,
            gamma=gamma,
            matrix=matrix,
            is_fp_range=wants_fp,
            modified=True,
        )

    cube = Cube.parse(cube_bytes)
    meta = cube.metadata
    has_space = "input_space" in meta and meta["input_space"] != "unset"
    has_gamma = "input_gamma" in meta and meta["input_gamma"] != "unset"
    has_matrix = "color_matrix" in meta and meta["color_matrix"] != "unset"
    has_custom_matrix = ("matrix1" in meta) or ("matrix2" in meta)
    has_range = "input_range" in meta

    norm_req_gamma = jft_codec.LEGACY_GAMMAS.get(input_gamma, input_gamma)
    if has_space and has_gamma:
        orig_space = meta["input_space"]
        orig_gamma = jft_codec.LEGACY_GAMMAS.get(meta["input_gamma"], meta["input_gamma"])
        orig_matrix = meta["color_matrix"] if has_matrix else ("custom" if has_custom_matrix else "off")
        orig_range = meta["input_range"] if has_range else "fp"
        if not override_metadata or (
            orig_space == input_space
            and orig_gamma == norm_req_gamma
            and orig_matrix == color_matrix
            and orig_range == input_range
        ):
            color, gamma, matrix, wants_fp = jft_codec.map_camera_enums(
                orig_space, orig_gamma, orig_matrix, orig_range
            )
            is_fp_range = wants_fp and jft_codec.is_plain_3d_cube(cube_bytes)
            return cube_bytes, dict(
                input_space=orig_space,
                input_gamma=orig_gamma,
                color_matrix=orig_matrix,
                input_range=orig_range,
                color=color,
                gamma=gamma,
                matrix=matrix,
                is_fp_range=is_fp_range,
                modified=False,
            )

    if override_metadata:
        eff_space = input_space
        eff_gamma = norm_req_gamma
        eff_matrix = color_matrix
        eff_range = input_range
    else:
        eff_space = meta["input_space"] if has_space else input_space
        eff_gamma = (
            jft_codec.LEGACY_GAMMAS.get(meta["input_gamma"], meta["input_gamma"])
            if has_gamma
            else norm_req_gamma
        )
        if has_space and not has_gamma and eff_space == "blackmagic-design" and eff_gamma not in jft_codec.BLACKMAGIC_GAMMAS and norm_req_gamma == "gamma24":
            eff_gamma = "blackmagic-film"
        if has_gamma and not has_space and eff_gamma in jft_codec.BLACKMAGIC_GAMMAS and eff_space != "blackmagic-design" and input_space == "rec709":
            eff_space = "blackmagic-design"
        eff_matrix = meta["color_matrix"] if has_matrix else ("custom" if has_custom_matrix else color_matrix)
        eff_range = meta["input_range"] if has_range else input_range

    color, gamma, matrix, wants_fp = jft_codec.map_camera_enums(
        eff_space, eff_gamma, eff_matrix, eff_range
    )

    bom = b"\xef\xbb\xbf" if cube_bytes.startswith(b"\xef\xbb\xbf") else b""
    body = cube_bytes[len(bom):]
    eol = b"\r\n" if b"\r\n" in body[:4095] else b"\n"

    # Strip placeholder "unset" tags (or overridden tags) so Cube.parse stays duplicate-free.
    strip_tags: set[str] = set()
    if override_metadata:
        strip_tags.update({"FPSUP_INPUT_COLOR_SPACE", "FPSUP_INPUT_GAMMA", "FPSUP_INPUT_RANGE"})
        if not (has_custom_matrix and eff_matrix == "custom"):
            strip_tags.add("FPSUP_COLOR_MATRIX")
    else:
        if not has_space and meta.get("input_space") == "unset":
            strip_tags.add("FPSUP_INPUT_COLOR_SPACE")
        if not has_gamma and meta.get("input_gamma") == "unset":
            strip_tags.add("FPSUP_INPUT_GAMMA")
        if not has_matrix and not has_custom_matrix and meta.get("color_matrix") == "unset":
            strip_tags.add("FPSUP_COLOR_MATRIX")
    if strip_tags:
        kept_lines = []
        for raw in body.splitlines(keepends=True):
            stripped = raw.decode("utf-8", errors="replace").strip()
            if stripped.startswith("#"):
                tokens = stripped[1:].lstrip().split(None, 1)
                if tokens and tokens[0] in strip_tags:
                    continue
            kept_lines.append(raw)
        body = b"".join(kept_lines)

    insert_lines: list[str] = []
    if override_metadata or not has_space:
        insert_lines.append(f"# FPSUP_INPUT_COLOR_SPACE {eff_space}")
    if override_metadata or not has_gamma:
        insert_lines.append(f"# FPSUP_INPUT_GAMMA {eff_gamma}")
    if (override_metadata or not has_matrix) and not (has_custom_matrix and eff_matrix == "custom"):
        insert_lines.append(f"# FPSUP_COLOR_MATRIX {eff_matrix}")
    if override_metadata or not has_range:
        insert_lines.append(f"# FPSUP_INPUT_RANGE {eff_range}")

    header_block = eol.join(line.encode("utf-8") for line in insert_lines) + eol
    final_bytes = bom + header_block + body
    is_fp_range = wants_fp and jft_codec.is_plain_3d_cube(final_bytes)
    return final_bytes, dict(
        input_space=eff_space,
        input_gamma=eff_gamma,
        color_matrix=eff_matrix,
        input_range=eff_range,
        color=color,
        gamma=gamma,
        matrix=matrix,
        is_fp_range=is_fp_range,
        modified=True,
    )
