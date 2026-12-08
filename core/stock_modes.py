"""fp L 3.02 stock Color Mode hardware table extractor and analyser.

Parses all six ISP catalogue tables under ``FPL_ISP_ROOT = 0xC2F28ECC`` and the
452-entry tone curve directory at ``FPL_CURVE_DIRECTORY = 0xC09A6D44`` from the
read-only fp L 3.02 ``MAIN_c0000000.bin`` and ``DATA_c2f06a00.bin`` images.

ISP Key <-> Color Mode mapping verified against ``MAIN_c0000000.bin``:
  * ``0xC02CE270`` (MakerNote ColorMode string emitter) + ``0xC02C5D88`` (Mono)
  * ``0xC09A6554`` (pointer table for keys 5..15)
  * ``0xC02D7E10`` + ``0xC0B6E6D8`` (boot YCMAT [Yr,Yg,Yb] init & Standard fallback)
  * ``0xC02D4F80`` + ``0xC02D11B8`` + ``0xC02D4628`` (curve slot & 3ch lookup)
  * ``0xC2E50F34`` (16-row UI COLOR table)
"""

from __future__ import annotations

import math
import struct
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np

from . import isp_params as K, jft_codec, native_controls as NC

MAIN_BASE = NC.MAIN_BASE                 # 0xC0000000
DATA_BASE = NC.DATA_BASE                 # 0xC2F06A00
FPL_ISP_ROOT = 0xC2F28ECC
FPL_CURVE_DIRECTORY = NC.LVB_CURVES      # 0xC09A6D44
FPL_CURVE_DIR_COUNT = 452
FPL_STOCK_DEFAULTS = 0xC0B6E6D8
FPL_COLOR_ENUM_TABLE = 0xC2E50F34
CONTRAST_NEUTRAL_OFFSET = 0              # curve_adjustment[key=0] == 0

#: Root slot layout: (offset, name, expected_count, stride)
ISP_ROOT_TABLES = (
    (0x08, "matrix_2", 35, 24),
    (0x10, "matrix_1", 34, 24),
    (0x28, "ycmat", 35, 20),
    (0x48, "curve_multiplier_keys", 12, 4),
    (0x50, "ceq", 36, 292),
    (0x70, "curve_mode", 36, 8),
)

#: Neutral chroma norm in YCMAT Q9: hypot(-86, 256, 256, -42)
_NEUTRAL_YCMAT_NORM = math.sqrt(86.0**2 + 256.0**2 + 256.0**2 + 42.0**2)
_ORG_L_STD = [512] * 24
_ORG_S_STD = [683] * 24
_ORG_H_STD = list(K.ORG_H)


@dataclass(frozen=True)
class StockModeSpec:
    id: str
    name: str
    fw_name: str
    isp_key: int
    ui_index: int
    notes: str = ""


#: Official 16 fp L 3.02 Color Modes in camera UI order (``0xC2E50F34``).
STOCK_MODE_SPECS: tuple[StockModeSpec, ...] = (
    StockModeSpec("standard", "Standard", "Standard", 0, 0,
                  "curve_mode key=0; M2/M1/YCMAT/CEQ use boot fallback 0xC0B6ED0C..0xC0B6EE5C"),
    StockModeSpec("vivid", "Vivid", "Vivid", 3, 1),
    StockModeSpec("neutral", "Neutral", "Neutral", 5, 2),
    StockModeSpec("portrait", "Portrait", "Portrait", 6, 3),
    StockModeSpec("landscape", "Landscape", "Landscape", 7, 4),
    StockModeSpec("cinema", "Cinema", "Cinematic", 8, 5,
                  "CEQ ORG_S=1024 (1.5x reference)"),
    StockModeSpec("warm_gold", "Warm Gold", "WarmGold", 9, 6,
                  "3-channel RGB curve; key=9 absent in matrix_1 -> M1=Identity"),
    StockModeSpec("teal_orange", "Teal & Orange", "TealAndOrange", 10, 7,
                  "CEQ ORG_S=1024 (1.5x reference)"),
    StockModeSpec("sunset_red", "Sunset Red", "SunsetRed", 11, 8),
    StockModeSpec("forest_green", "Forest Green", "ForestGreen", 12, 9),
    StockModeSpec("powder_blue", "Powder Blue", "PowderBlue", 13, 10),
    StockModeSpec("fov_classic_blue", "FOV Classic Blue", "FCBlue", 14, 11),
    StockModeSpec("fov_classic_yellow", "FOV Classic Yellow", "FCYellow", 15, 12),
    StockModeSpec("duotone", "Duotone", "DuoTone", 24, 13,
                  "3-channel split-tone RGB curve; ISP keys 24..33 hold 10 toning presets"),
    StockModeSpec("monochrome", "Monochrome", "Monochrome", 1, 14,
                  "ISP keys 1, 2, 16..23 share identical base tables (CEQ S=0)"),
    StockModeSpec("off", "OFF", "OFF", 36, 15,
                  "Identity matrices, BT.601 YCMAT, neutral CEQ, ~gamma 2.2 curve"),
)


class StockModesError(ValueError):
    """Raised when the supplied MAIN/DATA images lack the verified fp L 3.02 tables."""


def _read_bytes(main: bytes, data: bytes, addr: int, size: int) -> bytes:
    if addr >= DATA_BASE:
        off = addr - DATA_BASE
        if off < 0 or off + size > len(data):
            raise StockModesError(f"DATA read out of range: 0x{addr:08x}+{size}")
        return data[off:off + size]
    off = addr - MAIN_BASE
    if off < 0 or off + size > len(main):
        raise StockModesError(f"MAIN read out of range: 0x{addr:08x}+{size}")
    return main[off:off + size]


def _u32(main: bytes, data: bytes, addr: int, count: int = 1) -> tuple[int, ...]:
    return struct.unpack_from(f"<{count}I", _read_bytes(main, data, addr, 4 * count))


def _verify_firmware_anchors(main: bytes, data: bytes) -> None:
    """Verify key firmware getters/descriptors before reading tables."""
    # 0xC02D7E00: movw/movt r12, 0xC2F28ECC; mov r0, r12; bx lr
    w = _u32(main, data, 0xC02D7E00, 4)
    if w[2:] != (0xE1A0000C, 0xE12FFF1E):
        raise StockModesError("Unexpected FPL_ISP_ROOT getter at 0xC02D7E00")
    root_addr = (((w[0] >> 4) & 0xF000) | (w[0] & 0xFFF)) | ((((w[1] >> 4) & 0xF000) | (w[1] & 0xFFF)) << 16)
    if root_addr != FPL_ISP_ROOT:
        raise StockModesError(f"Unexpected ISP root address: 0x{root_addr:08x}")

    # 0xC02D7DF0: movw/movt r0, 0xC0B6E6D8; bx lr
    wf = _u32(main, data, 0xC02D7DF0, 3)
    if wf[2] != 0xE12FFF1E:
        raise StockModesError("Unexpected stock defaults getter at 0xC02D7DF0")
    def_addr = (((wf[0] >> 4) & 0xF000) | (wf[0] & 0xFFF)) | ((((wf[1] >> 4) & 0xF000) | (wf[1] & 0xFFF)) << 16)
    if def_addr != FPL_STOCK_DEFAULTS:
        raise StockModesError(f"Unexpected stock defaults struct: 0x{def_addr:08x}")

    # Curve directory descriptor (address, count) sits 8 bytes before directory
    desc = _u32(main, data, FPL_CURVE_DIRECTORY - 8, 2)
    if desc != (FPL_CURVE_DIRECTORY, FPL_CURVE_DIR_COUNT):
        raise StockModesError(f"Unexpected curve directory descriptor: {desc}")


def parse_isp_tables(main: bytes, data: bytes) -> dict:
    """Parse all 6 ISP tables under ``FPL_ISP_ROOT`` plus boot fallbacks & curves."""
    _verify_firmware_anchors(main, data)

    catalogue: dict[str, dict] = {}
    for root_off, name, expected_count, stride in ISP_ROOT_TABLES:
        ptr, count = _u32(main, data, FPL_ISP_ROOT + root_off, 2)
        if count != expected_count:
            raise StockModesError(f"Table {name} count {count} != expected {expected_count}")
        raw = _read_bytes(main, data, ptr, count * stride)
        catalogue[name] = {"pointer": ptr, "count": count, "stride": stride, "raw": raw}

    # Matrix 2 (+0x08) & Matrix 1 (+0x10): u32 key + 9x i16 (hardware table_order)
    def _parse_matrices(tbl_name: str) -> dict[int, list[int]]:
        tbl = catalogue[tbl_name]
        out: dict[int, list[int]] = {}
        for i in range(tbl["count"]):
            off = i * tbl["stride"]
            key = struct.unpack_from("<I", tbl["raw"], off)[0]
            vals = list(struct.unpack_from("<9h", tbl["raw"], off + 4))
            out[key] = vals
        return out

    matrix_2 = _parse_matrices("matrix_2")
    matrix_1 = _parse_matrices("matrix_1")

    # Boot fallbacks from 0xC0B6E6D8 (+0xE8 M1, +0xF0 M2, +0xF8 YCMAT, +0x128 CEQ)
    fb_m1_ptr = _u32(main, data, FPL_STOCK_DEFAULTS + 0xE8, 1)[0]
    fb_m2_ptr = _u32(main, data, FPL_STOCK_DEFAULTS + 0xF0, 1)[0]
    fb_yc_ptr = _u32(main, data, FPL_STOCK_DEFAULTS + 0xF8, 1)[0]
    fb_ceq_ptr = _u32(main, data, FPL_STOCK_DEFAULTS + 0x128, 1)[0]

    fb_m1 = list(struct.unpack_from("<9h", _read_bytes(main, data, fb_m1_ptr + 4, 18)))
    fb_m2 = list(struct.unpack_from("<9h", _read_bytes(main, data, fb_m2_ptr + 4, 18)))
    fb_yc = list(struct.unpack_from("<7h", _read_bytes(main, data, fb_yc_ptr + 4, 14)))
    fb_ceq_flat = struct.unpack_from("<144H", _read_bytes(main, data, fb_ceq_ptr + 4, 288))
    fb_ceq = [list(fb_ceq_flat[p * 24:(p + 1) * 24]) for p in range(6)]
    boot_y_weights = fb_yc[:3]  # [1224, 2403, 469] written by 0xC02D7E10

    # YCMAT (+0x28): u32 key + 7x i16; fill boot-initialized Yr/Yg/Yb when [0,0,0]
    yc_tbl = catalogue["ycmat"]
    ycmat: dict[int, list[int]] = {}
    for i in range(yc_tbl["count"]):
        off = i * yc_tbl["stride"]
        key = struct.unpack_from("<I", yc_tbl["raw"], off)[0]
        vals = list(struct.unpack_from("<7h", yc_tbl["raw"], off + 4))
        if vals[:3] == [0, 0, 0]:
            vals[:3] = boot_y_weights
        ycmat[key] = vals

    # Curve multiplier keys (+0x48): 12x u32 keys using 3-channel independent curves
    mult_tbl = catalogue["curve_multiplier_keys"]
    three_channel_keys = set(struct.unpack_from(f"<{mult_tbl['count']}I", mult_tbl["raw"]))

    # CEQ (+0x50): u32 key + 144x u16 (6 planes x 24: ORG L/S/H + TGT L/S/H)
    ceq_tbl = catalogue["ceq"]
    ceq: dict[int, list[list[int]]] = {}
    for i in range(ceq_tbl["count"]):
        off = i * ceq_tbl["stride"]
        key = struct.unpack_from("<I", ceq_tbl["raw"], off)[0]
        vals = struct.unpack_from("<144H", ceq_tbl["raw"], off + 4)
        ceq[key] = [list(vals[p * 24:(p + 1) * 24]) for p in range(6)]

    # Curve mode (+0x70): u32 key, u32 curve_base_idx
    cm_tbl = catalogue["curve_mode"]
    curve_mode: dict[int, int] = {}
    for i in range(cm_tbl["count"]):
        off = i * cm_tbl["stride"]
        key, base_idx = struct.unpack_from("<II", cm_tbl["raw"], off)
        curve_mode[key] = base_idx

    # Curve directory (452 entries of (idx, ptr) -> 2048x u16)
    dir_raw = _read_bytes(main, data, FPL_CURVE_DIRECTORY, FPL_CURVE_DIR_COUNT * 8)
    curve_dir: list[tuple[int, int]] = []
    for i in range(FPL_CURVE_DIR_COUNT):
        idx, ptr = struct.unpack_from("<II", dir_raw, i * 8)
        if idx != i:
            raise StockModesError(f"Curve directory index mismatch at {i}: got {idx}")
        curve_dir.append((idx, ptr))

    def read_curve_slot(slot: int) -> np.ndarray:
        if not 0 <= slot < FPL_CURVE_DIR_COUNT:
            raise StockModesError(f"Curve slot {slot} out of directory bounds 0..{FPL_CURVE_DIR_COUNT - 1}")
        _, ptr = curve_dir[slot]
        buf = _read_bytes(main, data, ptr, K.NTONE * 2)
        return np.frombuffer(buf, "<u2").copy()

    return {
        "matrix_2": matrix_2,
        "matrix_1": matrix_1,
        "ycmat": ycmat,
        "three_channel_keys": three_channel_keys,
        "ceq": ceq,
        "curve_mode": curve_mode,
        "read_curve_slot": read_curve_slot,
        "fallbacks": {
            "m1": fb_m1,
            "m2": fb_m2,
            "ycmat": fb_yc,
            "ceq": fb_ceq,
        },
        "boot_y_weights": boot_y_weights,
    }


def _estimate_curve_gamma(curve: np.ndarray) -> float:
    """Estimate effective tone gamma ``y ≈ x^gamma`` on ``x ∈ [0.05, 0.90]`` of 0..1918."""
    xs = np.arange(1, int(K.WHITE), dtype=np.float64) / float(K.WHITE)
    ys = np.asarray(curve[1:int(K.WHITE)], dtype=np.float64) / float(K.TONE_MAX)
    mask = (xs >= 0.05) & (xs <= 0.90) & (ys > 0.005) & (ys < 0.995)
    if int(mask.sum()) < 10:
        return 1.0
    lx = np.log(xs[mask])
    ly = np.log(ys[mask])
    denom = float(np.dot(lx, lx))
    if denom <= 1e-12:
        return 1.0
    return round(float(np.dot(lx, ly) / denom), 3)


def build_mode_entry(
    tables: dict,
    *,
    mode_id: str,
    name: str,
    fw_name: str,
    isp_key: int,
    ui_index: int | None = None,
    notes: str = "",
) -> dict:
    """Construct the standard Studio ``hw`` dict and structured analysis summary for one ISP Key."""
    fb = tables["fallbacks"]
    m2 = list(tables["matrix_2"].get(isp_key, fb["m2"]))
    m1 = list(tables["matrix_1"].get(isp_key, fb["m1"]))
    yc = list(tables["ycmat"].get(isp_key, fb["ycmat"]))
    ceq_6 = tables["ceq"].get(isp_key, fb["ceq"])
    org_l, org_s, org_h, tgt_l, tgt_s, tgt_h = ceq_6
    ceq_tgt = [list(tgt_l), list(tgt_s), list(tgt_h)]

    three_ch = isp_key in tables["three_channel_keys"]
    base_idx = tables["curve_mode"][isp_key]
    read_slot = tables["read_curve_slot"]
    if three_ch:
        if base_idx + 2 < FPL_CURVE_DIR_COUNT:
            slots = [base_idx + CONTRAST_NEUTRAL_OFFSET,
                     base_idx + CONTRAST_NEUTRAL_OFFSET + 1,
                     base_idx + CONTRAST_NEUTRAL_OFFSET + 2]
        else:
            slots = [base_idx, base_idx, base_idx]
        tone = np.stack([read_slot(s) for s in slots]).astype(np.int64)
    else:
        slot = base_idx + CONTRAST_NEUTRAL_OFFSET
        slots = [slot]
        c0 = read_slot(slot).astype(np.int64)
        tone = np.stack([c0, c0.copy(), c0.copy()])

    hw = {
        "shift": 0,
        "m2": m2,
        "m1": m1,
        "tone": tone,
        "ycmat": yc,
        "ceq": ceq_tgt,
        "ygam": NC.stock_tone_words(),
        "knee": None,
    }

    # Structured recipe analysis summary
    ceq_org_standard = (org_l == _ORG_L_STD and org_s == _ORG_S_STD and org_h == _ORG_H_STD)
    org_s_base = int(round(float(np.median(org_s))))

    dh_deg = [
        (((tgt_h[a] - org_h[a] + 32768) & 0xFFFF) - 32768) * 360.0 / 65536.0
        for a in range(24)
    ]
    steps_deg = [s * 360.0 / 65536.0 for s in K.hue_steps(tgt_h)]
    sat_eff = [tgt_s[a] / max(1, org_s[a]) for a in range(24)]
    sat_studio = [tgt_s[a] / 683.0 for a in range(24)]
    lum_eff = [tgt_l[a] / max(1, org_l[a]) for a in range(24)]

    yc_norm = math.sqrt(float(yc[3] ** 2 + yc[4] ** 2 + yc[5] ** 2 + yc[6] ** 2))
    yc_chroma_gain = round(yc_norm / _NEUTRAL_YCMAT_NORM, 3)

    gamma_rgb = [_estimate_curve_gamma(tone[c]) for c in range(3)]
    gamma_est = round(sum(gamma_rgb) / 3.0, 3)

    issues = jft_codec.fp_l_issues(hw)

    summary = {
        "m1_eq_m2": (m1 == m2),
        "three_channel_curve": three_ch,
        "curve_base_idx": int(base_idx),
        "curve_slots": slots,
        "ceq_org_standard": ceq_org_standard,
        "ceq_org_sat_base": org_s_base,
        "ceq_hue_max_deg": round(max(abs(v) for v in dh_deg), 2),
        "ceq_min_step_deg": round(min(steps_deg), 2),
        "ceq_sat_range": [round(min(sat_eff), 3), round(max(sat_eff), 3)],
        "ceq_studio_sat_range": [round(min(sat_studio), 3), round(max(sat_studio), 3)],
        "ceq_lum_range": [round(min(lum_eff), 3), round(max(lum_eff), 3)],
        "ycmat_chroma_gain": yc_chroma_gain,
        "curve_gamma_est": gamma_est,
        "curve_gamma_rgb": gamma_rgb,
        "tone_min": int(tone.min()),
        "tone_max": int(tone.max()),
        "fp_l_issues": issues,
        "m2_row_major": K.from_table_order(m2),
        "m1_row_major": K.from_table_order(m1),
        "notes": notes,
    }

    return {
        "id": mode_id,
        "name": name,
        "fw_name": fw_name,
        "isp_key": int(isp_key),
        "ui_index": ui_index,
        "hw": hw,
        "summary": summary,
    }


def extract_stock_modes(main: bytes, data: bytes) -> list[dict]:
    """Extract the 16 official fp L 3.02 Color Modes in camera UI order."""
    tables = parse_isp_tables(main, data)
    return [
        build_mode_entry(
            tables,
            mode_id=spec.id,
            name=spec.name,
            fw_name=spec.fw_name,
            isp_key=spec.isp_key,
            ui_index=spec.ui_index,
            notes=spec.notes,
        )
        for spec in STOCK_MODE_SPECS
    ]


def extract_all_isp_keys(main: bytes, data: bytes) -> list[dict]:
    """Extract every ISP key present in ``curve_mode`` (all 36 keys, incl. Duotone 24..33 & aux 34/35)."""
    tables = parse_isp_tables(main, data)
    spec_by_key = {spec.isp_key: spec for spec in STOCK_MODE_SPECS}

    def _label_for(key: int) -> tuple[str, str, str]:
        if key in spec_by_key:
            s = spec_by_key[key]
            return s.id, s.name, s.fw_name
        if key in (2, *range(16, 24)):
            return f"monochrome_k{key}", f"Monochrome (Key {key})", "Monochrome"
        if 24 <= key <= 33:
            idx = key - 24 + 1
            return f"duotone_{idx:02d}", f"Duotone #{idx} (Key {key})", "DuoTone"
        if key == 34:
            return "aux_key_34", "Internal Special (Key 34)", "Internal34"
        if key == 35:
            return "std_blend_anchor_35", "Standard Blend Anchor (Key 35)", "StdAnchor35"
        return f"key_{key}", f"Key {key}", f"Key{key}"

    out = []
    for key in sorted(tables["curve_mode"]):
        mid, name, fw_name = _label_for(key)
        spec = spec_by_key.get(key)
        out.append(
            build_mode_entry(
                tables,
                mode_id=mid,
                name=name,
                fw_name=fw_name,
                isp_key=key,
                ui_index=spec.ui_index if spec else None,
                notes=spec.notes if spec else "",
            )
        )
    return out


@lru_cache(maxsize=4)
def _cached_stock_modes(main_str: str, data_str: str) -> tuple[dict, ...]:
    main_bytes = Path(main_str).read_bytes()
    data_bytes = Path(data_str).read_bytes()
    return tuple(extract_stock_modes(main_bytes, data_bytes))


def load_stock_modes(
    main_path: Path | None = None,
    data_path: Path | None = None,
) -> list[dict] | None:
    """Locate local fp L 3.02 images and return the 16 stock modes, or ``None`` if absent."""
    main_p = main_path or NC.find_main_image()
    data_p = data_path or NC.find_data_image()
    if main_p is None or data_p is None:
        return None
    return list(_cached_stock_modes(str(main_p), str(data_p)))
