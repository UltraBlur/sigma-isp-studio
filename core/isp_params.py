"""The 148-parameter ISP model, hardware quantisation and payload plumbing.

Every constant is copied from the pinned upstream sources:

* ``fpSup/fpSup/lut/native/jfit.c``  — P layout, CKNEE, CEQ safety, YGAM nodes
* ``fpSup/fpSup/lut/jft.py``         — payload layout, ``ygam_words``, ``quantise``
* ``fplsup/lut/import_jft.py``       — the fp L 3.02 acceptance limits

Parameter vector ``P`` (float, the "joint fit" layout)::

    P[0:9]     M2 rows, row-major  (chroma path)
    P[9:18]    M1 rows, row-major  (luma path; equal to M2 when tied)
    P[18:45]   3 x 9 tone-curve knot deltas (camera units, 0..1 scale)
    P[45]      yr          P[46] yb
    P[47]      cbr         P[48] cbb        P[49] crr        P[50] crb
    P[51:75]   24 CEQ hue shifts, degrees
    P[75:99]   24 CEQ saturation gains (1 = neutral)
    P[99:123]  24 CEQ luma gains (1 = neutral)
    P[123:140] 17 YGAM output nodes (0..1)
    P[140:148] CKNEE (knee, slope) x (+Cb, -Cb, +Cr, -Cr)
"""

from __future__ import annotations

import struct

import numpy as np

# ------------------------------------------------------------------ constants
MAGIC = 0x3154464A                    # 'JFT1'
VERSION = 1
VERSION_WIDE = 3
AXIS_WIDE = 8
HEADER = 64
NTONE = 2048
WHITE = 1918.0
CMAX = (NTONE - 1) / WHITE
TONE_MAX = 8190

PAYLOAD_V4 = 4 + 20 + 3 * NTONE * 2 + 16 + 72 * 2 + 18 * 4
PAYLOAD_V5 = PAYLOAD_V4 + 20
PAYLOAD = PAYLOAD_V5 + 16

NP, NK, KNEE_OFF = 148, 140, 8.0
KFIT_KN = 9                          # tone knots per channel
KNEE_DIV, SLOPE_DIV, KNEE_CODES, SLOPE_CODES = 1024, 16, 511, 24
KMAX, SMAX = 511 / 1024, 1.5          # jfit.c JF_KMAX / JF_SMAX

Q9 = 512.0                           # matrix / YCbCr Q9 scale
HUE_GAP, HUE_SAFE, HUE_FIT, HUE_WORDS = 3.75, 3.8, 4.75, 683

CHART_MAGIC = 0x3143464A             # 'JFC1'
CHART_BYTES = 212
CHART_PATCHES = 48

JFIT_VERSION = 8

ORG_H = (0, 2731, 5461, 8192, 10923, 13653, 16384, 19115, 21845, 24576, 27307, 30037,
         32768, 35499, 38229, 40960, 43691, 46421, 49152, 51883, 54613, 57344, 60075, 62805)

#: rows (row-major 3x3) -> payload order:  R(R,G,B), G(G,R,B), B(B,R,G)  (jf_unpack)
TO_TABLE = (0, 1, 2, 4, 3, 5, 8, 6, 7)
#: payload -> rows (the inverse of TO_TABLE; not the same permutation)
FROM_TABLE = (0, 1, 2, 4, 3, 5, 7, 8, 6)

#: neutral YCMAT: BT.601 forward so that the stage-6 inverse is exact
YC_NEUTRAL = (0.299, 0.114, -0.168736, 0.5, 0.5, -0.081312)

K601 = (0.299, 0.114)
KG601 = 1.0 - K601[0] - K601[1]

# Lab constants from jf_rgb_lab
M_RGB2XYZ = np.array([[0.4123907993, 0.3575843394, 0.1804807884],
                      [0.2126390059, 0.7151686788, 0.0721923154],
                      [0.0193308187, 0.1191947798, 0.9505321522]], dtype=np.float64)
WHITE_XYZ = np.array([0.95047, 1.0, 1.08883], dtype=np.float64)


# ------------------------------------------------------------------ helpers
def table_order(values) -> list:
    """Row-major 3x3 -> the firmware's table order."""
    flat = np.asarray(values, dtype=np.int64).reshape(9)
    return [int(flat[i]) for i in TO_TABLE]


def from_table_order(values) -> list:
    """The firmware's table order -> row-major 3x3."""
    flat = np.asarray(values, dtype=np.int64).reshape(9)
    return [int(flat[i]) for i in FROM_TABLE]


def in_q9_range(values) -> bool:
    """Signed 11-bit hardware field: -1024 .. 1023."""
    return all(-1024 <= int(v) <= 1023 for v in np.asarray(values).reshape(-1))


def _cdiv(a: int, b: int) -> int:
    q = abs(a) // abs(b)
    return q if (a >= 0) == (b > 0) else -q


def ygam_words(p) -> list:
    """17 12-bit Y outputs (x = 0, 256 .. 4096) -> the 18 shadow words.

    Verbatim from ``fpSup/fpSup/lut/jft.py`` (camera-checked 2026-11-04,
    lut-joint-05; the ISP's FUN_c0109768 + FUN_c010a160).
    """
    p = [int(v) for v in p]
    clamp = lambda v, lo, hi: max(lo, min(hi, v))
    y0 = min(p[0], 0xFFF)
    sl = [clamp(_cdiv((p[1] - p[0]) * 0x80 + 0x80, 256), 0, 0x3FF),
          clamp(_cdiv((p[2] - p[0]) * 0x80 + 0x100, 512), 0, 0x3FF)]
    for i in range(3, 17):
        sl.append(clamp(_cdiv((p[i] - p[i - 2]) * 0x80 + 0x100, 512), 0, 0x3FF))
    knots, prev = [], y0
    for i in range(15):
        prev = clamp(prev + sl[i] + sl[i + 1], 0, 0xFFF)
        knots.append(prev)
    last = clamp(p[16] - (knots[-1] + sl[15]) + 1, 0, 0x3FF)
    w = [1 | (y0 << 16)]
    seq = knots + [0x1000]
    for i in range(0, 16, 2):
        w.append(seq[i] | (seq[i + 1] << 16))
    for i in range(0, 16, 2):
        w.append(sl[i] | (sl[i + 1] << 16))
    w.append(last)
    return w


def ygam_nodes(words) -> list:
    """The 18 shadow words -> the 17 nodes the chain interpolates (jf_unpack)."""
    w = [int(v) & 0xFFFFFFFF for v in words]
    q = [0.0] * 17
    q[0] = (w[0] >> 16) / 4095.0
    for i in range(15):
        q[1 + i] = ((w[1 + i // 2] >> 16) if i & 1 else (w[1 + i // 2] & 0xFFFF)) / 4095.0
    q[16] = ((w[8] & 0xFFFF) + (w[16] >> 16) + w[17] - 1) / 4095.0
    return q


def hue_safe(dh):
    """``jf_hue_safe``: scale all shifts so every forward gap >= HUE_SAFE degrees."""
    dh = np.asarray(dh, dtype=np.float64).copy()
    d = dh - np.roll(dh, -1)
    bad = 15.0 - d < HUE_SAFE
    if bad.any():
        dh *= min(1.0, float(((15.0 - HUE_SAFE) / d[bad]).min()))
    return dh


def hue_steps(words) -> list:
    return [int((words[(k + 1) % 24] - words[k]) % 65536) for k in range(24)]


def hue_in_order(words, floor: int = HUE_WORDS) -> bool:
    st = hue_steps(words)
    return min(st) >= floor and sum(st) == 65536


def knee_on(P) -> bool:
    return len(P) > NK and float(P[NK]) < KNEE_OFF / 2


def knee_off(P) -> np.ndarray:
    out = np.zeros(NP, dtype=np.float64)
    out[:min(len(P), NP)] = np.asarray(P, dtype=np.float64)[:NP]
    for i in range(8):
        out[NK + i] = 1.0 if i & 1 else KNEE_OFF
    return out


def knee_codes(P):
    """P's CKNEE as the 8 hardware codes (knee, slope x +Cb, -Cb, +Cr, -Cr)."""
    if not knee_on(P):
        return None
    out = []
    for i, v in enumerate(np.asarray(P, np.float64)[NK:NK + 8]):
        div, top = (SLOPE_DIV, SLOPE_CODES) if i & 1 else (KNEE_DIV, KNEE_CODES)
        out.append(int(min(top, max(0, np.floor(float(np.float32(v) * np.float32(div)) + 0.5)))))
    return out


def knee_record(hw):
    k = hw.get("knee")
    if not k:
        return None
    return struct.pack("<I2H2B2H2B", 0, k[0], k[2], k[1], k[3], k[4], k[6], k[5], k[7])


def knee_values(codes) -> list:
    return [c / (SLOPE_DIV if i & 1 else KNEE_DIV) for i, c in enumerate(codes)]


# ------------------------------------------------------------------ neutral
def neutral_params() -> np.ndarray:
    """A fully neutral 148-parameter vector: identity matrices, flat tone, linear YGAM."""
    P = np.zeros(NP, dtype=np.float64)
    P[0:9] = np.eye(3).reshape(9)
    P[9:18] = np.eye(3).reshape(9)
    P[45:51] = YC_NEUTRAL
    P[51:75] = 0.0
    P[75:99] = 1.0
    P[99:123] = 1.0
    P[123:140] = np.linspace(0.0, 1.0, 17)
    P[NK:] = [KNEE_OFF, 1.0] * 4
    return P


def linear_base_tone() -> np.ndarray:
    """The neutral 3 x 2048 table: tone[i] = i / WHITE (clipped at 1), so the chain is the identity."""
    return np.tile(np.minimum(np.arange(NTONE, dtype=np.float64) / WHITE, 1.0), (3, 1))


# ------------------------------------------------------------------ quantise
def build_tone(P, base_tone) -> np.ndarray:
    """``jf_build_tone``: base_tone + the per-channel knot interpolation, monotone, 0..1."""
    P = np.asarray(P, np.float64)
    bt = np.asarray(base_tone, np.float64).reshape(3, NTONE)
    kx = np.linspace(0, NTONE - 1, KFIT_KN)
    ax = np.arange(NTONE, dtype=np.float64)
    d = P[18:45].reshape(3, KFIT_KN)
    out = np.empty((3, NTONE), np.float64)
    for k in range(3):
        v = bt[k] + np.interp(ax, kx, d[k])
        out[k] = np.clip(np.maximum.accumulate(v), 0.0, 1.0)
    return out


def quantise(P, base_tone):
    """P (148) + base tone (3 x 2048, 0..1) -> the hardware fields (``jft.quantise``)."""
    P = np.asarray(P, np.float64)
    M = P[:9].reshape(3, 3)
    M1 = P[9:18].reshape(3, 3)
    tone_float = build_tone(P, base_tone)
    for shift in range(3):
        q = np.round(M / 2 ** shift * Q9).astype(np.int64)
        q1 = np.round(M1 / 2 ** shift * Q9).astype(np.int64)
        if in_q9_range(table_order(q)) and in_q9_range(table_order(q1)):
            break
    else:
        raise ValueError("matrix beyond the hardware range")
    idx = np.minimum(np.arange(NTONE) << shift, NTONE - 1)
    tone = np.stack([np.round(TONE_MAX * tone_float[k][idx]) for k in range(3)]).astype(np.int64)

    post = P[45:]
    yr, yb = int(round(post[0] * 4096)), int(round(post[1] * 4096))
    yg = 4096 - yr - yb
    if not all(0 <= v <= 4095 for v in (yr, yg, yb)):
        raise ValueError(f"YCMAT Y beyond 12 bits: {yr},{yg},{yb}")
    cbr, cbb, crr, crb = (int(round(v * 512)) for v in post[2:6])
    ycmat = [yr, yg, yb, max(-511, min(511, cbr)), max(0, min(1023, cbb)),
             max(0, min(1023, crr)), max(-511, min(511, crb))]

    dh, gs, gl = hue_safe(post[6:30]), post[30:54], post[54:78]
    ceq = [[int(round(512 * g)) for g in gl],
           [int(round(683 * g)) for g in gs],
           [int(round(h + v * 65536 / 360)) % 65536 for h, v in zip(ORG_H, dh)]]
    if not hue_in_order(ceq[2]):
        raise ValueError("CEQ hue destinations out of order")

    yg_out = [int(round(4095 * v)) for v in np.maximum.accumulate(np.clip(post[78:95], 0, 1))]
    return dict(shift=shift, m2=table_order(q), tone=tone, ycmat=ycmat, ceq=ceq,
                ygam=ygam_words(yg_out[:17]), m1=table_order(q1), knee=knee_codes(P))


# ------------------------------------------------------------------ payload
def payload(hw) -> bytes:
    """The 12 580-byte payload (``jft.payload``)."""
    pay = struct.pack("<I9h2x", hw["shift"], *hw["m2"])
    pay += np.asarray(hw["tone"], "<u2").tobytes()
    pay += struct.pack("<7h2x", *hw["ycmat"])
    pay += struct.pack("<72H", *(v for plane in hw["ceq"] for v in plane))
    pay += struct.pack("<18I", *hw["ygam"])
    pay += struct.pack("<9h2x", *hw.get("m1", hw["m2"]))
    rec = knee_record(hw)
    pay += struct.pack("<I", 1) + rec[4:] if rec else bytes(16)
    assert len(pay) == PAYLOAD
    return pay


def hw_from_payload(pay: bytes) -> dict:
    """Bytes -> the hardware dict (mirror of ``jft.unpack``'s hardware part)."""
    if len(pay) < PAYLOAD_V4:
        raise ValueError("payload too short")
    shift, *m2 = struct.unpack_from("<I9h", pay)
    tone = np.frombuffer(pay[24:24 + 3 * NTONE * 2], "<u2").reshape(3, NTONE).copy()
    o = 24 + 3 * NTONE * 2
    ycmat = list(struct.unpack_from("<7h", pay, o))
    o += 16
    ceq_flat = list(struct.unpack_from("<72H", pay, o))
    o += 144
    ygam = list(struct.unpack_from("<18I", pay, o))
    o += 72
    m1 = list(struct.unpack_from("<9h", pay, o)) if len(pay) >= PAYLOAD_V5 else list(m2)
    o += 20
    knee = None
    if len(pay) >= PAYLOAD:
        on, ka, kc, sa, sc, kb, kd, sb, sd = struct.unpack_from("<I2H2B2H2B", pay, o)
        if on > 1:
            raise ValueError("JFT CKNEE block")
        knee = [ka, sa, kc, sc, kb, sb, kd, sd] if on else None
    return dict(shift=shift, m2=m2, tone=tone, ycmat=ycmat,
                ceq=[ceq_flat[:24], ceq_flat[24:48], ceq_flat[48:]], ygam=ygam, m1=m1, knee=knee)


def params_from_payload(pay: bytes):
    """``jf_unpack`` exactly: payload -> (P[148], tone[3, 2048] as the chain uses it)."""
    hw = hw_from_payload(pay)
    P = np.zeros(NP, np.float64)

    for g, m in enumerate((hw["m2"], hw["m1"])):
        rows = [m[i] for i in FROM_TABLE]
        P[9 * g:9 * g + 9] = np.asarray(rows, np.float64) / Q9

    tone = hw["tone"].astype(np.float64) / TONE_MAX

    # jf_unpack: q[0] = yr (yc+0), q[1] = yb (yc+4), q[2..5] = cbr,cbb,crr,crb (yc+6..)
    yc = hw["ycmat"]
    P[45] = yc[0] / 4096.0
    P[46] = yc[2] / 4096.0
    for k in range(4):
        P[47 + k] = yc[3 + k] / Q9

    for a in range(24):
        P[99 + a] = hw["ceq"][0][a] / 512.0
        P[75 + a] = hw["ceq"][1][a] / 683.0
        org = int((float(a) * 2730.6667) + 0.5)
        d = int(((hw["ceq"][2][a] - org + 32768) & 0xFFFF) - 32768)
        P[51 + a] = float(d) * 0.0054931640625

    P[123:140] = ygam_nodes(hw["ygam"])
    if hw["knee"]:
        P[NK:NK + 8] = knee_values(hw["knee"])
    else:
        P[NK:] = [KNEE_OFF, 1.0] * 4
    return P, tone
