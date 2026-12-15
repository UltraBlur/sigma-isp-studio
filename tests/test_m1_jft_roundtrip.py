"""M1 — JFT1/JFC1 codec, byte-for-byte, plus the external fp L acceptance test.

Definition of Done (HANDOFF §4, M1):
  * ``encode(decode(jft_bytes)) == jft_bytes`` (identical SHA-256);
  * ``python3 fplsup/lut/import_jft.py <our.jft> <tmp_dir>`` returns 0 and
    writes all six fp L 3.02 hardware tables.
"""

import hashlib
import json
import struct
import subprocess
import sys

import numpy as np
import pytest

from core import cube_io, isp_params as K, jft_codec as C, paths, synth

KEY = (bytes.fromhex("0011223344556677"), 3, 2, 100, 0)
TABLE_SIZES = (88, 12288, 1348, 96, 72, 16)


def cases():
    rng = np.random.default_rng(909)
    tied = synth.random_legal_params(rng)
    tied[9:18] = tied[0:9]
    untied = synth.random_legal_params(rng)
    out = {"neutral": synth.identity_hardware(),
           "tied": K.quantise(tied, K.linear_base_tone()),
           "untied": K.quantise(untied, K.linear_base_tone()),
           "cknee": K.quantise(synth.random_legal_params(rng, knee=True), K.linear_base_tone())}
    for hw in out.values():
        hw["shift"] = 0
    return out


CASES = cases()


@pytest.mark.parametrize("name", list(CASES))
def test_roundtrip_is_byte_identical(name):
    pay = K.payload(CASES[name])
    for chart in (None, C.chart_values(np.random.rand(24, 3), np.random.rand(24, 3), 0.42)):
        data = C.encode(pay, KEY, stats=(0.25, 0.5, 1.25), chart=chart)
        parsed = C.decode(data)
        again = C.encode_from_decode(parsed)
        assert hashlib.sha256(again).digest() == hashlib.sha256(data).digest()
        assert len(data) == (K.HEADER + K.PAYLOAD if chart is None
                             else K.HEADER + K.PAYLOAD + K.CHART_BYTES)
        assert parsed["jfit_version"] == K.JFIT_VERSION
        assert parsed["stats"] == (0.25, 0.5, 1.25)
        assert parsed["axis"] == 1 and parsed["version"] == K.VERSION


def test_decode_matches_parameter_unpack():
    pay = K.payload(CASES["untied"])
    data = C.encode(pay, KEY)
    parsed = C.decode(data)
    P, tone = K.params_from_payload(pay)
    assert np.array_equal(np.asarray(parsed["hw"]["tone"]), np.asarray(CASES["untied"]["tone"]))
    assert np.allclose(P, K.params_from_payload(parsed["payload"])[0])


@pytest.mark.parametrize("offset", [0, 8, 12, 56, 60, K.HEADER + 10, K.HEADER + 5000,
                                     K.HEADER + K.PAYLOAD + 20])
def test_decode_rejects_corruption(offset):
    chart = C.chart_values(np.random.rand(24, 3), np.random.rand(24, 3), 0.1)
    data = bytearray(C.encode(K.payload(CASES["neutral"]), KEY, chart=chart))
    data[offset] ^= 0xFF
    with pytest.raises(ValueError):
        C.decode(bytes(data))


def test_truncation_is_rejected():
    data = C.encode(K.payload(CASES["neutral"]), KEY)
    for cut in (10, K.HEADER, K.HEADER + 100, len(data) - 1):
        with pytest.raises(ValueError):
            C.decode(data[:cut])


def test_fp_l_compliance_flags():
    hw = CASES["untied"]
    assert C.fp_l_issues(hw) == []

    shifted = dict(hw, shift=1)
    assert any("shift" in issue for issue in C.fp_l_issues(shifted))

    wide = dict(hw)
    assert any("axis" in issue for issue in C.fp_l_issues(wide, axis=8))

    old = dict(hw)
    assert any("JFIT v" in issue for issue in C.fp_l_issues(old, jfit_version=6))

    # a decreasing destination pair: the ISP takes the long way round (magenta greens)
    hue = list(hw["ceq"][2])
    hue[17], hue[16] = hue[16], hue[17]
    folded = dict(hw, ceq=[list(hw["ceq"][0]), list(hw["ceq"][1]), hue])
    assert C.fp_l_issues(folded)


def test_sd_paths():
    assert C.sd_path("0123456789abcdef") == "fpSup/LUTDATA/0123456789abcdef.JFT"
    assert C.sd_path("0123456789abcdef", fp=True) == "fpSup/LUTDATA/0123456789abcdef_fp.JFT"


def test_camera_identity_and_sd_path_byte_exact():
    """Byte-for-byte match against fpSup native/import.c imp_identity + lvb.c lvb_jpath."""
    filename = "Kodak2383.cube"
    cube_size = 123456
    sha = C.camera_identity(filename, cube_size)
    assert len(sha) == 32
    assert sha[0:4] == b"CAM1"
    assert sha[4:8] == struct.pack("<I", cube_size)
    assert sha[8:20] == bytes(12)
    # independent FNV-1a calculation matching import.c L132
    h = 2166136261
    for b in filename.encode("utf-8"):
        h = ((h ^ b) * 16777619) & 0xFFFFFFFF
    assert sha[20:24] == struct.pack("<I", h)
    assert sha[24:32] == bytes(8)

    # lvb_jpath L891-897: sha[4..7] then sha[20..23] in lowercase hex
    expected_stem = sha[4:8].hex() + sha[20:24].hex()
    assert C.sd_path(sha.hex(), fp=False) == f"fpSup/LUTDATA/{expected_stem}.JFT"
    assert C.sd_path(sha.hex(), fp=True) == f"fpSup/LUTDATA/{expected_stem}_fp.JFT"

    key = C.camera_jft_key(filename, cube_size, color=6, gamma=1, amount=100, matrix=1)
    assert key == (sha[:8], 6, 1, 100, 1)


def test_map_camera_enums_and_ensure_fpsup_comments():
    assert C.map_camera_enums("rec709", "gamma24", "off", "unit") == (6, 1, 1, False)
    assert C.map_camera_enums("p3-d65", "srgb", "standard", "fp") == (4, 5, 0, True)
    assert C.map_camera_enums("blackmagic-design", "blackmagic-film", "custom", "fp") == (2, 0, 2, True)
    assert C.map_camera_enums("blackmagic-design", "blackmagic-extended-video", "off", "unit") == (2, 0, 1, False)
    with pytest.raises(ValueError):
        C.map_camera_enums("rec709", "blackmagic-film", "off", "unit")
    with pytest.raises(ValueError):
        C.map_camera_enums("blackmagic-design", "gamma24", "off", "unit")

    # 1) None -> 2x2x2 identity placeholder with all 4 FPSUP_* lines
    placeholder, meta = cube_io.ensure_fpsup_comments(None, title="hand_tuned")
    assert meta == dict(
        input_space="rec709", input_gamma="gamma24", color_matrix="off", input_range="unit",
        color=6, gamma=1, matrix=1, is_fp_range=False, modified=True,
    )
    parsed = cube_io.Cube.parse(placeholder)
    assert parsed.size3d == 2
    assert parsed.metadata["input_space"] == "rec709"
    assert parsed.metadata["input_gamma"] == "gamma24"
    assert parsed.metadata["color_matrix"] == "off"
    assert parsed.metadata["input_range"] == "unit"

    # 2) Existing cube with FPSUP_INPUT_COLOR_SPACE & FPSUP_INPUT_GAMMA -> preserved untouched
    tagged = (
        b"# FPSUP_INPUT_COLOR_SPACE p3-d65\n"
        b"# FPSUP_INPUT_GAMMA linear\n"
        b"LUT_3D_SIZE 2\n"
        + b"0 0 0\n1 0 0\n0 1 0\n1 1 0\n0 0 1\n1 0 1\n0 1 1\n1 1 1\n"
    )
    # the author declares space+gamma but leaves matrix/range out: the camera
    # would silently assume Off/fp, so the delivery declares what it actually
    # used instead of relying on those defaults
    kept, meta2 = cube_io.ensure_fpsup_comments(tagged, title="ignored")
    assert kept != tagged
    assert b"# FPSUP_COLOR_MATRIX off" in kept
    assert b"# FPSUP_INPUT_RANGE unit" in kept
    assert meta2["modified"] is True
    assert (meta2["color"], meta2["gamma"], meta2["matrix"]) == (4, 3, 1)
    assert meta2["is_fp_range"] is False

    # 3) Existing cube with BOM & missing tags -> inserted after BOM
    bom_cube = (
        b"\xef\xbb\xbfTITLE \"bom\"\nLUT_3D_SIZE 2\n"
        + b"0 0 0\n1 0 0\n0 1 0\n1 1 0\n0 0 1\n1 0 1\n0 1 1\n1 1 1\n"
    )
    patched, meta3 = cube_io.ensure_fpsup_comments(bom_cube, title="bom")
    assert patched.startswith(b"\xef\xbb\xbf# FPSUP_INPUT_COLOR_SPACE rec709\n")
    assert meta3["modified"] is True
    assert meta3["is_fp_range"] is False
    parsed_bom = cube_io.Cube.parse(patched)
    assert parsed_bom.title == "bom" and parsed_bom.size3d == 2


@pytest.mark.parametrize("name", list(CASES))
def test_import_jft_accepts_our_files(tmp_path, name):
    """The real fp L 3.02 gate: run the fplsup importer against our bytes."""
    pay = K.payload(CASES[name])
    data = C.encode(pay, KEY, stats=(0.3, 0.6, 1.1),
                    chart=C.chart_values(np.random.rand(24, 3), np.random.rand(24, 3), 0.3))
    jft = tmp_path / f"{name}.JFT"
    jft.write_bytes(data)
    out = tmp_path / f"{name}-tables"
    res = subprocess.run([sys.executable, str(paths.IMPORT_JFT_PY), str(jft), str(out)],
                         capture_output=True, text=True)
    assert res.returncode == 0, res.stderr

    receipt = json.loads((out / "lut-import.json").read_text())
    assert receipt["format"] == "JFIT v8"
    assert receipt["jft_sha256"] == hashlib.sha256(data).hexdigest()
    sizes = tuple((out / name_).stat().st_size for name_ in
                  ("matrix-descriptor.bin", "rgb-curves.bin", "ceq-descriptor.bin",
                   "ycmat-descriptor.bin", "ygam-shadow.bin", "cknee-record.bin"))
    assert sizes == TABLE_SIZES
    # the CKNEE table is only populated when the payload carries one
    knee = (out / "cknee-record.bin").read_bytes()
    if name == "cknee":
        assert struct.unpack_from("<I", knee)[0] == 1
    else:
        assert knee == bytes(16)
