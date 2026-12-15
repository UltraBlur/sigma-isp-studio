"""M3 — the server API and the fp L native controls.

The FastAPI endpoints are exercised with the real engines behind them (fitter,
codec, fp L importer), and the native Contrast/TONE port is checked against the
actual fp L 3.02 MAIN image when one is present. No endpoint is allowed to
*fake* a validation: ``/api/export`` runs ``fplsup/lut/import_jft.py`` for real.
"""

from __future__ import annotations

import base64
import io
import json
import struct
import subprocess
import sys
import zipfile
from pathlib import Path

import numpy as np
import pytest

from core import cube_io, isp_params as K, jft_codec, native_controls as NC, paths
from fitter import benchmarks

fastapi_testclient = pytest.importorskip("fastapi.testclient")
from fastapi.testclient import TestClient  # noqa: E402

from server.app import app  # noqa: E402

client = TestClient(app)


# ------------------------------------------------------------------ helpers
def _png_bytes(rgb: np.ndarray) -> bytes:
    from PIL import Image
    image = Image.fromarray((np.clip(rgb, 0, 1) * 255 + 0.5).astype(np.uint8))
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


def _cube_bytes(name: str) -> bytes:
    cube = benchmarks.make(name)
    lines = [f'TITLE "{name}"', f"LUT_3D_SIZE {cube.size3d}"]
    for b in range(cube.size3d):
        for g in range(cube.size3d):
            for r in range(cube.size3d):
                lines.append(" ".join(f"{v:.6f}" for v in cube.lut3d[b, g, r]))
    return ("\n".join(lines) + "\n").encode()


def _neutral_hw_json() -> dict:
    hw = K.quantise(K.neutral_params(), K.linear_base_tone())
    return dict(shift=int(hw["shift"]), m2=[int(v) for v in hw["m2"]],
                m1=[int(v) for v in hw["m1"]], ycmat=[int(v) for v in hw["ycmat"]],
                ceq=[[int(v) for v in p] for p in hw["ceq"]],
                ygam=[int(v) for v in hw["ygam"]],
                tone=base64.b64encode(np.asarray(hw["tone"], "<u2").tobytes()).decode(),
                knee=None)


# ------------------------------------------------------------------ API
def test_health_reports_engines():
    data = client.get("/api/health").json()
    assert data["ok"] is True
    assert "native_controls" in data


def test_sample_upload_and_float32_roundtrip():
    rgb = np.linspace(0, 1, 12 * 8 * 3).reshape(8, 12, 3)
    res = client.post("/api/sample", files={"file": ("t.png", _png_bytes(rgb), "image/png")})
    assert res.status_code == 200
    info = res.json()
    assert info["width"] == 12 and info["height"] == 8
    raw = client.get(f"/api/sample/{info['token']}/float32?max=64")
    assert raw.status_code == 200
    assert raw.headers["X-Width"] == "12"
    floats = np.frombuffer(raw.content, np.float32).reshape(8, 12, 3)
    # sRGB codes -> linear: monotone and inside [0, 1]
    assert floats.min() >= 0.0 and floats.max() <= 1.0001
    assert np.all(np.diff(floats[:, :, 0], axis=1) >= -1e-6)


def test_sample_rejects_garbage():
    res = client.post("/api/sample", files={"file": ("bad.png", b"not an image", "image/png")})
    assert res.status_code == 400


def _display_p3_icc_bytes() -> bytes:
    """Load macOS Display P3 ICC if present, else build a minimal valid ICC v2 Display P3 profile."""
    from pathlib import Path
    sys_p3 = Path("/System/Library/ColorSync/Profiles/Display P3.icc")
    if sys_p3.is_file():
        return sys_p3.read_bytes()

    # Minimal ICC v2.1 RGB matrix/TRC profile with D65 Display P3 XYZ primaries
    # (adapted to D50 PCS per ICC spec, matching ImageCms).
    def _s15f16(v: float) -> bytes:
        return struct.pack(">i", round(v * 65536))

    def _xyz_tag(x: float, y: float, z: float) -> bytes:
        return b"XYZ \x00\x00\x00\x00" + _s15f16(x) + _s15f16(y) + _s15f16(z)

    def _curv_gamma(gamma: float) -> bytes:
        u8f8 = round(gamma * 256)
        return b"curv\x00\x00\x00\x00\x00\x00\x00\x01" + struct.pack(">H", u8f8) + b"\x00\x00"

    def _desc_tag(text: str) -> bytes:
        raw = text.encode("ascii") + b"\x00"
        return b"desc\x00\x00\x00\x00" + struct.pack(">I", len(raw)) + raw + b"\x00" * 12

    # Bradford D65 -> D50 adapted Display P3 primaries
    tags = [
        (b"desc", _desc_tag("Display P3")),
        (b"wtpt", _xyz_tag(0.9642, 1.0, 0.8249)),
        (b"rXYZ", _xyz_tag(0.5151, 0.2412, -0.0011)),
        (b"gXYZ", _xyz_tag(0.2920, 0.6922, 0.0419)),
        (b"bXYZ", _xyz_tag(0.1571, 0.0666, 0.7841)),
        (b"rTRC", _curv_gamma(2.2)),
        (b"gTRC", _curv_gamma(2.2)),
        (b"bTRC", _curv_gamma(2.2)),
    ]
    data_offset = 128 + 4 + len(tags) * 12
    table = bytearray(struct.pack(">I", len(tags)))
    body = bytearray()
    for sig, payload in tags:
        padded = payload + b"\x00" * ((4 - len(payload) % 4) % 4)
        table += struct.pack(">4sII", sig, data_offset + len(body), len(payload))
        body += padded
    total_size = data_offset + len(body)
    header = bytearray(128)
    struct.pack_into(">I", header, 0, total_size)
    header[4:8] = b"lcms"
    struct.pack_into(">I", header, 8, 0x02100000)
    header[12:16] = b"mntr"
    header[16:20] = b"RGB "
    header[20:24] = b"XYZ "
    header[36:40] = b"acsp"
    header[40:44] = b"APPL"
    struct.pack_into(">3i", header, 68, round(0.9642 * 65536), 65536, round(0.8249 * 65536))
    return bytes(header + table + body)


def test_decode_raster_converts_embedded_display_p3_icc():
    from PIL import Image
    from core import colorspace
    from server import decode as server_decode

    p3_icc = _display_p3_icc_bytes()
    px = np.array([[[200, 100, 80], [80, 200, 80]]], dtype=np.uint8)
    buf = io.BytesIO()
    Image.fromarray(px, mode="RGB").save(buf, format="PNG", icc_profile=p3_icc)
    png_bytes = buf.getvalue()

    # Upload through /api/sample and decode directly
    sample = server_decode.decode(png_bytes, "p3_patch.png")
    assert sample.kind == "srgb8" and sample.bit_depth == 8
    assert "embedded ICC" in sample.note and "Display P3" in sample.note

    # Analytical Display P3 -> sRGB -> linear reference
    M_p3_to_709 = colorspace.from_xyz_matrix("709") @ colorspace.to_xyz_matrix("p3d65")
    c = px.astype(np.float64) / 255.0
    lin_p3 = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    lin_709 = np.clip(lin_p3 @ M_p3_to_709.T, 0.0, 1.0)
    assert np.allclose(sample.rgb, lin_709, atol=0.015)

    # Also verify without ICC gives the naive sRGB-interpreted values (distinct on saturated P3 green)
    buf_no_icc = io.BytesIO()
    Image.fromarray(px, mode="RGB").save(buf_no_icc, format="PNG")
    sample_no_icc = server_decode.decode(buf_no_icc.getvalue(), "plain.png")
    assert "embedded ICC" not in sample_no_icc.note
    assert abs(float(sample.rgb[0, 1, 0]) - float(sample_no_icc.rgb[0, 1, 0])) > 0.05

    # Corrupted ICC bytes must fall back safely without failing the upload
    buf_bad_icc = io.BytesIO()
    Image.fromarray(px, mode="RGB").save(buf_bad_icc, format="PNG", icc_profile=b"NOT_A_VALID_ICC_PROFILE")
    res = client.post("/api/sample", files={"file": ("corrupt_icc.png", buf_bad_icc.getvalue(), "image/png")})
    assert res.status_code == 200
    assert "fallback" in res.json()["note"]


def test_decode_raw_normalizes_by_65535_and_honors_options(monkeypatch):
    """rawpy postprocess(output_bps=16) already stretches to 0..65535; never divide by white_level."""
    import types
    from server import decode as server_decode

    calls = []

    class FakeHighlightMode:
        Clip = 0
        Blend = 2
        ReconstructDefault = 5

    class FakeColorSpace:
        raw = 0

    class FakeRaw:
        white_level = 16383  # 14-bit sensor ceiling; dividing by this would 4x overexpose!

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def postprocess(self, **kwargs):
            calls.append(kwargs)
            # Half-scale 16-bit stretched value (~0.5 linear)
            return np.full((4, 6, 3), 32768, dtype=np.uint16)

    fake_rawpy = types.SimpleNamespace(
        HighlightMode=FakeHighlightMode,
        ColorSpace=FakeColorSpace,
        imread=lambda _bio: FakeRaw(),
    )
    monkeypatch.setitem(sys.modules, "rawpy", fake_rawpy)

    sample = server_decode.decode(b"FAKE_DNG", "shot.dng")
    assert sample.kind == "dng" and sample.bit_depth == 16
    # Must be ~0.5 (32768 / 65535), NOT ~2.0 (32768 / 16383)!
    assert np.allclose(sample.rgb, 32768.0 / 65535.0, atol=1e-5)
    assert calls[-1]["output_bps"] == 16
    assert calls[-1]["use_camera_wb"] is True
    assert calls[-1]["highlight_mode"] == FakeHighlightMode.Clip

    sample_auto = server_decode.decode(b"FAKE_DNG", "shot.DNG", wb_mode="auto", highlight_mode="blend")
    assert calls[-1]["use_auto_wb"] is True
    assert calls[-1]["highlight_mode"] == FakeHighlightMode.Blend
    assert sample_auto.wb_mode == "auto" and sample_auto.highlight_mode == "blend"

    server_decode.decode(b"FAKE_DNG", "shot.dng", wb_mode="none", highlight_mode="rebuild")
    assert list(calls[-1]["user_wb"]) == [1.0, 1.0, 1.0, 1.0]
    assert calls[-1]["highlight_mode"] == FakeHighlightMode.ReconstructDefault

    with pytest.raises(ValueError):
        server_decode.decode(b"FAKE_DNG", "shot.dng", wb_mode="bad")
    with pytest.raises(ValueError):
        server_decode.decode(b"FAKE_DNG", "shot.dng", highlight_mode="bad")


def test_sample_redecode_and_validation(monkeypatch):
    import types
    from server import decode as server_decode

    class FakeHighlightMode:
        Clip = 0
        Blend = 2
        ReconstructDefault = 5

    class FakeColorSpace:
        raw = 0

    class FakeRaw:
        white_level = 16383

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def postprocess(self, **kwargs):
            # Return distinct levels per wb_mode so we observe the texture refresh
            val = 16384 if kwargs.get("use_camera_wb") else 49152
            return np.full((4, 4, 3), val, dtype=np.uint16)

    monkeypatch.setitem(
        sys.modules,
        "rawpy",
        types.SimpleNamespace(
            HighlightMode=FakeHighlightMode,
            ColorSpace=FakeColorSpace,
            imread=lambda _bio: FakeRaw(),
        ),
    )

    bad_upload = client.post(
        "/api/sample",
        files={"file": ("raw.dng", b"FAKE", "application/octet-stream")},
        data={"wb_mode": "invalid"},
    )
    assert bad_upload.status_code == 422

    up = client.post(
        "/api/sample",
        files={"file": ("raw.dng", b"FAKE", "application/octet-stream")},
        data={"wb_mode": "camera", "highlight_mode": "clip"},
    )
    assert up.status_code == 200
    token = up.json()["token"]
    assert up.json()["wb_mode"] == "camera"
    arr1 = np.frombuffer(client.get(f"/api/sample/{token}/float32").content, np.float32)
    assert np.allclose(arr1, 16384.0 / 65535.0, atol=1e-5)

    # Parameter validation on redecode
    assert client.post(f"/api/sample/{token}/redecode", json={"wb_mode": "bogus"}).status_code == 422
    assert client.post(f"/api/sample/{token}/redecode", json={"highlight_mode": "bogus"}).status_code == 422
    gone = client.post("/api/sample/nonexistent/redecode", json={"wb_mode": "auto"})
    assert gone.status_code == 410
    assert gone.json()["detail"]["kind"] == "sample source"

    re = client.post(
        f"/api/sample/{token}/redecode",
        json={"wb_mode": "auto", "highlight_mode": "rebuild"},
    )
    assert re.status_code == 200
    assert re.json()["wb_mode"] == "auto" and re.json()["highlight_mode"] == "rebuild"
    arr2 = np.frombuffer(client.get(f"/api/sample/{token}/float32").content, np.float32)
    assert np.allclose(arr2, 49152.0 / 65535.0, atol=1e-5)


def test_cube_upload_diagnostics_and_error_state():
    ok = client.post("/api/cube", files={"file": ("film.cube", _cube_bytes("film"), "text/plain")})
    assert ok.status_code == 200
    info = ok.json()
    assert info["summary"]["size3d"] == 17
    assert isinstance(info["diagnostics"], list)

    bad = client.post("/api/cube", files={"file": ("legal.cube", _cube_bytes("legal-range"), "text/plain")})
    assert bad.status_code == 200                     # warnings only
    codes = {d["code"] for d in bad.json()["diagnostics"]}
    assert {"LEGAL_RANGE_BLACK", "LEGAL_RANGE_WHITE"} <= codes

    # Studio-declared 2.2 output is readable now (R1); unknown is still rejected
    text = '# FPSUP_OUTPUT_COLOR_SPACE srgb\n# FPSUP_OUTPUT_GAMMA gamma22\n' + \
        _cube_bytes("identity").decode()
    own = client.post("/api/cube", files={"file": ("own.cube", text.encode(), "text/plain")})
    assert own.status_code == 200
    text_bad = '# FPSUP_OUTPUT_GAMMA "gamma99"\n' + _cube_bytes("identity").decode()
    err = client.post("/api/cube", files={"file": ("x.cube", text_bad.encode(), "text/plain")})
    assert err.status_code == 422


def test_fit_returns_tables_the_importer_accepts():
    token = client.post("/api/cube",
                        files={"file": ("film.cube", _cube_bytes("film"), "text/plain")}).json()["token"]
    res = client.post("/api/fit", json={"cube_token": token, "adam": 40, "lbfgs": 10})
    assert res.status_code == 200
    info = res.json()
    assert info["stats"]["de00_mean"] < 5.0
    hw = info["hw"]
    tone = np.frombuffer(base64.b64decode(hw["tone"]), "<u2").reshape(3, K.NTONE)
    parsed = K.hw_from_payload(K.payload(dict(
        shift=hw["shift"], m2=hw["m2"], m1=hw["m1"], ycmat=hw["ycmat"],
        ceq=hw["ceq"], ygam=hw["ygam"], tone=tone.astype(np.int64), knee=hw["knee"])))
    assert parsed["shift"] == 0
    assert sum(int(v) for v in hw["ycmat"][:3]) == 4096

    export = client.post("/api/export", json={"hw": hw, "chart": True,
                                              "cube_token": token,
                                              "cube_sha16": "0123456789abcdef"})
    assert export.status_code == 200
    out = export.json()
    assert out["bytes"] == 12856
    assert out["import_receipt"]["accepted"] is True
    data = base64.b64decode(out["jft"])
    decoded = jft_codec.decode(data)
    assert decoded["chart"] is not None and jft_codec.fp_l_issues(decoded["hw"]) == []


def test_fit_and_export_sd_respect_color_matrix_standard_vs_off(tmp_path):
    upload = client.post("/api/cube", files={"file": ("identity.cube", _cube_bytes("identity"), "text/plain")})
    assert upload.status_code == 200
    assert upload.json()["color_matrix"] == "standard"
    token = upload.json()["token"]

    fit_std = client.post("/api/fit", json={"cube_token": token, "color_matrix": "standard", "isp_output": "rec709-gamma24", "adam": 40, "lbfgs": 15})
    fit_off = client.post("/api/fit", json={"cube_token": token, "color_matrix": "off", "isp_output": "rec709-gamma24", "adam": 40, "lbfgs": 15})
    assert fit_std.status_code == 200 and fit_off.status_code == 200
    std_json = fit_std.json()
    off_json = fit_off.json()
    assert std_json["color_matrix"] == "standard"
    assert off_json["color_matrix"] == "off"
    assert std_json["hw"]["m2"] != off_json["hw"]["m2"]
    m2_std = np.array(K.from_table_order(std_json["hw"]["m2"]), np.float64).reshape(3, 3) / 512.0
    m2_std_norm = m2_std / m2_std.sum(axis=1, keepdims=True)
    assert np.all(np.diag(m2_std_norm) > 1.2)

    for cm, fit_json, expected_matrix_idx in (("standard", std_json, 0), ("off", off_json, 1)):
        sd = client.post(
            "/api/export-sd",
            json={
                "hw": fit_json["hw"],
                "chart": True,
                "cube_token": token,
                "cube_name": "identity.cube",
                "input_space": "rec709",
                "input_gamma": "linear",
                "color_matrix": fit_json["color_matrix"],
                "source_input_space": "camera-linear",
                "source_color_matrix": fit_json["color_matrix"],
                "source_output": "srgb-g22",
                "isp_output": "rec709-gamma24",
                "override_metadata": True,
            },
        )
        assert sd.status_code == 200
        with zipfile.ZipFile(io.BytesIO(sd.content)) as zf:
            names = zf.namelist()
            cube_name = next(n for n in names if n.endswith("identity.cube"))
            jft_name = next(n for n in names if n.endswith(".JFT"))
            cube_bytes = zf.read(cube_name)
            assert cube_io.Cube.parse(cube_bytes).metadata["color_matrix"] == cm
            cam_sha = jft_codec.camera_identity("identity.cube", len(cube_bytes))
            jft_bytes = zf.read(jft_name)
            decoded = jft_codec.decode(jft_bytes)
            assert decoded["key"][4] == expected_matrix_idx
            _assert_import_jft_accepts(tmp_path, jft_bytes, f"fit_cm_{cm}")


def test_export_rejects_illegal_tables():
    hw = _neutral_hw_json()
    hw["m2"] = list(hw["m2"])
    hw["m2"][0] = 4000                                # outside signed 11-bit
    res = client.post("/api/export", json={"hw": hw, "chart": False})
    assert res.status_code == 422
    assert "issues" in res.json()["detail"]


def _assert_import_jft_accepts(tmp_path, jft_bytes: bytes, tag: str) -> None:
    jft_path = tmp_path / f"{tag}.JFT"
    jft_path.write_bytes(jft_bytes)
    out = tmp_path / f"{tag}-tables"
    res = subprocess.run([sys.executable, str(paths.IMPORT_JFT_PY), str(jft_path), str(out)],
                         capture_output=True, text=True)
    assert res.returncode == 0, res.stderr


def test_export_sd_zip_layout(tmp_path):
    """No cube_token: only the explicitly requested *unscored* preset is exported.

    The file header has no "unscored" flag and the camera derives its match from
    stats[0], so zeros would display as 100 %.  The endpoint therefore refuses a
    scored export without a target and this test asks for the labelled unscored
    preset path instead.
    """
    hw = _neutral_hw_json()
    refused = client.post("/api/export-sd", json={"hw": hw, "chart": True,
                                                  "cube_sha16": "0123456789abcdef"})
    assert refused.status_code == 409
    assert refused.json()["detail"]["target_status"] == "no_reference_lut"
    res = client.post("/api/export-sd", json={"hw": hw, "chart": True,
                                              "require_score": False,
                                              "cube_sha16": "0123456789abcdef"})
    assert res.status_code == 200
    assert res.headers["X-Scoring"] == "unscored"
    with zipfile.ZipFile(io.BytesIO(res.content)) as zf:
        names = zf.namelist()
        # no JFT and no cube at all: the explicit unscored path writes only the
        # hardware-parameter preset (a zero header would display as 100 %)
        assert not any(n.endswith(".JFT") for n in names)
        assert not any(n.endswith(".cube") for n in names)
        presets = [n for n in names if n.endswith(".hw.json")]
        assert len(presets) == 1
        preset = json.loads(zf.read(presets[0]))
        assert preset["scoring"] == "unscored" and preset["warning"]
        assert preset["shift"] == 0 and len(preset["m2"]) == 9


def test_export_sd_blocks_arbitrary_file_read_and_sanitizes_name(tmp_path):
    hw = _neutral_hw_json()
    secret = tmp_path / "secret.cube"
    secret.write_bytes(b"SECRET_HOST_CONTENT_DO_NOT_LEAK")
    token = client.post("/api/cube", files={
        "file": ("film.cube", _cube_bytes("film"), "text/plain")}).json()["token"]

    for idx, (bad_name, expected_entry) in enumerate([
        ("/etc/passwd", "fpSup/LUT/passwd.cube"),
        ("../evil.cube", "fpSup/LUT/evil.cube"),
        ("../../nested/evil.cube.cube", "fpSup/LUT/evil.cube"),
        (str(secret), "fpSup/LUT/secret.cube"),
    ]):
        res = client.post("/api/export-sd", json={"hw": hw, "chart": True,
                                                  "cube_token": token,
                                                  "cube_sha16": "0123456789abcdef",
                                                  "cube_name": bad_name,
                                                  "input_space": "rec709",
                                                  "input_gamma": "linear",
                                                  "color_matrix": "standard",
                                                  "source_input_space": "camera-linear",
                                                  "source_color_matrix": "standard",
                                                  "source_output": "srgb-g22",
                                                  "isp_output": "rec709-gamma24"})
        assert res.status_code == 200
        with zipfile.ZipFile(io.BytesIO(res.content)) as zf:
            names = zf.namelist()
            assert expected_entry in names
            assert not any(".." in n or n.endswith(".cube.cube") for n in names)
            lut_bytes = zf.read(expected_entry)
            assert b"SECRET_HOST_CONTENT_DO_NOT_LEAK" not in lut_bytes
            assert b"root:" not in lut_bytes
            parsed_cube = cube_io.Cube.parse(lut_bytes)
            assert parsed_cube.size3d in (17, 33)    # the retained source, not a placeholder
            pure_name = expected_entry.rsplit("/", 1)[-1]
            cam_sha = jft_codec.camera_identity(pure_name, len(lut_bytes))
            expected_jft = jft_codec.sd_path(cam_sha.hex(), fp=False)
            assert expected_jft in names
            decoded = jft_codec.decode(zf.read(expected_jft))
            assert decoded["key"] == (cam_sha[:8], 6, 3, 100, 0)


def test_export_sd_uses_uploaded_cube_bytes_via_token(tmp_path):
    # Case 1: uploaded .cube without FPSUP_* comments -> prepends defaults and aligns CAM1 key
    raw_cube = _cube_bytes("film")
    upload = client.post("/api/cube", files={"file": ("film.cube", raw_cube, "text/plain")})
    assert upload.status_code == 200
    token = upload.json()["token"]

    hw = _neutral_hw_json()
    res = client.post("/api/export-sd", json={"hw": hw, "chart": True,
                                              "cube_sha16": "0123456789abcdef",
                                              "cube_token": token,
                                              "cube_name": "film.cube",
                                              "source_input_space": "rec709-gamma24",
                                              "source_color_matrix": "off",
                                              "source_output": "rec709-gamma24",
                                              "isp_output": "rec709-gamma24"})
    assert res.status_code == 200
    with zipfile.ZipFile(io.BytesIO(res.content)) as zf:
        names = zf.namelist()
        assert "fpSup/LUT/film.cube" in names
        assert not any(n.endswith(".cube.cube") for n in names)
        zip_cube = zf.read("fpSup/LUT/film.cube")
        parsed_cube = cube_io.Cube.parse(zip_cube)
        assert parsed_cube.metadata["input_space"] == "rec709"
        assert parsed_cube.metadata["input_gamma"] == "gamma24"
        assert parsed_cube.metadata["color_matrix"] == "off"
        assert parsed_cube.metadata["input_range"] == "unit"
        assert np.allclose(parsed_cube.lut3d, cube_io.Cube.parse(raw_cube).lut3d)

        cam_sha = jft_codec.camera_identity("film.cube", len(zip_cube))
        expected_jft = jft_codec.sd_path(cam_sha.hex(), fp=False)
        assert expected_jft in names
        jft_bytes = zf.read(expected_jft)
        decoded = jft_codec.decode(jft_bytes)
        assert decoded["key"] == (cam_sha[:8], 6, 1, 100, 1)
        _assert_import_jft_accepts(tmp_path, jft_bytes, "with_token_plain")

    # Case 2: uploaded .cube already carrying FPSUP_* comments -> kept byte-for-byte, _fp.JFT matched
    tagged_cube = (
        b"# FPSUP_INPUT_COLOR_SPACE p3-d65\n"
        b"# FPSUP_INPUT_GAMMA gamma24\n"
        b"# FPSUP_COLOR_MATRIX standard\n"
        b"# FPSUP_INPUT_RANGE fp\n"
        + raw_cube
    )
    upload2 = client.post("/api/cube", files={"file": ("p3_look.cube", tagged_cube, "text/plain")})
    assert upload2.status_code == 200
    res2 = client.post("/api/export-sd", json={"hw": hw, "chart": True,
                                               "cube_token": upload2.json()["token"],
                                               "cube_name": "p3_look.cube",
                                               "source_color_matrix": "standard",
                                               "source_output": "rec709-gamma24",
                                               "isp_output": "rec709-gamma24",
                                               "fit_input_range": "fp"})
    assert res2.status_code == 200
    with zipfile.ZipFile(io.BytesIO(res2.content)) as zf2:
        names2 = zf2.namelist()
        assert zf2.read("fpSup/LUT/p3_look.cube") == tagged_cube
        cam_sha2 = jft_codec.camera_identity("p3_look.cube", len(tagged_cube))
        expected_jft2 = jft_codec.sd_path(cam_sha2.hex(), fp=True)
        assert expected_jft2 in names2
        jft_bytes2 = zf2.read(expected_jft2)
        decoded2 = jft_codec.decode(jft_bytes2)
        assert decoded2["key"] == (cam_sha2[:8], 4, 1, 100, 0)
        _assert_import_jft_accepts(tmp_path, jft_bytes2, "with_token_tagged_fp")


@pytest.mark.parametrize(
    "space,gamma,matrix,rng,with_cube",
    [
        ("p3-d65", "srgb", "standard", "fp", True),
        ("blackmagic-design", "blackmagic-film", "standard", "unit", True),
        ("rec2020", "linear", "off", "fp", False),
        ("adobe-rgb", "adobe-rgb", "standard", "unit", False),
    ],
)
def test_export_sd_custom_color_management_matches_cube_and_jft_header(tmp_path, space, gamma, matrix, rng, with_cube):
    hw = _neutral_hw_json()
    cube_token = None
    if with_cube:
        raw_cube = _cube_bytes("film")
        up = client.post("/api/cube", files={"file": ("custom.cube", raw_cube, "text/plain")})
        assert up.status_code == 200
        cube_token = up.json()["token"]

    res = client.post(
        "/api/export-sd",
        json={
            "hw": hw,
            "chart": True,
            "cube_token": cube_token,
            "cube_name": "custom_look.cube",
            "input_space": space,
            "input_gamma": gamma,
            "color_matrix": matrix,
            "input_range": rng,
            "source_input_space": f"{space}/{gamma}",
            "source_color_matrix": matrix,
            "source_output": "rec709-gamma24",
            "isp_output": "rec709-gamma24",
            "fit_input_range": rng,
            "override_metadata": True,
            # half the parametrisations have no uploaded source LUT
            "require_score": with_cube,
        },
    )
    assert res.status_code == 200
    exp_color, exp_gamma, exp_matrix, exp_fp = jft_codec.map_camera_enums(space, gamma, matrix, rng)
    with zipfile.ZipFile(io.BytesIO(res.content)) as zf:
        if not with_cube:
            names = zf.namelist()
            assert not any(n.endswith(".JFT") for n in names)
            preset = json.loads(zf.read([n for n in names if n.endswith(".hw.json")][0]))
            assert preset["scoring"] == "unscored"
            assert preset["config"]["input_space"] == space
            assert preset["config"]["input_gamma"] == gamma
            return
        cube_bytes = zf.read("fpSup/LUT/custom_look.cube")
        parsed_cube = cube_io.Cube.parse(cube_bytes)
        assert parsed_cube.metadata["input_space"] == space
        assert parsed_cube.metadata["input_gamma"] == gamma
        assert parsed_cube.metadata["color_matrix"] == matrix
        assert parsed_cube.metadata["input_range"] == rng

        cam_sha = jft_codec.camera_identity("custom_look.cube", len(cube_bytes))
        expected_jft = jft_codec.sd_path(cam_sha.hex(), fp=exp_fp)
        assert expected_jft in zf.namelist()
        jft_bytes = zf.read(expected_jft)
        decoded = jft_codec.decode(jft_bytes)
        assert decoded["key"] == (cam_sha[:8], exp_color, exp_gamma, 100, exp_matrix)
        _assert_import_jft_accepts(tmp_path, jft_bytes, f"cm_{space}_{gamma}_{rng}")


def test_jft_upload_roundtrip():
    hw = _neutral_hw_json()
    token = client.post("/api/cube", files={
        "file": ("film.cube", _cube_bytes("film"), "text/plain")}).json()["token"]
    exported = client.post("/api/export", json={"hw": hw, "chart": True,
                                                "cube_token": token}).json()
    assert exported["scoring"] == "scored"
    res = client.post("/api/jft", files={"file": ("x.JFT", base64.b64decode(exported["jft"]),
                                                  "application/octet-stream")})
    assert res.status_code == 200
    info = res.json()
    assert info["jfit_version"] == 8 and info["issues"] == []
    again = client.post("/api/export", json={"hw": info["hw"], "chart": True,
                                             "cube_token": token}).json()
    assert base64.b64decode(again["jft"])[:64] == base64.b64decode(exported["jft"])[:64]


def test_native_contrast_endpoint(monkeypatch):
    firmware = NC.find_main_image()
    hw = _neutral_hw_json()
    res = client.post("/api/native/contrast", json={"tone": hw["tone"], "level": 8})
    if firmware is None:
        assert res.status_code == 409          # no silent fallback without the image
        return
    assert res.status_code == 200
    tone = np.frombuffer(base64.b64decode(res.json()["tone"]), "<u2").reshape(3, 2048)
    assert np.all(np.diff(tone[0].astype(int)) >= 0)
    assert tone.max() <= 8190


def test_native_tone_endpoint_is_identity_for_the_neutral_stock():
    ygam = [int(v) for v in K.ygam_words([int(round(4095 * i / 16)) for i in range(17)])]
    res = client.post("/api/native/tone", json={"ygam": ygam})
    assert res.status_code == 200
    assert [int(v) for v in res.json()["ygam"]] == ygam


# ------------------------------------------------------------------ native controls
def _synthetic_main() -> bytes:
    """A fake MAIN image with the 11-entry contrast directory the profile verifies."""
    size = 0xB00000                                 # the directory sits at 0x9A6D44
    image = bytearray(size)
    curves = []
    for level in range(11):
        base = np.round(np.linspace(0, 8190, 2048) ** (0.75 + 0.05 * level) * 8190
                        / (8190 ** (0.75 + 0.05 * level))).astype(np.uint16)
        base = np.maximum.accumulate(base)
        base[0] = 0 if level == 5 else base[0]
        base[-1] = 8190
        curves.append(base)
    offset = 0x1000
    for i, level in enumerate(range(16 - 5, 16 + 6)):
        at = NC.LVB_CURVES + level * 8
        pointer = NC.MAIN_BASE + offset + i * 0x1000
        struct.pack_into("<II", image, at - NC.MAIN_BASE, level, pointer)
        struct.pack_into("<2048H", image, offset + i * 0x1000, *curves[i].tolist())
    return bytes(image)


def test_contrast_curves_parse_and_verify():
    image = _synthetic_main()
    curves = NC.contrast_curves(image)
    assert curves.shape == (11, 2048)
    assert curves[NC.NEUTRAL_LEVEL][0] == 0
    assert all(curve[-1] == NC.TONE_MAX for curve in curves)
    with pytest.raises(NC.NativeLimitsError):
        NC.contrast_curves(image[:0x100])
    broken = bytearray(image)
    struct.pack_into("<H", broken, 0x1000, 9000)       # non-monotone start
    with pytest.raises(NC.NativeLimitsError):
        NC.contrast_curves(bytes(broken))


def test_contrast_map_is_the_integer_walk():
    base = np.round(np.linspace(0, 8190, 2048)).astype(np.int32)
    curve = np.round(np.linspace(0, 8190, 2048) ** 1.2 * 8190 / (8190 ** 1.2)).astype(np.int32)
    curve[-1] = 8190
    mapping = NC.contrast_map(base, curve)
    assert mapping.shape == (NC.TONE_MAX + 1,)
    assert np.all(np.diff(mapping.astype(int)) >= 0)
    assert mapping[-1] == 8190
    tone = np.tile(np.arange(2048, dtype=np.int64), (3, 1))
    out = NC.apply_contrast(tone, 7, np.stack([base] * 11).astype(np.uint16))
    assert out.shape == (3, 2048)
    assert out.dtype == np.uint16                   # the camera's tables are u16
    assert np.all(np.diff(out[0].astype(int)) >= 0)


def test_tone_decode_eval_and_compose():
    points = [0, 256, 512, 900, 1200, 1500, 1800, 2100, 2400, 2700, 3000, 3300,
              3600, 3800, 3950, 4050, 4095]
    words = K.ygam_words(points)
    knots, slopes = NC.tone_decode(words)
    assert knots[0] == points[0] and knots[-1] == 4096
    assert np.all(np.diff(knots) >= 0)
    assert NC.tone_eval(knots, slopes, 0) == 0
    assert NC.tone_eval(knots, slopes, 5000) == knots[16]

    stock = NC.stock_tone_words()
    composed = NC.tone_compose(stock, words)
    assert len(composed) == 18 and composed[0] & 1
    # Composing with the neutral stock tone must reproduce the fitted curve's own
    # 17 sample values.  Both sides are read back through the same 18-word
    # encoding, so the comparison is on the *nodes*, not on knot positions (the
    # words mean "samples at x = 0, 256 .. 4096", while native_tone_decode reads
    # them as a knot/slope Hermite curve -- different meanings, same words).
    fitted_nodes = np.array(K.ygam_nodes(words))
    composed_nodes = np.array(K.ygam_nodes(composed))
    assert np.all(np.abs(fitted_nodes - composed_nodes) <= 16 / 4095)


def test_tone_decode_rejects_bad_words():
    with pytest.raises(ValueError):
        NC.tone_decode([0] * 18)                       # magic word must be 1
    with pytest.raises(ValueError):
        NC.tone_decode([1] + [0xFFFFFFFF] * 17)        # non-monotone knots


def test_blend_semantics():
    a = np.array([0.0, 1.0])
    b = np.array([1.0, 0.0])
    assert np.allclose(NC.blend(a, b, 0.0), a)
    assert np.allclose(NC.blend(a, b, 1.0), b)
    assert np.allclose(NC.blend(a, b, 0.5), [0.5, 0.5])
    with pytest.raises(ValueError):
        NC.blend(a, b, 1.5)


def test_real_firmware_curves_if_present():
    """When the local fp L MAIN image exists, its curves must pass the same checks."""
    firmware = NC.find_main_image()
    if firmware is None:
        # no image: the documented failure must be an explicit error, never a fake pass
        with pytest.raises(FileNotFoundError):
            NC.contrast_curves(open("/nonexistent/image", "rb").read())
        return
    curves = NC.contrast_curves(firmware.read_bytes())
    assert curves.shape == (11, 2048)
    assert curves[NC.NEUTRAL_LEVEL][0] == 0
    assert curves[NC.NEUTRAL_LEVEL][-1] == 8190
