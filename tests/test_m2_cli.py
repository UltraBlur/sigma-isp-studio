"""M2 — the CLI end to end: inspect → fit → verify → export-sd."""

import json
import subprocess
import sys

import pytest

from core import cube_io, jft_codec, paths
from fitter import benchmarks, cli


def _write_cube(path, name):
    cube = benchmarks.make(name)
    lines = [f'TITLE "{name}"', f"LUT_3D_SIZE {cube.size3d}"]
    for b in range(cube.size3d):
        for g in range(cube.size3d):
            for r in range(cube.size3d):
                lines.append(" ".join(f"{v:.6f}" for v in cube.lut3d[b, g, r]))
    path.write_text("\n".join(lines) + "\n")
    return cube


def test_inspect_json(tmp_path, capsys):
    cube = _write_cube(tmp_path / "legal.cube", "legal-range")
    assert cli.main(["inspect", str(tmp_path / "legal.cube"), "--json"]) == 0
    info = json.loads(capsys.readouterr().out)
    assert info["sha256"] == cube.source_sha256
    assert {d["code"] for d in info["diagnostics"]} >= {"LEGAL_RANGE_BLACK"}


def test_fit_verify_export(tmp_path, capsys):
    cube = _write_cube(tmp_path / "film.cube", "film")
    out = tmp_path / "out"
    assert cli.main(["fit", str(tmp_path / "film.cube"), "-o", str(out), "--report",
                     "--adam", "60", "--lbfgs", "20", "--export-sd", str(tmp_path / "SD")]) == 0
    capsys.readouterr()

    jft = out / "film.JFT"
    # header 64 + payload 12580 + the JFC1 preview block 212
    assert jft.stat().st_size == 12856
    assert (out / "report.html").is_file()
    receipt = json.loads((out / "fit.json").read_text())
    assert receipt["fp_l_issues"] == []
    assert receipt["stats"]["de00_mean"] > 0
    assert receipt["color_matrix"] == "standard"

    parsed = jft_codec.decode(jft.read_bytes())
    assert parsed["jfit_version"] == 8 and parsed["axis"] == 1
    assert parsed["key"][0] == bytes.fromhex(cube.source_sha256[:16])
    assert parsed["key"][4] == 0
    # the JFC1 block: 48 patch halves and a match percentage the camera can show
    chart = parsed["chart"]
    assert chart is not None and len(chart["patches"]) == 48
    assert 0 <= chart["match"] <= 100
    assert chart["patches"][0] & 0xFF == 0xFF        # alpha FF on the first target

    assert cli.main(["verify", str(jft), "--against", str(tmp_path / "film.cube")]) == 0
    text = capsys.readouterr().out
    assert "fp L 3.02 acceptance: pass" in text and "ΔE00 mean" in text

    # the camera's own importer must accept the file as well
    res = subprocess.run([sys.executable, str(paths.IMPORT_JFT_PY), str(jft), str(tmp_path / "tables")],
                         capture_output=True, text=True)
    assert res.returncode == 0, res.stderr

    sd = tmp_path / "SD"
    assert not (sd / "studio").exists()
    sd_cube = sd / "fpSup" / "LUT" / "film.cube"
    assert sd_cube.is_file()
    sd_cube_bytes = sd_cube.read_bytes()
    parsed_sd_cube = cube_io.Cube.parse(sd_cube_bytes)
    assert parsed_sd_cube.metadata["input_space"] == "rec709"
    # a camera-linear fit is labelled Rec.709 + Linear (the camera menu's pair)
    assert parsed_sd_cube.metadata["input_gamma"] == "linear"
    assert parsed_sd_cube.metadata["color_matrix"] == "standard"
    assert parsed_sd_cube.metadata["input_range"] == "unit"
    cam_sha = jft_codec.camera_identity("film.cube", len(sd_cube_bytes))
    cache = list((sd / "fpSup" / "LUTDATA").glob("*.JFT"))
    assert len(cache) == 1 and cache[0].name == jft_codec.sd_path(cam_sha.hex(), fp=False).split("/")[-1]
    parsed_cache = jft_codec.decode(cache[0].read_bytes())
    assert parsed_cache["key"] == (cam_sha[:8], 6, 3, 100, 0)
    assert parsed_cache["payload"] == parsed["payload"]

    # legacy --hash-name compatibility
    sd_hash = tmp_path / "SD_HASH"
    assert cli.main(["export-sd", str(jft), "--cube", str(tmp_path / "film.cube"),
                     "--out", str(sd_hash), "--hash-name",
                     "--input-space", "rec709", "--input-gamma", "linear",
                     "--color-matrix", "standard",
                     "--source-input-space", "camera-linear",
                     "--source-color-matrix", "standard",
                     "--source-output", "srgb-g22"]) == 0
    hash_cache = list((sd_hash / "fpSup" / "LUTDATA").glob("*.JFT"))
    assert len(hash_cache) == 1 and hash_cache[0].name == jft_codec.sd_path(cube.source_sha256).split("/")[-1]
    # identity is rebound and the header is re-scored against the shipped cube;
    # the payload itself must be unchanged
    assert jft_codec.decode(hash_cache[0].read_bytes())["payload"] == parsed["payload"]

    # without --cube a *scored* export is refused (no target to re-score);
    # the explicit unscored path writes a labelled hardware preset, not a JFT
    sd_cam1_no_cube = tmp_path / "SD_NO_CUBE"
    assert cli.main(["export-sd", str(jft), "--out", str(sd_cam1_no_cube)]) == 1
    assert not list(sd_cam1_no_cube.rglob("*.JFT"))
    assert cli.main(["export-sd", str(jft), "--out", str(sd_cam1_no_cube),
                     "--hardware-params"]) == 0
    presets = list(sd_cam1_no_cube.glob("*.hw.json"))
    assert len(presets) == 1
    assert json.loads(presets[0].read_text())["scoring"] == "unscored"


def test_fit_refuses_error_diagnostics(tmp_path, capsys):
    size = 2
    lines = ['# FPSUP_OUTPUT_GAMMA "gamma99"', f"LUT_3D_SIZE {size}"]
    lines += ["0.5 0.5 0.5"] * (size ** 3)
    cube_path = tmp_path / "bad.cube"
    cube_path.write_text("\n".join(lines) + "\n")
    assert cli.main(["fit", str(cube_path), "-o", str(tmp_path / "o")]) == 1
    assert "refusing to fit" in capsys.readouterr().err


def test_missing_file_is_an_error(tmp_path):
    assert cli.main(["inspect", str(tmp_path / "nope.cube")]) == 1


def test_compare_identical_is_zero(tmp_path, capsys):
    _write_cube(tmp_path / "identity.cube", "identity")
    out = tmp_path / "out"
    assert cli.main(["fit", str(tmp_path / "identity.cube"), "-o", str(out),
                     "--adam", "40", "--lbfgs", "10"]) == 0
    capsys.readouterr()
    assert cli.main(["compare", str(out / "identity.JFT"), str(out / "identity.JFT")]) == 0
    assert "ΔE00 mean 0.0000" in capsys.readouterr().out


def test_fit_color_matrix_off_sets_header_matrix_one(tmp_path, capsys):
    _write_cube(tmp_path / "identity.cube", "identity")
    out = tmp_path / "out_off"
    assert cli.main(["fit", str(tmp_path / "identity.cube"), "-o", str(out),
                     "--color-matrix", "off", "--adam", "30", "--lbfgs", "10",
                     "--export-sd", str(tmp_path / "SD")]) == 0
    capsys.readouterr()
    parsed = jft_codec.decode((out / "identity.JFT").read_bytes())
    assert parsed["key"][4] == 1
    sd_cube = cube_io.Cube.parse((tmp_path / "SD" / "fpSup" / "LUT" / "identity.cube").read_bytes())
    assert sd_cube.metadata["color_matrix"] == "off"
    assert cli.main(["verify", str(out / "identity.JFT"), "--against", str(tmp_path / "identity.cube")]) == 0
