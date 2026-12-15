"""Acceptance B2 — a CLI re-export must re-score against the cube it ships."""

import base64
import json

import numpy as np
import pytest

from core import cube_io, isp_params as K, jft_codec, synth
from fitter import cli, evaluation


def _all_cube(path, value):
    rows = [f"{value} {value} {value}"] * 8
    path.write_text('TITLE "x"\nLUT_3D_SIZE 2\n' + "\n".join(rows) + "\n")
    return path


def _write_black_jft(path):
    hw = synth.identity_hardware()
    payload = K.payload(hw)
    cube = cube_io.Cube.read(_tmp_black(path))
    ev = evaluation.evaluate_export(
        payload, evaluation.EvaluationSource.from_cube(cube),
        transform=evaluation.Transform("rec709-gamma24", "off",
                                       "rec709-gamma24", "rec709-gamma24"),
        include_chart=True)
    data = jft_codec.encode(payload, (bytes.fromhex(cube.source_sha256[:16]), 3, 2, 100, 0),
                            stats=evaluation.header_stats(ev), chart=ev.chart)
    path.write_bytes(data)
    return ev


def _tmp_black(path):
    cube_path = path.with_suffix(".cube")
    _all_cube(cube_path, 0.0)
    return cube_path


def test_export_sd_rescores_against_the_cube_it_ships(tmp_path, capsys):
    black_cube = _all_cube(tmp_path / "black.cube", 0.0)
    jft = tmp_path / "look.JFT"
    black_ev = _write_black_jft(jft)
    assert black_ev.protocol["de76_mean"] == pytest.approx(42.049, abs=0.01)

    white_cube = _all_cube(tmp_path / "white.cube", 1.0)
    out = tmp_path / "SD"
    code = cli.main(["export-sd", str(jft), "--cube", str(white_cube), "--out", str(out),
                     "--color-matrix", "off", "--source-input-space", "rec709-gamma24",
                     "--source-output", "rec709-gamma24", "--isp-output", "rec709-gamma24"])
    assert code == 0
    capsys.readouterr()
    produced = next((out / "fpSup" / "LUTDATA").glob("*.JFT"))
    parsed = jft_codec.decode(produced.read_bytes())
    expected = evaluation.evaluate_export(
        parsed["payload"], evaluation.EvaluationSource.from_cube(cube_io.Cube.read(white_cube)),
        transform=evaluation.Transform("rec709-gamma24", "off",
                                       "rec709-gamma24", "rec709-gamma24"),
        include_chart=True)
    assert tuple(parsed["stats"]) == pytest.approx(evaluation.header_stats(expected), abs=0.0051)
    assert parsed["stats"][0] == pytest.approx(81.3874, abs=0.006)
    assert parsed["stats"][1] == pytest.approx(99.7268, abs=0.006)
    assert parsed["chart"] == expected.chart
    assert parsed["chart"] != black_ev.chart


def test_export_sd_without_source_refuses_scored_and_offers_hardware_preset(tmp_path, capsys):
    jft = tmp_path / "look.JFT"
    _write_black_jft(jft)
    out = tmp_path / "SD"
    assert cli.main(["export-sd", str(jft), "--out", str(out)]) == 1
    assert "refusing a scored export without a source" in capsys.readouterr().err
    assert not list(out.rglob("*.JFT"))

    assert cli.main(["export-sd", str(jft), "--out", str(out), "--hardware-params"]) == 0
    capsys.readouterr()
    presets = list(out.glob("*.hw.json"))
    assert len(presets) == 1
    preset = json.loads(presets[0].read_text())
    assert preset["scoring"] == "unscored" and "warning" in preset


def test_hash_name_reexport_rebinds_identity_and_recomputes(tmp_path, capsys):
    b = _all_cube(tmp_path / "b.cube", 0.0)
    jft = tmp_path / "look.JFT"
    _write_black_jft(jft)
    w = _all_cube(tmp_path / "w.cube", 1.0)
    out = tmp_path / "SD"
    assert cli.main(["export-sd", str(jft), "--cube", str(w), "--out", str(out),
                     "--hash-name", "--color-matrix", "off",
                     "--source-input-space", "rec709-gamma24",
                     "--source-output", "rec709-gamma24",
                     "--isp-output", "rec709-gamma24"]) == 0
    text = capsys.readouterr().err
    assert "source changed" in text
    produced = next((out / "fpSup" / "LUTDATA").glob("*.JFT"))
    parsed = jft_codec.decode(produced.read_bytes())
    wcube = cube_io.Cube.read(w)
    assert parsed["key"][0] == bytes.fromhex(wcube.source_sha256[:16])
    assert parsed["stats"][0] == pytest.approx(81.3874, abs=0.006)


def test_unknown_output_encoding_is_rejected_by_cli(tmp_path, capsys):
    cube = _all_cube(tmp_path / "x.cube", 0.5)
    out = tmp_path / "out"
    assert cli.main(["fit", str(cube), "-o", str(out), "--isp-output", "gamma2.4",
                     "--adam", "1", "--lbfgs", "0"]) != 0
    assert "output encoding" in capsys.readouterr().err
