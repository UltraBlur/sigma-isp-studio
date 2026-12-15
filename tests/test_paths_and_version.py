"""Unit tests for version consistency and configurable reference paths."""

from __future__ import annotations

import importlib
import tomllib

import pytest

import core
from core import paths


@pytest.mark.unit
def test_version_matches_version_file_and_pyproject():
    version_file = (paths.STUDIO / "VERSION").read_text(encoding="utf-8").strip()
    assert core.__version__ == version_file

    pyproject = tomllib.loads((paths.STUDIO / "pyproject.toml").read_text(encoding="utf-8"))
    assert pyproject["project"]["version"] == core.__version__


@pytest.mark.unit
def test_require_raises_helpful_error_for_missing_path(tmp_path):
    missing = tmp_path / "missing_ref_file"
    with pytest.raises(FileNotFoundError) as exc_info:
        paths.require(missing)
    msg = str(exc_info.value)
    assert str(missing) in msg
    assert "FPSUP_DIR" in msg
    assert "FPLSUP_DIR" in msg
    assert "ijigen/fpSup" in msg
    assert "kxms/fplsup" in msg


@pytest.mark.unit
def test_fpsup_and_fplsup_env_overrides(monkeypatch, tmp_path):
    custom_fpsup = tmp_path / "custom-fpSup"
    custom_fplsup = tmp_path / "custom-fplsup"
    custom_fpsup.mkdir()
    custom_fplsup.mkdir()

    monkeypatch.setenv("FPSUP_DIR", str(custom_fpsup))
    monkeypatch.setenv("FPLSUP_DIR", str(custom_fplsup))
    reloaded = importlib.reload(paths)
    try:
        assert reloaded.FPSUP == custom_fpsup.resolve()
        assert reloaded.FPLSUP == custom_fplsup.resolve()
        assert reloaded.JFIT_C == custom_fpsup.resolve() / "fpSup/lut/native/jfit.c"
        assert reloaded.IMPORT_JFT_PY == custom_fplsup.resolve() / "lut/import_jft.py"
    finally:
        monkeypatch.delenv("FPSUP_DIR", raising=False)
        monkeypatch.delenv("FPLSUP_DIR", raising=False)
        importlib.reload(paths)


@pytest.mark.unit
def test_server_main_prints_version_and_warns_missing_repos(monkeypatch, tmp_path, capsys):
    from server import __main__ as server_main

    monkeypatch.setattr(paths, "FPSUP", tmp_path / "no-fpSup")
    monkeypatch.setattr(paths, "FPLSUP", tmp_path / "no-fplsup")

    called = {}

    def fake_run(app, host, port, reload, log_level):
        called.update(app=app, host=host, port=port, reload=reload, log_level=log_level)

    monkeypatch.setattr(server_main.uvicorn, "run", fake_run)
    rc = server_main.main(["--port", "8792"])
    assert rc == 0
    assert called == {
        "app": "server.app:app",
        "host": "127.0.0.1",
        "port": 8792,
        "reload": False,
        "log_level": "info",
    }
    captured = capsys.readouterr()
    assert f"SIGMA ISP Studio v{core.__version__}" in captured.out
    assert "FPSUP_DIR" in captured.err
    assert "FPLSUP_DIR" in captured.err
    assert "ijigen/fpSup" in captured.err
    assert "kxms/fplsup" in captured.err

