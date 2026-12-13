"""M10 — the colour-space map must not drift between Python and the front-end."""

import re
from pathlib import Path

import pytest

from core import colorspace
from server import app as server_app

ROOT = Path(__file__).resolve().parents[1]


def _js_object(source: str, name: str) -> dict:
    m = re.search(rf"const {name} = \{{(.*?)\}};", source, re.S)
    assert m, name
    return {k: v for k, v in re.findall(r'"([^"]+)"\s*:\s*"([^"]+)"', m.group(1))}


def test_js_space_tables_agree_with_python():
    js = (ROOT / "web" / "app.js").read_text()
    canonical = _js_object(js, "CANONICAL_INPUT_SPACES")
    m = re.search(r"const REVERSE_INPUT_SPACES = \{(.*?)\};", js, re.S)
    assert m
    reverse = {k: (a, b) for k, a, b in re.findall(
        r'"([^"]+)"\s*:\s*\[\s*"([^"]+)"\s*,\s*"([^"]+)"\s*\]', m.group(1))}
    assert canonical and reverse
    for fpsup_pair, studio in canonical.items():
        assert colorspace.resolve_space(fpsup_pair) == colorspace.resolve_space(studio), fpsup_pair
    for studio, pair in reverse.items():
        assert colorspace.resolve_space(studio) == colorspace.resolve_space("/".join(pair)), studio


def test_spaces_endpoint_is_the_python_table():
    from fastapi.testclient import TestClient
    client = TestClient(server_app.app)
    info = client.get("/api/spaces").json()
    assert set(info["spaces"]) == set(colorspace.SPACES)
    assert info["spaces"]["acescct"] == ["aces-ap1", "acescct"]
    assert info["fpsup_gamuts"]["aces"] == "aces-ap0"
