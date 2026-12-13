"""M10 — the byte-budget caches: LRU eviction, pinning, notifications."""

import numpy as np
import pytest

from server import app as server_app


def test_lru_evicts_oldest_unpinned_and_notifies():
    cache = server_app.BudgetedLRU("t", 30, lambda v: len(v))
    cache.put("a", b"x" * 10)
    cache.put("b", b"x" * 10)
    cache.get("a")                       # a is now more recently used
    cache.put("c", b"x" * 15)            # 35 > 30 -> b goes
    assert "a" in cache and "c" in cache and "b" not in cache
    status = cache.status()
    assert status["entries"] == 2 and status["bytes"] == 25
    assert status["last_evictions"][-1]["key"] == "b"
    assert status["last_evictions"][-1]["reason"] == "byte budget exceeded"


def test_pinned_entry_survives_until_unpinned():
    cache = server_app.BudgetedLRU("t", 20, lambda v: len(v))
    cache.put("pinned", b"x" * 10)
    cache.pin("pinned")
    cache.put("other", b"x" * 15)        # would evict pinned, so it evicts itself
    assert "pinned" in cache and "other" not in cache
    cache.unpin("pinned")
    cache.put("new", b"x" * 15)
    assert "pinned" not in cache and "new" in cache


def test_missing_token_is_a_structured_410():
    from fastapi import HTTPException
    cache = server_app.BudgetedLRU("samples", 10, lambda v: 1)
    with pytest.raises(HTTPException) as exc:
        server_app._require("sample", cache, "gone")
    assert exc.value.status_code == 410
    assert exc.value.detail["kind"] == "sample"


def test_duplicate_fit_submission_is_rejected():
    from fastapi.testclient import TestClient
    client = TestClient(server_app.app)
    raw = b'TITLE "id"\nLUT_3D_SIZE 2\n' + b"0 0 0\n" * 8
    token = client.post("/api/cube", files={"file": ("id.cube", raw, "text/plain")}).json()["token"]
    from fitter import config as fit_config
    key = (token, fit_config.resolve().sha256())
    with server_app._fit_lock:
        server_app._fit_inflight[key] = 1.0
    try:
        res = client.post("/api/fit", json={"cube_token": token})
        assert res.status_code == 409
        assert "already running" in res.json()["detail"]["error"]
    finally:
        with server_app._fit_lock:
            server_app._fit_inflight.pop(key, None)


def test_cache_status_endpoint_lists_all_caches():
    from fastapi.testclient import TestClient
    client = TestClient(server_app.app)
    info = client.get("/api/cache/status").json()
    names = {c["name"] for c in info["caches"]}
    assert {"samples", "sample_sources", "cubes", "cube_bytes", "fits"} <= names
    assert "fit_inflight" in info
