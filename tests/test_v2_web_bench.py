"""Acceptance C — the Web call and the benchmark resolve to the same fit."""

import json

import numpy as np
import pytest

from fitter import benchmarks, config as fit_config, optimizer, sampler


def _client():
    from fastapi.testclient import TestClient
    from server.app import app
    return TestClient(app)


def _cube_bytes(name):
    c = benchmarks.make(name)
    lines = [f'TITLE "{name}"', f"LUT_3D_SIZE {c.size3d}"]
    for b in range(c.size3d):
        for g in range(c.size3d):
            for r in range(c.size3d):
                lines.append(" ".join(f"{v:.6f}" for v in c.lut3d[b, g, r]))
    return ("\n".join(lines) + "\n").encode()


def test_web_request_and_bench_resolver_produce_the_same_payload(tmp_path):
    client = _client()
    token = client.post("/api/cube", files={
        "file": ("film.cube", _cube_bytes("film"), "text/plain")}).json()["token"]
    # exactly what web/app.js sends (profile/seed/objective/output/transform/budget)
    web_request = {
        "cube_token": token, "profile": "balanced", "seed": 302,
        "objective_version": None, "source_output": "srgb-g22",
        "isp_output": "srgb-g22", "input_space": "rec709-gamma24",
        "color_matrix": "standard", "samples": "chart+dense",
        "adam": 8, "lbfgs": 0, "sample_tokens": [],
    }
    res = client.post("/api/fit", json=web_request)
    assert res.status_code == 200
    info = res.json()

    bench_cfg = fit_config.resolve(
        profile="balanced", seed=302, objective_version=None,
        input_space="rec709-gamma24", color_matrix="standard",
        source_output="srgb-g22", isp_output="srgb-g22",
        adam=8, lbfgs=0)
    assert info["config"] == bench_cfg.as_dict()
    assert info["config_sha256"] == bench_cfg.sha256()

    train = sampler.build(sampler.SamplingConfig(profile="balanced", seed=302),
                          orc=__import__("core.oracle", fromlist=["default"]).default())
    direct = optimizer.fit(
        benchmarks.make("film"), input_space=bench_cfg.input_space,
        color_matrix=bench_cfg.color_matrix, profile=bench_cfg.profile,
        seed=bench_cfg.seed, objective_version=bench_cfg.objective_version,
        source_output=bench_cfg.source_output, isp_output=bench_cfg.isp_output,
        adam=bench_cfg.adam, lbfgs=bench_cfg.lbfgs, polish_rounds=2,
        sample_set=train, log=lambda *_: None)
    assert info["evaluation"]["payload_sha256"] == direct.receipt()["payload_sha256"]
    assert info["hw"] == __import__("server.app", fromlist=["_hw_to_json"])._hw_to_json(direct.hw)


def test_web_objective_selector_matches_the_python_profile_default():
    # web maps profile -> auto objective; this is the same rule resolve() uses
    assert fit_config.resolve(profile="legacy").objective_version == "v1"
    assert fit_config.resolve(profile="balanced").objective_version == "v2"
    assert fit_config.resolve(profile="adaptive",
                             sample_tokens=("img",)).objective_version == "v2"
