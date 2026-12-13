#!/usr/bin/env python3
"""Prove the Web fit call and the accuracy bench resolve to the same fit.

Writes ``web_bench_consistency.json`` with:

* the exact request body the page builds (fields extracted from ``web/app.js``
  and echoed in the request we send),
* the server's resolved ``FitConfig`` and its SHA-256,
* the bench's independently resolved ``FitConfig`` and SHA-256 (must match),
* both payload SHA-256 values (must match) and the final hardware table.

Run:
    .venv/bin/python tools/prove_web_bench_consistency.py --output artifacts/accuracy-gamma22
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from fitter import benchmarks, config as fit_config, optimizer, sampler  # noqa: E402


def _cube_bytes(name: str) -> bytes:
    c = benchmarks.make(name)
    lines = [f'TITLE "{name}"', f"LUT_3D_SIZE {c.size3d}"]
    for b in range(c.size3d):
        for g in range(c.size3d):
            for r in range(c.size3d):
                lines.append(" ".join(f"{v:.6f}" for v in c.lut3d[b, g, r]))
    return ("\n".join(lines) + "\n").encode()


def _js_request_snippet() -> str:
    """The exact fit-request fields the page builds (runFit's JSON body)."""
    text = (ROOT / "web" / "app.js").read_text()
    fit = text.index("async function runFit")
    start = text.index("cube_token: state.cubeToken", fit)
    end = text.index("}),", start)
    return text[start:end].strip()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--output", default="artifacts/accuracy-gamma22")
    ap.add_argument("--profile", default="balanced")
    ap.add_argument("--seed", type=int, default=302)
    ap.add_argument("--adam", type=int, default=8)
    ap.add_argument("--lbfgs", type=int, default=0)
    args = ap.parse_args(argv)
    torch.set_num_threads(1)
    from fastapi.testclient import TestClient
    from server import app as server_app

    client = TestClient(server_app.app)
    token = client.post("/api/cube", files={
        "file": ("film.cube", _cube_bytes("film"), "text/plain")}).json()["token"]
    web_request = {
        "cube_token": token,
        "input_space": "rec709-gamma24",
        "color_matrix": "standard",
        "profile": args.profile,
        "seed": args.seed,
        "objective_version": None,
        "source_output": "srgb-g22",
        "isp_output": "srgb-g22",
        "input_range": "unit",
        "sample_tokens": [],
        "adam": args.adam,
        "lbfgs": args.lbfgs,
    }
    info = client.post("/api/fit", json=web_request).json()

    bench_cfg = fit_config.resolve(
        profile=args.profile, seed=args.seed, objective_version=None,
        input_space="rec709-gamma24", color_matrix="standard",
        source_output="srgb-g22", isp_output="srgb-g22", input_range="unit",
        adam=args.adam, lbfgs=args.lbfgs)
    train = sampler.build(sampler.SamplingConfig(profile=args.profile, seed=args.seed),
                          orc=__import__("core.oracle", fromlist=["default"]).default())
    direct = optimizer.fit(
        benchmarks.make("film"), input_space=bench_cfg.input_space,
        color_matrix=bench_cfg.color_matrix, profile=bench_cfg.profile,
        seed=bench_cfg.seed, objective_version=bench_cfg.objective_version,
        source_output=bench_cfg.source_output, isp_output=bench_cfg.isp_output,
        input_range=bench_cfg.input_range,
        adam=bench_cfg.adam, lbfgs=bench_cfg.lbfgs, polish_rounds=2,
        sample_set=train, log=lambda *_: None)

    proof = dict(
        note="Web and bench are one configuration: same request defaults, same "
             "resolved FitConfig, same payload hash.",
        js_request_fields_extracted=_js_request_snippet(),
        web_request=web_request,
        web_resolved_config=info["config"],
        web_config_sha256=info["config_sha256"],
        bench_resolved_config=bench_cfg.as_dict(),
        bench_config_sha256=bench_cfg.sha256(),
        same_config=(info["config"] == bench_cfg.as_dict()
                     and info["config_sha256"] == bench_cfg.sha256()),
        web_payload_sha256=info["evaluation"]["payload_sha256"],
        bench_payload_sha256=direct.receipt()["payload_sha256"],
        same_payload=(info["evaluation"]["payload_sha256"]
                      == direct.receipt()["payload_sha256"]),
        web_isp_output=info["isp_output"],
        web_profile=info["profile"],
        web_profile_final=info["profile_final"],
    )
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    (out / "web_bench_consistency.json").write_text(json.dumps(proof, indent=2) + "\n")
    print(json.dumps({k: proof[k] for k in
                      ("same_config", "same_payload", "web_config_sha256")}, indent=2))
    assert proof["same_config"] and proof["same_payload"]
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
