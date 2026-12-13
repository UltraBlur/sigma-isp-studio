#!/usr/bin/env python3
"""Accuracy bench: legacy vs balanced vs adaptive on locked test sets (M9).

    .venv/bin/python tools/bench_accuracy.py --profiles legacy balanced adaptive \
        --sample library/samples/FPL00349.DNG --seed 302 --output artifacts/accuracy

What it does
------------
* builds each profile's training set (legacy = the old chart+dense set, balanced =
  the multi-distribution set, adaptive = balanced + one or more selected images);
* fits the requested LUTs with identical target, transform, budgets and threads;
* scores every candidate on
    - the *selection* set (generic validation, seed+1, used for candidate gating),
    - the *test* set (independent random RGB seed+2 AND held-out real pixels from
      the sample image; locked and only evaluated at the end);
* reports overall / over-white / near-black / skin-proxy / gamut-boundary / the
  24 hue sectors, the target clip rate and the worst points;
* writes results.json, groups.csv, summary.md and (with --ablation) the
  reproducible A/B/C single-image experiment from the hand-off.

The numbers are software-simulation results on synthetic LUTs; a single image is
neither cross-scene nor camera validation.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core import checker, deltae, isp_numpy  # noqa: E402
from fitter import acceptance, benchmarks, config as fit_config, optimizer, sampler  # noqa: E402

HUE_NAMES = [f"{i * 15:03d}" for i in range(24)]
from core import cube_io  # noqa: E402


def _cube(name: str):
    """The six benchmark looks + a local highlight-rolloff stress LUT."""
    if name != "highlight-rolloff":
        return benchmarks.make(name)
    size = 17
    lines = ['TITLE "highlight-rolloff"', f"LUT_3D_SIZE {size}"]
    grid = np.linspace(0.0, 1.0, size)
    for b in grid:
        for g in grid:
            for r in grid:
                v = np.array([r, g, b])
                # soft shoulder above ~0.7, no clipping below 1
                out = np.where(v <= 0.7, v, 0.7 + (1.0 - 0.7) * np.tanh((v - 0.7) / (1.0 - 0.7)))
                out = np.clip(out, 0.0, 1.0)
                lines.append(" ".join(f"{x:.6f}" for x in out))
    return cube_io.Cube.parse(("\n".join(lines) + "\n").encode())


def _hue_sector(xs: np.ndarray) -> np.ndarray:
    mx = xs.max(axis=1)
    mn = xs.min(axis=1)
    delta = np.maximum(mx - mn, 1e-12)
    r, g, b = xs[:, 0], xs[:, 1], xs[:, 2]
    hue = np.where(mx == r, ((g - b) / delta) % 6,
                   np.where(mx == g, (b - r) / delta + 2, (r - g) / delta + 4))
    hue = hue * 60.0
    chroma = (mx - mn) / np.maximum(mx, 1e-12)
    return np.where(chroma < 0.05, -1, (hue // 15).astype(int) % 24)


def _groups(xs: np.ndarray) -> dict:
    mx = xs.max(axis=1)
    mn = xs.min(axis=1)
    luma = xs @ np.array([0.2126, 0.7152, 0.0722])
    chroma = (mx - mn) / np.maximum(mx, 1e-12)
    hue = _hue_sector(xs)
    return dict(
        all=np.ones(len(xs), bool),
        over_white=mx > 1.0,
        near_black=mx < 0.02,
        mid_grey=(luma >= 0.12) & (luma <= 0.28) & (chroma < 0.15),
        gamut_boundary=(mx > 0.98) | (mn < 0.002),
        grey=(mx - mn) <= 0.02 * np.maximum(mx, 1e-9),
        skin=((hue == 1) | (hue == 2)) & (chroma > 0.12) & (chroma < 0.7) & (mx > 0.2),
    )


def score(payload: bytes, cube, xs: np.ndarray, space: str, cm: str, *,
          source_output: str = "srgb-g22", isp_output: str = "srgb-g22") -> dict:
    render = sampler.render_target(cube, xs, space, color_matrix=cm,
                                   source_output=source_output, isp_output=isp_output)
    clipped = np.abs(render.source_codes - render.codes).any(axis=1) if render.converted else \
        np.zeros(len(xs), bool)
    want = isp_numpy.output_code_to_lab(render.codes, isp_output)
    pred = isp_numpy.packed_output_lab(payload, xs, isp_output)
    de = np.asarray(deltae.delta_e2000(pred, want), np.float64)
    out = dict(n=int(len(de)),
               target_clip_rate=render.clipped_fraction,
               target_clipped=int(round(render.clipped_fraction * len(xs))),
               source_converted=render.converted,
               source_output=source_output, isp_output=isp_output)
    for name, mask in _groups(xs).items():
        if not mask.any():
            out[name] = None
            continue
        block = de[mask]
        out[name] = dict(n=int(block.size), mean=float(block.mean()),
                         p95=float(np.percentile(block, 95)),
                         p99=float(np.percentile(block, 99)),
                         max=float(block.max()))
    sectors = []
    sec = _hue_sector(xs)
    for i in range(24):
        block = de[sec == i]
        sectors.append(dict(hue=i * 15, n=int(block.size),
                            mean=float(block.mean()) if block.size else None,
                            p95=float(np.percentile(block, 95)) if block.size else None))
    out["sectors"] = sectors
    worst = int(np.argmax(de))
    out["worst"] = dict(index=worst, de00=float(de[worst]),
                        rgb=[float(v) for v in xs[worst]],
                        target_lab=[float(v) for v in want[worst]],
                        pred_lab=[float(v) for v in pred[worst]])
    return out


def _metrics(block: dict) -> dict:
    return dict(mean=block["mean"], p95=block["p95"], max=block["max"])


def build_train(profile: str, cubes, orc, seed: int, images: list[np.ndarray]):
    if profile == "legacy":
        return sampler.samples("chart+dense", orc=orc)
    config = sampler.SamplingConfig(profile="adaptive" if profile == "adaptive" else "balanced",
                                    seed=seed, images=tuple(images) if profile == "adaptive" else ())
    return sampler.build(config, orc=orc)


def run(args) -> dict:
    torch.set_num_threads(1)
    outdir = Path(args.output)
    outdir.mkdir(parents=True, exist_ok=True)
    from core import oracle
    orc = oracle.default()

    images, notes = [], []
    held_out = None
    if args.sample:
        from server import decode
        for path in args.sample:
            p = Path(path)
            sample = decode.decode(p.read_bytes(), p.name)
            pix = np.asarray(sample.rgb, np.float64).reshape(-1, 3)
            notes.append(sample.note)
            if len(args.sample) == 1:
                rng = np.random.default_rng(args.seed + 1)
                hold = rng.choice(len(pix), min(args.holdout, len(pix)), replace=False)
                mask = np.ones(len(pix), bool)
                mask[hold] = False
                held_out = pix[hold]
                images.append(pix[mask])
            else:
                images.append(pix)
        if len(args.sample) > 1:
            held_out = images.pop()           # last scene is the test scene
            notes.append("multi-image: the last image is the held-out test scene")

    test_random = np.random.default_rng(args.seed + 2).random((args.test_size, 3))

    if args.ablation_only:
        _ablation(outdir, args, orc)
        return {}

    train_sets = {}
    for profile in args.profiles:
        train_sets[profile] = build_train(profile, None, orc, args.seed, images)
    # one shared selection set that contains no row from any profile's training set
    union_xs = np.vstack([ts.xs for ts in train_sets.values()])
    union = sampler.SampleSet(xs=union_xs,
                              names=["train"] * len(union_xs),
                              weights=np.ones(len(union_xs)))
    selection = sampler.validation_set(seed=args.selection_seed, exclude=union)
    results = dict(meta=dict(seed=args.seed, profiles=args.profiles, cubes=args.cubes,
                             samples=[str(s) for s in (args.sample or [])],
                             decode_notes=notes,
                             adam=args.adam, lbfgs=args.lbfgs,
                             source_output=args.source_output,
                             isp_output=args.isp_output,
                             objective=args.objective,
                             selection_seed=args.selection_seed,
                             selection_overlap=selection.meta.get("overlap"),
                             threshold_note="engineering gate, not camera validation"),
                   profiles={})
    for profile in args.profiles:
        results["profiles"][profile] = {}
        for cube_name in args.cubes:
            cube = _cube(cube_name)
            train = train_sets[profile]
            cfg = fit_config.resolve(
                profile=profile, seed=args.seed, objective_version=args.objective,
                input_space="rec709-gamma24", color_matrix="standard",
                source_output=args.source_output, isp_output=args.isp_output,
                adam=args.adam, lbfgs=args.lbfgs,
                sample_tokens=tuple(f"img{i}" for i in range(len(images)))
                if profile == "adaptive" and images else ())
            t0 = time.perf_counter()
            result = optimizer.fit(
                cube, input_space=cfg.input_space, color_matrix=cfg.color_matrix,
                profile=cfg.profile, seed=cfg.seed,
                sample_images=images if cfg.profile == "adaptive" else None,
                objective_version=cfg.objective_version,
                source_output=cfg.source_output, isp_output=cfg.isp_output,
                selection_seed=args.selection_seed,
                adam=cfg.adam, lbfgs=cfg.lbfgs, polish_rounds=2, sample_set=train,
                log=lambda *_: None)
            seconds = time.perf_counter() - t0
            tag = f"{profile}/{cube_name}"
            entry = dict(profile=profile, cube=cube_name, seconds=round(seconds, 2),
                         config=cfg.as_dict(), config_sha256=cfg.sha256(),
                         profile_final=result.profile_final,
                         train=result.stats.as_dict(), selection_choice=result.selection,
                         payload_sha256=result.receipt()["payload_sha256"],
                         target_status="scored")
            entry["selection_set"] = score(result.payload, cube, selection.xs,
                                           cfg.input_space, cfg.color_matrix,
                                           source_output=cfg.source_output,
                                           isp_output=cfg.isp_output)
            entry["test_random"] = score(result.payload, cube, test_random,
                                         cfg.input_space, cfg.color_matrix,
                                         source_output=cfg.source_output,
                                         isp_output=cfg.isp_output)
            entry["test_real"] = (None if held_out is None else
                                  score(result.payload, cube, held_out,
                                        cfg.input_space, cfg.color_matrix,
                                        source_output=cfg.source_output,
                                        isp_output=cfg.isp_output))
            results["profiles"][profile][cube_name] = entry
            print(f"  {tag}: {seconds:.1f}s  train {result.stats.de00_mean:.4f}  "
                  f"selection {entry['selection_set']['all']['mean']:.4f}  "
                  f"test-random {entry['test_random']['all']['mean']:.4f}")

    # gate balanced/adaptive against legacy per cube on the selection set
    gates = {}
    for cube_name in args.cubes:
        base = results["profiles"]["legacy"][cube_name]["selection_set"]
        base_m = dict(_metrics(base["all"]),
                      over_white_p95=(base["over_white"] or {}).get("p95"),
                      grey_p95=(base["grey"] or {}).get("p95"))
        base_m = {k: v for k, v in base_m.items() if v is not None}
        table = {}
        for profile in args.profiles:
            if profile == "legacy":
                continue
            m = results["profiles"][profile][cube_name]["selection_set"]
            cand = dict(_metrics(m["all"]),
                        over_white_p95=(m["over_white"] or {}).get("p95"),
                        grey_p95=(m["grey"] or {}).get("p95"))
            cand = {k: v for k, v in cand.items() if v is not None}
            table[profile] = acceptance.evaluate_candidate(cand, base_m)
        gates[cube_name] = dict(baseline=base_m, table=table,
                                choice=acceptance.choose(
                                    {p: dict(_metrics(results["profiles"][p][cube_name]["selection_set"]["all"]),
                                             over_white_p95=((results["profiles"][p][cube_name]["selection_set"]["over_white"] or {}).get("p95")),
                                             grey_p95=((results["profiles"][p][cube_name]["selection_set"]["grey"] or {}).get("p95")))
                                     for p in args.profiles if p != "legacy"}, base_m))
    results["gates"] = gates

    (outdir / "results.json").write_text(json.dumps(results, indent=2) + "\n")
    _write_csv(outdir / "groups.csv", results)
    _write_summary(outdir / "summary.md", results, args)
    if args.ablation:
        _ablation(outdir, args, orc)
    print(f"wrote {outdir/'results.json'}, {outdir/'groups.csv'}, {outdir/'summary.md'}")
    return results


def _write_csv(path: Path, results: dict) -> None:
    with path.open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["profile", "cube", "set", "group", "n", "mean", "p95", "p99", "max"])
        for profile, per_cube in results["profiles"].items():
            for cube, entry in per_cube.items():
                for set_name in ("selection_set", "test_random", "test_real"):
                    block = entry.get(set_name)
                    if not block:
                        continue
                    for group in ("all", "over_white", "near_black", "mid_grey",
                              "gamut_boundary", "grey", "skin"):
                        g = block.get(group)
                        if g:
                            w.writerow([profile, cube, set_name, group, g["n"],
                                        f"{g['mean']:.6f}", f"{g['p95']:.6f}",
                                        f"{g['p99']:.6f}", f"{g['max']:.6f}"])
                    for sec in block["sectors"]:
                        if sec["mean"] is not None:
                            w.writerow([profile, cube, set_name, f"hue{sec['hue']:03d}",
                                        sec["n"], f"{sec['mean']:.6f}",
                                        f"{sec['p95']:.6f}", "", ""])


def _fmt(block) -> str:
    if not block:
        return "—"
    if "mean" in block:
        return f"{block['mean']:.4f} / {block['p95']:.4f} / {block['max']:.4f}"
    if "de00_mean" in block:
        return (f"{block['de00_mean']:.4f} / {block['de00_p95']:.4f} / "
                f"{block['de00_max']:.4f}")
    return "—"


def _write_summary(path: Path, results: dict, args) -> None:
    lines = ["# Accuracy bench", "",
             f"seed {results['meta']['seed']}; profiles {', '.join(results['meta']['profiles'])}; "
             f"cubes {', '.join(results['meta']['cubes'])}", "",
             "All numbers are ΔE00 mean / P95 / max. The selection set drives the",
             "candidate gate; the random and real test sets are locked final checks.",
             "Software simulation only (synthetic LUTs, no camera measurement).", ""]
    for profile, per_cube in results["profiles"].items():
        lines.append(f"## {profile}")
        lines.append("")
        lines.append("| cube | train | selection | test random | test real |")
        lines.append("|---|---|---|---|---|")
        for cube, entry in per_cube.items():
            lines.append(f"| {cube} | {_fmt(entry['train'])} | {_fmt(entry['selection_set']['all'])} | "
                         f"{_fmt(entry['test_random']['all'])} | {_fmt(entry['test_real']['all'] if entry['test_real'] else None)} |")
        lines.append("")
    lines.append("## Locked test tails (real held-out and over-white P95)")
    lines.append("")
    lines.append("| profile | cube | real mean / P95 | over-white P95 |")
    lines.append("|---|---|---|---|")
    for profile, per_cube in results["profiles"].items():
        for cube, entry in per_cube.items():
            real = entry.get("test_real")
            over = (real or {}).get("over_white") or {}
            lines.append(
                f"| {profile} | {cube} | "
                f"{(real['all']['mean'] if real else float('nan')):.4f} / "
                f"{(real['all']['p95'] if real else float('nan')):.4f} | "
                f"{over.get('p95', float('nan')):.4f} |")
    lines.append("")
    lines.append("## Gate (selection set, balanced/adaptive vs legacy)")
    lines.append("")
    for cube in results["meta"]["cubes"]:
        for profile in results["meta"]["profiles"]:
            if profile == "legacy":
                continue
            entry = results["profiles"][profile][cube]
            sel = (entry.get("selection_choice") or {}).get("selection") or {}
            gate = sel.get("gate") or {}
            status = "pass" if gate.get("ok") else "FAIL -> legacy fallback"
            checks = ", ".join(
                f"{c['metric']}{'✓' if c['passed'] else '✗'}"
                for c in gate.get("checks", []))
            lines.append(
                f"- {cube} / {profile}: **{status}** "
                f"(candidate {sel.get('candidate', {}).get('mean', float('nan')):.4f}, "
                f"baseline {sel.get('baseline', {}).get('mean', float('nan')):.4f}; {checks})")
    lines.append("")
    lines.append("Legacy rows are the baseline; a fallback row means the requested "
                 "profile was rejected and its payload equals the legacy result.")
    lines.append("")
    path.write_text("\n".join(lines) + "\n")


def _ablation(outdir: Path, args, orc) -> None:
    """The M9.1 single-image A/B/C baseline (fixed seeds 302..305)."""
    if not args.sample:
        raise SystemExit("--ablation needs --sample")
    from server import decode
    p = Path(args.sample[0])
    pix = np.asarray(decode.decode(p.read_bytes(), p.name).rgb, np.float64).reshape(-1, 3)
    test_rgb = np.random.default_rng(302).random((8192, 3))
    extra = np.random.default_rng(303).random((2048, 3))
    idx = np.random.default_rng(304).choice(len(pix), 32768, replace=False)
    j = np.random.default_rng(305).choice(len(pix), 1100, replace=False)
    train_idx = j[~np.isin(j, idx)][:1024]
    assert len(train_idx) == 1024
    mix = np.vstack([extra[:1024], pix[train_idx].astype(np.float64)])
    A = sampler.samples("chart+dense", orc=orc)
    B = sampler.SampleSet(xs=np.vstack([A.xs, extra]), names=A.names + ["extra"] * len(extra),
                          weights=np.concatenate([A.weights, np.ones(len(extra))]))
    C = sampler.SampleSet(xs=np.vstack([A.xs, mix]), names=A.names + ["mix"] * len(mix),
                          weights=np.concatenate([A.weights, np.ones(len(mix))]))
    out = dict(meta=dict(note="single-image held-out experiment; not cross-scene or camera validation",
                         over_white_test=int((pix[idx].max(axis=1) > 1).sum())), results={})
    for cube_name in args.cubes:
        cube = _cube(cube_name)
        out["results"][cube_name] = {}
        for tag, set_ in (("A", A), ("B", B), ("C", C)):
            r = optimizer.fit(cube, input_space="rec709-gamma24", color_matrix="standard",
                              objective_version="v1",
                              source_output="rec709-gamma24", isp_output="rec709-gamma24",
                              adam=args.adam, lbfgs=args.lbfgs, polish_rounds=2,
                              sample_set=set_, log=lambda *_: None)
            entry = dict(payload_sha256=r.receipt()["payload_sha256"],
                         train=r.stats.as_dict())
            for kind, xs in (("real", pix[idx].astype(np.float64)), ("random", test_rgb)):
                full = score(r.payload, cube, xs, "rec709-gamma24", "standard",
                             source_output="rec709-gamma24", isp_output="rec709-gamma24")
                block = full["all"]
                entry[kind] = dict(mean=block["mean"], p95=block["p95"], max=block["max"],
                                   over_white=(full["over_white"] or {}).get("mean"))
            out["results"][cube_name][tag] = entry
            print(f"  ablation {cube_name}/{tag}: real {entry['real']['mean']:.4f}/"
                  f"{entry['real']['p95']:.4f}  random {entry['random']['mean']:.4f}/"
                  f"{entry['random']['p95']:.4f}")
    (outdir / "baseline_abc.json").write_text(json.dumps(out, indent=2) + "\n")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--profiles", nargs="+", default=["legacy", "balanced", "adaptive"],
                    choices=["legacy", "balanced", "adaptive"])
    ap.add_argument("--sample", action="append", default=[],
                    help="camera image (DNG/TIF/JPEG) for adaptive/real test; repeatable")
    ap.add_argument("--cubes", nargs="+",
                    default=["identity", "s-curve", "film", "saturated", "legal-range",
                             "hue-twist", "highlight-rolloff"])
    ap.add_argument("--seed", type=int, default=302)
    ap.add_argument("--output", default="artifacts/accuracy")
    ap.add_argument("--adam", type=int, default=150)
    ap.add_argument("--lbfgs", type=int, default=40)
    ap.add_argument("--objective", choices=["v1", "v2"], default=None,
                    help="auto by profile when omitted (legacy v1, balanced/adaptive v2)")
    ap.add_argument("--source-output", default="srgb-g22",
                    choices=["srgb-g22", "rec709-gamma24", "srgb"])
    ap.add_argument("--isp-output", default="srgb-g22",
                    choices=["srgb-g22", "rec709-gamma24", "srgb"])
    ap.add_argument("--selection-seed", type=int, default=1302,
                    help="untuned selection seed (302/304 are reproduction seeds)")
    ap.add_argument("--test-size", type=int, default=8192)
    ap.add_argument("--holdout", type=int, default=8192)
    ap.add_argument("--ablation", action="store_true", help="also run the A/B/C baseline")
    ap.add_argument("--ablation-only", action="store_true", help="run only the A/B/C baseline")
    args = ap.parse_args(argv)
    if "adaptive" in args.profiles and not args.sample:
        print("adaptive needs --sample; dropping it", file=sys.stderr)
        args.profiles = [p for p in args.profiles if p != "adaptive"]
    run(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
