#!/usr/bin/env python3
"""``sigma-isp`` — inspect cubes, fit them to ``.JFT``, verify and export to SD.

    sigma-isp inspect look.cube
    sigma-isp fit look.cube -o out/ [--report] [--export-sd SD/]
    sigma-isp verify out/look.JFT [--against look.cube]
    sigma-isp compare a.JFT b.JFT
    sigma-isp export-sd out/look.JFT --cube look.cube --out SD/

Exit codes: 0 ok, 1 the requested operation could not be completed (with a
diagnosis), 2 usage error.
"""

from __future__ import annotations

import argparse
import base64
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core import checker, colorspace, cube_io, deltae, isp_numpy, isp_params as K, jft_codec, upstream  # noqa: E402
from fitter import config as fit_config, diagnostics, evaluation, exporting, optimizer, sampler  # noqa: E402

_SPACE_TO_FPSUP = {
    ("709", "gamma24"): ("rec709", "gamma24"),
    ("709", "srgb"): ("srgb", "srgb"),
    ("p3d65", "gamma24"): ("p3-d65", "gamma24"),
    ("p3d60", "gamma24"): ("p3-d60", "gamma24"),
    ("709", "linear"): ("rec709", "linear"),
    ("p3d60", "linear"): ("p3-d60", "linear"),
    ("2020", "linear"): ("rec2020", "linear"),
    ("aces-ap0", "linear"): ("aces", "linear"),
    ("adobe-rgb", "adobe-rgb"): ("adobe-rgb", "adobe-rgb"),
    ("fp-sensor", "bmd-film"): ("blackmagic-design", "blackmagic-film"),
}


def _fpsup_defaults_for_input_space(space_name: str | None) -> tuple[str, str, str | None]:
    """Camera identification label for a studio input space.

    Returns ``(fpsup_space, fpsup_gamma, fallback_note)``.  A space the fp L
    enum cannot express is an error (or an explicitly noted camera-linear
    fallback), never a silent Rec.709 substitution.
    """
    if not space_name or space_name == sampler.CAMERA_LINEAR:
        return ("rec709", "gamma24",
                "camera-linear has no fp L enum: rec709/gamma24 is the identification "
                "label only; the fitted target still used camera-linear")
    if "/" in space_name:
        fpsup_space, fpsup_gamma = space_name.split("/", 1)
        try:
            jft_codec.map_camera_enums(fpsup_space, fpsup_gamma)
            return (fpsup_space, jft_codec.LEGACY_GAMMAS.get(fpsup_gamma, fpsup_gamma), None)
        except ValueError:
            pass
    try:
        pair = _SPACE_TO_FPSUP.get(colorspace.resolve_space(space_name))
    except ValueError:
        pair = None
    if pair is None:
        raise ValueError(
            f"input space {space_name!r} cannot be expressed by the fp L camera enums; "
            "export the LUT in a supported space or re-fit it (no silent Rec.709 fallback)")
    return (pair[0], pair[1], None)


def _load_cube(path: Path) -> cube_io.Cube:
    return cube_io.Cube.read(path)


def _import_check(jft_bytes: bytes) -> dict:
    """Run the real ``fplsup/lut/import_jft.py`` on the bytes before claiming success."""
    from core import paths
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "check.JFT"
        path.write_bytes(jft_bytes)
        out = Path(tmp) / "out"
        res = subprocess.run([sys.executable, str(paths.IMPORT_JFT_PY), str(path), str(out)],
                             capture_output=True, text=True)
        if res.returncode != 0:
            return dict(accepted=False, error=(res.stderr or res.stdout).strip() or "importer failed")
        receipt = json.loads((out / "lut-import.json").read_text())
        return dict(accepted=True, format=receipt["format"], files=receipt["files"])


def _print_diagnostics(diags) -> None:
    if not diags:
        print("  diagnostics: none")
        return
    for d in diags:
        print(f"  [{d.severity}] {d.code}: {d.message}")
        if d.hint:
            print(f"        -> {d.hint}")


def cmd_inspect(args) -> int:
    cube = _load_cube(args.cube)
    info = cube.summary()
    diags = cube_io.diagnose(cube)
    if args.json:
        print(json.dumps({**info, "diagnostics": [d.as_dict() for d in diags]}, indent=2))
        return 0
    print(f"{cube.title or cube.path}")
    print(f"  sha256      {info['sha256']}")
    print(f"  table       {'1D ' + str(cube.size1d) + ' + ' if cube.shaper else ''}3D {cube.size3d}")
    print(f"  domain      {info['domain_min']} .. {info['domain_max']}")
    if cube.metadata:
        print(f"  FPSUP tags  {cube.metadata}")
    print(f"  input space {sampler.default_input_space(cube)}")
    _print_diagnostics(diags)
    return 0


def cmd_fit(args) -> int:
    cube = _load_cube(args.cube)
    diags = cube_io.diagnose(cube)
    errors = [d for d in diags if d.severity == "error"]
    if errors and not args.force:
        _print_diagnostics(errors)
        print("refusing to fit an import with errors (use --force to override)", file=sys.stderr)
        return 1

    images = None
    if args.sample_image:
        from server import decode
        images = []
        for path in args.sample_image:
            rgb = np.asarray(decode.decode(Path(path).read_bytes(), Path(path).name).rgb)
            flat = np.asarray(rgb).reshape(-1, 3)
            if len(flat) > 262144:
                idx = np.linspace(0, len(flat) - 1, 262144).astype(np.int64)
                flat = flat[idx]
            images.append(np.array(flat, np.float64, copy=True))
    if args.profile == "adaptive" and not images:
        print("error: --profile adaptive needs at least one --sample-image", file=sys.stderr)
        return 2
    if args.profile == "legacy" and images:
        print("error: --sample-image is only used by balanced/adaptive profiles", file=sys.stderr)
        return 2
    try:
        cfg = fit_config.resolve(
            profile=args.profile, seed=args.seed, objective_version=args.objective,
            input_space=args.input_space, color_matrix=args.color_matrix,
            source_output=args.source_output or sampler.default_source_output(cube)[0],
            isp_output=args.isp_output, input_range=args.input_range,
            samples=args.samples, adam=args.adam, lbfgs=args.lbfgs,
            sample_tokens=tuple(f"img{i}" for i in range(len(images)))
            if args.profile == "adaptive" and images else ())
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    eval_space = cfg.input_space or sampler.default_input_space(cube)
    eval_cube, eff_info = cube_io.effective_input_cube(
        cube, input_range=cfg.input_range, gamma_key=upstream.fp_gamma_key(eval_space))
    result = optimizer.fit(cube, input_space=cfg.input_space,
                           color_matrix=cfg.color_matrix,
                           kind=cfg.samples,
                           profile=cfg.profile, seed=cfg.seed,
                           sample_images=images,
                           objective_version=cfg.objective_version,
                           source_output=cfg.source_output, isp_output=cfg.isp_output,
                           input_range=cfg.input_range, eval_cube=eval_cube,
                           effective_input=eff_info,
                           adam=cfg.adam, lbfgs=cfg.lbfgs, log=print)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    stem = Path(cube.title).stem if cube.title else Path(args.cube).stem
    stem = "".join(c if c.isalnum() or c in "-_ " else "_" for c in stem).strip() or "look"
    jft = out / f"{stem}.JFT"
    # the file's identity fields: the cube's content hash, then the companion
    # CinemaDNG settings the camera stores with a LUT (color 3, gamma 2, amount
    # 100 %, matrix 0 = Standard / 1 = OFF)
    matrix_idx = args.matrix if args.matrix is not None else jft_codec.MATRICES.index(args.color_matrix)
    key = (bytes.fromhex(cube.source_sha256[:16]), args.color, args.gamma, args.amount, matrix_idx)
    # protocol statistics are the camera's own ΔE76 over the native 72 samples;
    # the JFC1 block previews the 24 at 0 EV and is optional
    ev = evaluation.evaluate_export(
        result.payload, evaluation.EvaluationSource.from_cube(cube),
        transform=evaluation.Transform(result.input_space, cfg.color_matrix,
                                       cfg.source_output, cfg.isp_output,
                                       cfg.input_range),
        include_chart=not args.no_chart, eval_cube=eval_cube)
    data = jft_codec.encode(result.payload, key,
                            stats=evaluation.header_stats(ev), chart=ev.chart)
    jft.write_bytes(data)
    check = _import_check(data)
    print(f"import      import_jft.py: "
          f"{'accepted (' + check['format'] + ')' if check.get('accepted') else 'REJECTED: ' + check.get('error', '')}")
    if not check.get("accepted"):
        return 1
    result.evaluation = ev.as_dict()

    proto = ev.protocol
    val = ev.validation
    print(f"protocol    ΔE76 mean {proto['de76_mean']:.4f} p95 {proto['de76_p95']:.4f} "
          f"max {proto['de76_max']:.4f} · match {proto['match']}% (native 72)")
    print(f"validation  ΔE00 mean {val['de00_mean']:.4f} p95 {val['de00_p95']:.4f} "
          f"p99 {val['de00_p99']:.4f} max {val['de00_max']:.4f} (native 72)")
    print(f"output      source {cfg.source_output} -> isp {cfg.isp_output} "
          f"(objective {cfg.objective_version}, profile {cfg.profile})")
    print(f"input       range {cfg.input_range} · {eff_info.get('reason', 'as written')}")
    print(f"training    ΔE00 mean {result.stats.de00_mean:.4f} "
          f"({result.stats.kind} set, {len(result.sample_de00)} points)")

    if args.report:
        report = diagnostics.report(result, out / "report.html", write_png=args.png)
        print(f"report      {report}")
    (out / "fit.json").write_text(json.dumps(result.receipt(), indent=2) + "\n")
    print(f"wrote       {jft}  ({len(data)} bytes)")

    if args.export_sd:
        in_space, in_gamma, note = _fpsup_defaults_for_input_space(args.input_space)
        if note:
            print(f"note        {note}")
        _export_sd(jft, args.cube, Path(args.export_sd), stem,
                   hash_name=args.hash_name, input_space=in_space, input_gamma=in_gamma,
                   color_matrix=args.color_matrix, input_range=args.input_range,
                   source_output=cfg.source_output, isp_output=cfg.isp_output,
                   source_input_space=cfg.input_space,
                   source_color_matrix=cfg.color_matrix,
                   package=args.package, no_chart=args.no_chart,
                   fit_input_range=cfg.input_range)
    return 0


def _write_package(built, out: Path, *, name: str | None = None):
    """Write the built pair into the layout the package type promises."""
    cube_path = out / built.cube_rel
    jft_rel = built.jft_rel
    if name:
        jft_rel = str(Path(jft_rel).parent / Path(name).name)
    jft_path = out / jft_rel
    cube_path.parent.mkdir(parents=True, exist_ok=True)
    jft_path.parent.mkdir(parents=True, exist_ok=True)
    cube_path.write_bytes(built.cube_bytes)
    jft_path.write_bytes(built.jft_bytes)
    return cube_path, jft_path


def _export_sd(jft: Path, cube_path, out: Path, stem: str, *,
               hash_name: bool = False,
               input_space: str = "rec709",
               input_gamma: str = "gamma24",
               color_matrix: str = "off",
               input_range: str = "unit",
               source_output: str = "srgb-g22",
               isp_output: str = "srgb-g22",
               source_input_space: str | None = None,
               source_color_matrix: str | None = None,
               package: str = "auto",
               no_chart: bool = False,
               fit_input_range: str | None = None) -> None:
    """Re-export an already written JFT through the shared package builder."""
    data = jft.read_bytes()
    parsed = jft_codec.decode(data)
    raw_cube = Path(cube_path).read_bytes()
    try:
        built = exporting.build_package(
            parsed["payload"], stem=stem, source_cube=cube_io.Cube.parse(
                raw_cube, path=str(cube_path)), raw_cube=raw_cube,
            input_space=input_space, input_gamma=input_gamma,
            color_matrix=color_matrix, input_range=input_range,
            source_input_space=source_input_space,
            source_color_matrix=source_color_matrix,
            source_output=source_output, isp_output=isp_output,
            include_chart=not no_chart, package=package,
            fit_input_range=fit_input_range,
            amount=parsed["key"][3], jfit_version=parsed["jfit_version"],
            axis=parsed["axis"], hash_name=hash_name, require_score=True)
    except exporting.ExportRejected as exc:
        raise ValueError(exc.message) from None
    cube_out, jft_out = _write_package(built, out)
    print(f"package     {built.package} "
          f"(binding_equivalent={built.delivery.binding_equivalent})")
    print(f"cube        {cube_out}")
    print(f"JFT         {jft_out}")
    issues = jft_codec.fp_l_issues(parsed["hw"])
    if issues:
        print("  fp L issues: " + "; ".join(issues), file=sys.stderr)
    check = _import_check(built.jft_bytes)
    if not check.get("accepted"):
        raise ValueError(f"import_jft.py rejected the file: {check.get('error', 'rejected')}")
    print(f"import      accepted ({check['format']})")


def cmd_verify(args) -> int:
    data = Path(args.jft).read_bytes()
    parsed = jft_codec.decode(data)
    issues = jft_codec.fp_l_issues(parsed["hw"])
    print(f"{args.jft}: JFT1 v{parsed['version']}, JFIT v{parsed['jfit_version']}, "
          f"axis {parsed['axis']}, {len(data)} bytes")
    print(f"  payload checksum ok, chart {'present' if parsed['chart'] else 'absent'}")
    if issues:
        for issue in issues:
            print(f"  [fp L] {issue}")
    else:
        print("  fp L 3.02 acceptance: pass")
    if args.against:
        cube = _load_cube(Path(args.against))
        hdr_matrix = parsed["key"][4]
        default_cm = jft_codec.MATRICES[hdr_matrix] if hdr_matrix in (0, 1) else "standard"
        cm = args.color_matrix or default_cm
        ev = evaluation.evaluate_export(
            parsed["payload"], evaluation.EvaluationSource.from_cube(cube),
            transform=evaluation.Transform(
                args.input_space or sampler.default_input_space(cube), cm,
                args.source_output or sampler.default_source_output(cube)[0],
                args.isp_output or colorspace.DEFAULT_OUTPUT),
            include_chart=False)
        proto, val = ev.protocol, ev.validation
        print(f"  protocol ΔE76 mean {proto['de76_mean']:.4f} p95 {proto['de76_p95']:.4f} "
              f"max {proto['de76_max']:.4f} match {proto['match']}% (native 72)")
        print(f"  validation ΔE00 mean {val['de00_mean']:.4f} p95 {val['de00_p95']:.4f} "
              f"p99 {val['de00_p99']:.4f} max {val['de00_max']:.4f}")
    return 1 if issues else 0


def cmd_compare(args) -> int:
    a = jft_codec.decode(Path(args.a).read_bytes())
    b = jft_codec.decode(Path(args.b).read_bytes())
    set_ = sampler.samples("chart+dense")
    la = isp_numpy.packed_lab(a["payload"], set_.xs)
    lb = isp_numpy.packed_lab(b["payload"], set_.xs)
    de = deltae.delta_e2000(la, lb)
    print(f"{args.a} vs {args.b}: ΔE00 mean {de.mean():.4f} p95 "
          f"{np.percentile(de, 95):.4f} max {de.max():.4f}  ({len(set_)} samples)")
    return 0


def _write_hardware_preset(parsed, args, out: Path, reason: str) -> Path:
    """The explicit no-source export: a hardware-parameter preset, never a scored JFT."""
    hw = parsed["hw"]
    preset = dict(format="sigma-isp-hardware-preset-v1",
                  scoring="unscored",
                  warning=("no reference LUT is attached, so no accuracy score exists; this "
                           "preset contains hardware tables only and the camera's own match "
                           "display is not evidence"),
                  reason=reason,
                  config=dict(source_output=args.source_output or colorspace.DEFAULT_OUTPUT,
                              isp_output=args.isp_output or colorspace.DEFAULT_OUTPUT,
                              input_space=args.input_space, input_gamma=args.input_gamma,
                              color_matrix=args.color_matrix, input_range=args.input_range),
                  shift=int(hw["shift"]), m2=[int(v) for v in hw["m2"]],
                  m1=[int(v) for v in hw["m1"]], ycmat=[int(v) for v in hw["ycmat"]],
                  ceq=[[int(v) for v in plane] for plane in hw["ceq"]],
                  ygam=[int(v) for v in hw["ygam"]],
                  tone_base64=base64.b64encode(
                      np.asarray(hw["tone"], "<u2").tobytes()).decode("ascii"),
                  knee=None if not hw.get("knee") else [int(v) for v in hw["knee"]],
                  fp_l_issues=jft_codec.fp_l_issues(hw))
    out.mkdir(parents=True, exist_ok=True)
    name = Path(args.name).name if args.name else f"{Path(args.jft).stem}.hw.json"
    path = out / name
    path.write_text(json.dumps(preset, indent=2) + "\n")
    return path


def cmd_export_sd(args) -> int:
    data = Path(args.jft).read_bytes()
    parsed = jft_codec.decode(data)
    issues = jft_codec.fp_l_issues(parsed["hw"])
    if issues and not args.force:
        for issue in issues:
            print(f"  [fp L] {issue}", file=sys.stderr)
        print("refusing to export (use --force to override)", file=sys.stderr)
        return 1
    out = Path(args.out)

    # Legacy SHA-256 naming without a source: the file is copied verbatim.  Its
    # header statistics still belong to whatever source produced it, so nothing
    # is re-labelled and no new score is invented.
    if args.hash_name and not args.cube:
        name = Path(args.name) if args.name else Path(
            jft_codec.sd_path(parsed["key"][0].hex() + "0" * 48)).name
        target = out / "fpSup" / "LUTDATA"
        target.mkdir(parents=True, exist_ok=True)
        (target / name).write_bytes(data)
        print(f"JFT         {target / name} (copied unchanged; header score not re-evaluated)")
        return 0

    if not args.cube:
        if not args.hardware_params:
            print("refusing a scored export without a source .cube: the JFT header "
                  "would keep or invent statistics for an unknown target.\n"
                  "pass --cube to re-score, or --hardware-params for a labelled "
                  "unscored hardware preset.", file=sys.stderr)
            return 1
        path = _write_hardware_preset(parsed, args, out,
                                      reason="no source cube supplied to the re-export")
        print(f"preset      {path} (unscored hardware parameters; no JFT written)")
        return 0

    raw_cube = Path(args.cube).read_bytes()
    cube = cube_io.Cube.parse(raw_cube, path=str(args.cube))
    if args.hash_name:
        legacy = parsed["key"][0].hex()[:16]
        if legacy != cube.source_sha256[:16]:
            print(f"note        source changed ({legacy} -> {cube.source_sha256[:16]}); "
                  "statistics and identity were recomputed", file=sys.stderr)

    # The declared definition wins over the source file's defaults: the same
    # resolved values the API and the fit path use.  ``--input-space`` is the
    # camera enum label; ``--source-input-space`` is the Studio transform.
    eval_space = args.source_input_space
    if eval_space:
        try:
            colorspace.resolve_space(eval_space)
        except ValueError:
            print(f"error: unknown Studio input space {eval_space!r}", file=sys.stderr)
            return 1
    if args.color_matrix not in (None, "standard", "off"):
        print("error: --color-matrix must be standard or off", file=sys.stderr)
        return 1
    eval_matrix = args.source_color_matrix or (
        args.color_matrix if args.color_matrix in ("standard", "off") else None)

    try:
        built = exporting.build_package(
            parsed["payload"], stem=Path(args.cube).stem, source_cube=cube,
            raw_cube=raw_cube, input_space=args.input_space,
            input_gamma=args.input_gamma, color_matrix=args.color_matrix or "off",
            input_range=args.input_range,
            source_input_space=eval_space, source_color_matrix=eval_matrix,
            source_output=args.source_output, isp_output=args.isp_output,
            include_chart=not args.no_chart, package=args.package,
            fit_input_range=args.fit_input_range,
            amount=parsed["key"][3], jfit_version=parsed["jfit_version"],
            axis=parsed["axis"], hash_name=args.hash_name, require_score=True)
    except exporting.ExportRejected as exc:
        if exc.status == 409:
            print(f"refusing camera package: {exc.message}\n"
                  "The Studio package (--package studio) carries the same scored JFT and a "
                  "Studio cube, without a camera auto-rebuild claim.", file=sys.stderr)
        else:
            print(f"error: {exc.message}", file=sys.stderr)
        return 1
    cube_out, jft_out = _write_package(built, out, name=args.name)
    p = built.delivery.delivered.protocol
    print(f"package     {built.package} "
          f"(binding_equivalent={built.delivery.binding_equivalent})")
    if built.refusal:
        print(f"note        {built.refusal}", file=sys.stderr)
    print(f"cube        {cube_out}")
    print(f"JFT         {jft_out}")
    print(f"re-scored   ΔE76 {p['de76_mean']:.2f} / {p['de76_p95']:.2f} / {p['de76_max']:.2f} "
          f"match {p['match']}% (target {cube.source_sha256[:8]}, "
          f"{built.delivery.delivered_output} -> {args.isp_output or colorspace.DEFAULT_OUTPUT})")
    check = _import_check(built.jft_bytes)
    if not check.get("accepted"):
        print(f"error: import_jft.py rejected the file: {check.get('error', 'rejected')}",
              file=sys.stderr)
        return 1
    print(f"import      accepted ({check['format']})")
    return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="sigma-isp", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("inspect", help="parse a .cube and report what is odd about it")
    p.add_argument("cube", type=Path)
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=cmd_inspect)

    p = sub.add_parser("fit", help="fit a .cube to a camera .JFT")
    p.add_argument("cube", type=Path)
    p.add_argument("-o", "--out", required=True, type=Path)
    p.add_argument("--input-space", help="cube input encoding (default: FPSUP tags, else camera-linear)")
    p.add_argument("--color-matrix", choices=("standard", "off"), default="standard",
                   help="camera color matrix assumed by the cube (default: standard)")
    p.add_argument("--samples", default="chart+dense")
    p.add_argument("--source-output", default=None,
                   help="source LUT output encoding (srgb-g22 | rec709-gamma24 | srgb)")
    p.add_argument("--isp-output", default=None,
                   help="fit output encoding (default srgb-g22)")
    p.add_argument("--input-range", choices=("unit", "fp"), default="unit",
                   help="camera FPSUP_INPUT_RANGE reading of the cube (default unit)")
    p.add_argument("--profile", choices=("legacy", "balanced", "adaptive"), default="legacy",
                   help="sampling profile (legacy baseline / balanced multi-distribution / adaptive images)")
    p.add_argument("--seed", type=int, default=None, help="sample-set seed (default 302)")
    p.add_argument("--sample", "--sample-image", dest="sample_image", action="append",
                   default=[], help="image for --profile adaptive; repeatable")
    p.add_argument("--objective", choices=("v1", "v2"), default=None,
                   help="loss version; auto by profile when omitted "
                        "(legacy v1, balanced/adaptive v2)")
    p.add_argument("--adam", type=int, default=200)
    p.add_argument("--lbfgs", type=int, default=60)
    p.add_argument("--report", action="store_true", help="write report.html + report.json")
    p.add_argument("--png", action="store_true", help="also write the chart PNG (needs Pillow)")
    p.add_argument("--export-sd", type=Path, help="also lay out the SD/Studio package")
    p.add_argument("--package", choices=("auto", "camera", "studio"), default="auto")
    p.add_argument("--hash-name", action="store_true", help="use legacy SHA-256 cache name instead of CAM1 camera identity")
    p.add_argument("--force", action="store_true")
    p.add_argument("--color", type=int, default=3, help="companion DNG color space index")
    p.add_argument("--gamma", type=int, default=2, help="companion DNG gamma index")
    p.add_argument("--amount", type=int, default=100)
    p.add_argument("--matrix", type=int, default=None, help="override JFT header matrix index")
    p.add_argument("--no-chart", action="store_true", help="omit the JFC1 preview block")
    p.set_defaults(func=cmd_fit)

    p = sub.add_parser("verify", help="validate a .JFT and optionally re-measure it")
    p.add_argument("jft", type=Path)
    p.add_argument("--against", type=Path, help="the .cube it should reproduce")
    p.add_argument("--input-space")
    p.add_argument("--color-matrix", choices=("standard", "off"))
    p.add_argument("--source-output", default=None)
    p.add_argument("--isp-output", default=None)
    p.set_defaults(func=cmd_verify)

    p = sub.add_parser("compare", help="ΔE00 between two .JFT renders")
    p.add_argument("a", type=Path)
    p.add_argument("b", type=Path)
    p.set_defaults(func=cmd_compare)

    p = sub.add_parser("export-sd", help="write the fpSup/LUTDATA card layout")
    p.add_argument("jft", type=Path)
    p.add_argument("--cube", type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--name")
    p.add_argument("--hash-name", action="store_true", help="use legacy SHA-256 cache name instead of CAM1 camera identity")
    p.add_argument("--input-space", default="rec709", help="FPSUP_INPUT_COLOR_SPACE fallback when cube lacks tags")
    p.add_argument("--input-gamma", default="gamma24", help="FPSUP_INPUT_GAMMA fallback when cube lacks tags")
    p.add_argument("--color-matrix", default=None, help="FPSUP_COLOR_MATRIX fallback when cube lacks tags")
    p.add_argument("--source-input-space", default=None,
                   help="Studio input transform of the fit (e.g. rec709-gamma24); "
                        "default: the cube's FPSUP tags, else camera-linear")
    p.add_argument("--source-color-matrix", choices=("standard", "off"), default=None,
                   help="Studio camera matrix of the fit; default: the cube's declaration")
    p.add_argument("--fit-input-range", choices=("unit", "fp"), default=None,
                   help="the range the reference fit used; fp remapping is then trusted "
                        "(default: unknown, so a remapped delivery is not camera-valid)")
    p.add_argument("--input-range", default="unit", help="FPSUP_INPUT_RANGE fallback when cube lacks tags")
    p.add_argument("--source-output", default=None)
    p.add_argument("--isp-output", default=None)
    p.add_argument("--package", choices=("auto", "camera", "studio"), default="auto",
                   help="camera auto-rebuild package only when equivalent, otherwise studio")
    p.add_argument("--hardware-params", action="store_true",
                   help="explicit unscored export: hardware-parameter JSON, no JFT")
    p.add_argument("--no-chart", action="store_true")
    p.add_argument("--force", action="store_true")
    p.set_defaults(func=cmd_export_sd)

    args = parser.parse_args(argv)
    try:
        return args.func(args)
    except (OSError, ValueError, KeyError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
