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
import json
import shutil
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core import colorspace, cube_io, deltae, isp_numpy, isp_params as K, jft_codec  # noqa: E402
from fitter import diagnostics, optimizer, sampler  # noqa: E402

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


def _fpsup_defaults_for_input_space(space_name: str | None) -> tuple[str, str]:
    if not space_name:
        return ("rec709", "gamma24")
    if "/" in space_name:
        fpsup_space, fpsup_gamma = space_name.split("/", 1)
        try:
            jft_codec.map_camera_enums(fpsup_space, fpsup_gamma)
            return (fpsup_space, jft_codec.LEGACY_GAMMAS.get(fpsup_gamma, fpsup_gamma))
        except ValueError:
            pass
    try:
        return _SPACE_TO_FPSUP.get(colorspace.resolve_space(space_name), ("rec709", "gamma24"))
    except ValueError:
        return ("rec709", "gamma24")


def _load_cube(path: Path) -> cube_io.Cube:
    return cube_io.Cube.read(path)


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

    result = optimizer.fit(cube, input_space=args.input_space,
                           color_matrix=args.color_matrix,
                           kind=args.samples,
                           adam=args.adam, lbfgs=args.lbfgs, log=print)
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
    # the JFC1 block: the camera shows this chart in its manager, so ship it
    chart = None if args.no_chart else diagnostics.chart_block(result)
    data = jft_codec.encode(result.payload, key,
                            stats=(result.stats.de00_mean, result.stats.de00_p95,
                                   result.stats.de00_max), chart=chart)
    jft.write_bytes(data)

    if args.report:
        report = diagnostics.report(result, out / "report.html", write_png=args.png)
        print(f"report      {report}")
    (out / "fit.json").write_text(json.dumps(result.receipt(), indent=2) + "\n")
    print(f"wrote       {jft}  ({len(data)} bytes)")

    if args.export_sd:
        in_space, in_gamma = _fpsup_defaults_for_input_space(args.input_space)
        _export_sd(jft, args.cube, Path(args.export_sd), stem,
                   hash_name=args.hash_name, input_space=in_space, input_gamma=in_gamma,
                   color_matrix=args.color_matrix)
    return 0


def _export_sd(jft: Path, cube_path, out: Path, stem: str, *,
               hash_name: bool = False,
               input_space: str = "rec709",
               input_gamma: str = "gamma24",
               color_matrix: str = "off",
               input_range: str = "unit") -> None:
    data = jft.read_bytes()
    parsed = jft_codec.decode(data)
    lutdir = out / "fpSup" / "LUT"
    datadir = out / "fpSup" / "LUTDATA"
    lutdir.mkdir(parents=True, exist_ok=True)
    datadir.mkdir(parents=True, exist_ok=True)
    cube_filename = f"{stem}.cube"
    if hash_name:
        cube = _load_cube(Path(cube_path))
        cache = datadir / Path(jft_codec.sd_path(cube.source_sha256)).name
        shutil.copyfile(cube_path, lutdir / cube_filename)
        cache.write_bytes(data)
    else:
        raw_cube = Path(cube_path).read_bytes()
        final_cube_bytes, cam_meta = cube_io.ensure_fpsup_comments(
            raw_cube,
            title=stem,
            input_space=input_space,
            input_gamma=input_gamma,
            color_matrix=color_matrix,
            input_range=input_range,
        )
        cam_sha = jft_codec.camera_identity(cube_filename, len(final_cube_bytes))
        key = jft_codec.camera_jft_key(
            cube_filename,
            len(final_cube_bytes),
            color=cam_meta["color"],
            gamma=cam_meta["gamma"],
            amount=parsed["key"][3],
            matrix=cam_meta["matrix"],
        )
        sd_data = jft_codec.encode(
            parsed["payload"],
            key,
            stats=parsed["stats"],
            jfit_version=parsed["jfit_version"],
            axis=parsed["axis"],
            chart=parsed["chart"],
        )
        (lutdir / cube_filename).write_bytes(final_cube_bytes)
        cache = out / jft_codec.sd_path(cam_sha.hex(), fp=cam_meta["is_fp_range"])
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_bytes(sd_data)
    print(f"SD layout   {lutdir / cube_filename}")
    print(f"            {cache}")
    issues = jft_codec.fp_l_issues(parsed["hw"])
    if issues:
        print("  fp L issues: " + "; ".join(issues), file=sys.stderr)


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
        set_ = sampler.samples("chart+dense")
        hdr_matrix = parsed["key"][4]
        default_cm = jft_codec.MATRICES[hdr_matrix] if hdr_matrix in (0, 1) else "standard"
        cm = args.color_matrix or default_cm
        want = sampler.target_lab(
            cube,
            set_.xs,
            args.input_space or sampler.default_input_space(cube),
            color_matrix=cm,
        )
        got = isp_numpy.packed_lab(parsed["payload"], set_.xs)
        de = deltae.delta_e2000(got, want)
        print(f"  vs {args.against}: ΔE00 mean {de.mean():.4f} p95 "
              f"{np.percentile(de, 95):.4f} max {de.max():.4f}")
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
    datadir = out / "fpSup" / "LUTDATA"
    datadir.mkdir(parents=True, exist_ok=True)
    if args.hash_name:
        name = Path(args.name) if args.name else Path(jft_codec.sd_path(parsed["key"][0].hex() + "0" * 48)).name
        (datadir / name).write_bytes(data)
        if args.cube:
            lutdir = out / "fpSup" / "LUT"
            lutdir.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(args.cube, lutdir / Path(args.cube).name)
            print(f"cube        {lutdir / Path(args.cube).name}")
        print(f"JFT         {datadir / name}")
        return 0

    if args.cube:
        raw_cube = Path(args.cube).read_bytes()
        raw_name = Path(args.cube).name
        cube_filename = raw_name if raw_name.lower().endswith(".cube") else f"{Path(args.cube).stem}.cube"
    else:
        raw_cube = None
        stem = Path(args.jft).stem or "studio"
        cube_filename = f"{stem}.cube"

    final_cube_bytes, cam_meta = cube_io.ensure_fpsup_comments(
        raw_cube,
        title=Path(cube_filename).stem,
        input_space=args.input_space,
        input_gamma=args.input_gamma,
        color_matrix=args.color_matrix,
        input_range=args.input_range,
    )
    cam_sha = jft_codec.camera_identity(cube_filename, len(final_cube_bytes))
    key = jft_codec.camera_jft_key(
        cube_filename,
        len(final_cube_bytes),
        color=cam_meta["color"],
        gamma=cam_meta["gamma"],
        amount=parsed["key"][3],
        matrix=cam_meta["matrix"],
    )
    sd_data = jft_codec.encode(
        parsed["payload"],
        key,
        stats=parsed["stats"],
        jfit_version=parsed["jfit_version"],
        axis=parsed["axis"],
        chart=parsed["chart"],
    )
    lutdir = out / "fpSup" / "LUT"
    lutdir.mkdir(parents=True, exist_ok=True)
    (lutdir / cube_filename).write_bytes(final_cube_bytes)
    cache = (datadir / Path(args.name).name) if args.name else (
        out / jft_codec.sd_path(cam_sha.hex(), fp=cam_meta["is_fp_range"])
    )
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_bytes(sd_data)
    print(f"cube        {lutdir / cube_filename}")
    print(f"JFT         {cache}")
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
    p.add_argument("--adam", type=int, default=200)
    p.add_argument("--lbfgs", type=int, default=60)
    p.add_argument("--report", action="store_true", help="write report.html + report.json")
    p.add_argument("--png", action="store_true", help="also write the chart PNG (needs Pillow)")
    p.add_argument("--export-sd", type=Path, help="also lay out fpSup/LUT + LUTDATA")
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
    p.add_argument("--color-matrix", default="off", help="FPSUP_COLOR_MATRIX fallback when cube lacks tags")
    p.add_argument("--input-range", default="unit", help="FPSUP_INPUT_RANGE fallback when cube lacks tags")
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
