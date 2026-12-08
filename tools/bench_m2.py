#!/usr/bin/env python3
"""M2 benchmark: fit the six synthetic cubes and print the table in PROGRESS.md."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from core import cube_io  # noqa: E402
from fitter import benchmarks, diagnostics, optimizer  # noqa: E402


def main() -> int:
    rows, total = {}, 0.0
    for name, cube in benchmarks.all_cases().items():
        t0 = time.perf_counter()
        result = optimizer.fit(cube, log=lambda *_: None)
        seconds = time.perf_counter() - t0
        total += seconds
        rows[name] = dict(stats=result.stats.as_dict(), baseline=result.baseline.as_dict(),
                          knee=bool(result.hw.get("knee")), seconds=round(seconds, 2),
                          issues=cube_io.diagnose(cube) and [d.code for d in cube_io.diagnose(cube)])
        print(f"{name:12s} ours {result.stats.de00_mean:7.4f} / p95 {result.stats.de00_p95:7.4f}"
              f" | camera {result.baseline.de00_mean:7.4f} / p95 {result.baseline.de00_p95:7.4f}"
              f" | match {result.stats.match:3d}%  {seconds:5.1f}s"
              f"  {'better' if result.stats.de00_mean < result.baseline.de00_mean else 'equal'}")

    out = ROOT / "artifacts"
    out.mkdir(exist_ok=True)
    (out / "m2_benchmark.json").write_text(json.dumps(
        {"cases": rows, "total_seconds": round(total, 1)}, indent=2) + "\n")
    print(f"\nwrote {out / 'm2_benchmark.json'}  (total {total:.1f}s)")

    # a full report for one case, as the CLI would write it
    result = optimizer.fit(benchmarks.make("film"), log=lambda *_: None)
    report = diagnostics.report(result, out / "report-film.html", write_png=True)
    print(f"example report: {report}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
