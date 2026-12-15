"""``python -m server [--host 127.0.0.1] [--port 8000]`` — start the studio."""

from __future__ import annotations

import argparse
import sys
from typing import Sequence

import uvicorn

from core import __version__, paths


def _warn_missing_reference_repos() -> None:
    missing: list[tuple[str, str, str, str]] = []
    if not paths.FPSUP.exists():
        missing.append(("fpSup", str(paths.FPSUP), "https://github.com/ijigen/fpSup", "FPSUP_DIR"))
    if not paths.FPLSUP.exists():
        missing.append(("fplsup", str(paths.FPLSUP), "https://github.com/kxms/fplsup", "FPLSUP_DIR"))
    if not missing:
        return
    print("Warning: missing read-only reference repository checkout(s):", file=sys.stderr)
    for name, expected, url, env_var in missing:
        print(
            f"  - {name} (not found at {expected}): "
            f"run `git clone {url}` alongside sigma-isp-studio or set {env_var}.",
            file=sys.stderr,
        )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--reload", action="store_true")
    args = parser.parse_args(argv)
    print(f"SIGMA ISP Studio v{__version__}")
    _warn_missing_reference_repos()
    uvicorn.run("server.app:app", host=args.host, port=args.port, reload=args.reload, log_level="info")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
