"""Workspace paths and the read-only reference repositories.

``fpSup/`` and ``fplsup/`` are inputs, never outputs: nothing in this project
writes to them.
"""

import os
from pathlib import Path

STUDIO = Path(__file__).resolve().parents[1]
WORKSPACE = STUDIO.parent


def _env_dir(var: str, default: Path) -> Path:
    val = os.environ.get(var, "").strip()
    return Path(val).expanduser().resolve() if val else default


FPSUP = _env_dir("FPSUP_DIR", WORKSPACE / "fpSup")     # upstream ijigen/fpSup checkout
FPLSUP = _env_dir("FPLSUP_DIR", WORKSPACE / "fplsup")  # kxms/fplsup (fp L 3.02 port)

JFIT_C = FPSUP / "fpSup/lut/native/jfit.c"
JFIT_HOST_C = FPSUP / "fpSup/lut/native/host/jfit_host.c"
JFT_PY = FPSUP / "fpSup/lut/jft.py"
CHECKER_Q20 = FPSUP / "fpSup/lut/checker_q20.bin"
CINEMADNG_PY = FPSUP / "fpSup/lut/cinemadng.py"
COLOR_PY = FPSUP / "fpSup/lut/color.py"
IMPORT_JFT_PY = FPLSUP / "lut/import_jft.py"
UPSTREAM_LVB_C = FPLSUP / "lut/upstream_lvb.c"

CACHE = STUDIO / ".cache"
TESTS = STUDIO / "tests"
ARTIFACTS = STUDIO / "artifacts"


def require(*paths: Path) -> None:
    """Fail loudly when a read-only reference input is missing."""
    missing = [str(path) for path in paths if not Path(path).exists()]
    if missing:
        raise FileNotFoundError(
            "Missing reference input(s): "
            + ", ".join(missing)
            + ". Ensure the read-only reference repositories are cloned alongside "
            "sigma-isp-studio (`git clone https://github.com/ijigen/fpSup` and "
            "`git clone https://github.com/kxms/fplsup`), or set FPSUP_DIR / FPLSUP_DIR."
        )
