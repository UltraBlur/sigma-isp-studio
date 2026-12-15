"""Single source of truth for SIGMA ISP Studio's release version."""

from __future__ import annotations

from pathlib import Path

_VERSION_FILE = Path(__file__).resolve().parents[1] / "VERSION"
try:
    __version__ = _VERSION_FILE.read_text(encoding="utf-8").strip() or "1.0.0"
except OSError:
    __version__ = "1.0.0"

VERSION = __version__
