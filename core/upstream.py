"""Read-only access to the pinned upstream camera tools.

The Studio may *claim* that a companion ``.cube`` will work on the camera, but a
claim is only credible after the camera's own reader accepted the exact bytes
that will be written.  ``fpSup/fpSup/lut/cube.py`` and ``library.py`` are the
two parsers the camera ecosystem actually runs, so this module imports them
from the reference checkout (never copies them) and reports their verdict.

Nothing here writes to ``fpSup/``: the directory is added to ``sys.path`` only
for the duration of the import.
"""

from __future__ import annotations

import importlib
import sys

from . import paths

_MODULES: dict = {}


def _module(name: str):
    """Import one module from the reference checkout, once, without polluting path."""
    if name in _MODULES:
        return _MODULES[name]
    lut = str(paths.FPSUP / "fpSup" / "lut")
    added = lut not in sys.path
    if added:
        sys.path.insert(0, lut)
    try:
        module = importlib.import_module(name)
    finally:
        if added:
            sys.path.remove(lut)
    if not str(getattr(module, "__file__", "")).startswith(lut):
        raise ImportError(f"upstream module resolved outside {lut}: {module.__file__}")
    _MODULES[name] = module
    return module


def modules():
    """Import the upstream ``cube`` and ``library`` modules exactly as shipped."""
    return dict(cube=_module("cube"), library=_module("library"))


def fp_range():
    """The upstream ``fp_range`` policy (``head_word`` / ``fp`` / ``finish``)."""
    return _module("fp_range")


#: Studio curve -> cinemadng gamma key used by ``fp_range.NODE``
_FP_GAMMA = {
    "linear": "linear",
    "gamma24": "gamma24",
    "gamma26": "gamma26",
    "srgb": "srgb",
    "bt709": "rec709",
    "adobe-rgb": "adobe-rgb",
    "bmd-film": "blackmagic-film",
}


def fp_gamma_key(space: str | None) -> str | None:
    """The camera gamma key for a Studio input space, or ``None`` if unsupported."""
    if not space:
        return None
    from . import colorspace
    try:
        _gamut, curve = colorspace.resolve_space(space)
    except ValueError:
        return None
    return _FP_GAMMA.get(curve)


def read_cube(source: bytes):
    """Parse with the camera's own ``cube.Cube``; raises ``ValueError`` verbatim."""
    return _module("cube").Cube.parse(source)


def author_settings(cube) -> dict:
    """The camera's author contract for an already parsed upstream cube."""
    return _module("library").author_settings(cube)
