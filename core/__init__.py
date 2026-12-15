"""SIGMA ISP Studio — bit-exact fp / fp L ISP simulation core.

The single source of truth for every constant and formula in this package is
``fpSup/fpSup/lut/native/jfit.c`` (the camera-verified chain) together with
``fpSup/fpSup/lut/jft.py`` (the payload layout) and ``fplsup/lut/import_jft.py``
(the fp L 3.02 acceptance rules).  Never introduce a number here that cannot be
pointed at one of those files.
"""

from .version import VERSION, __version__

__all__ = ["VERSION", "__version__"]
