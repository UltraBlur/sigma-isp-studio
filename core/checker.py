"""The camera's own Q20 ColorChecker sample set (``checker_q20.bin``).

Upstream evidence:

* ``fpSup/fpSup/lut/build_sup.py`` — ``checker_q20()`` returns the file bytes
  and documents the layout: the ColorChecker 24 at -1 / 0 / +1 EV as camera RGB
  in Q20 int32 (72 x 3), then the grey axis (168 x 3).
* ``fpSup/fpSup/lut/native/conv.c`` — ``conv_chart``/``conv_score_chk`` read
  the first 72 rows (``CONV_CHK``) and score the chain against them; the JFC1
  block shows the middle 24 (0 EV).
* ``fpSup/fpSup/lut/jft.py`` — ``chart_values(target(chk[24:48]), fit[24:48],
  stats[0])``.

These are *camera RGB* samples, not sRGB codes decoded from a ColorChecker
table: the values were produced by the upstream research tree and quantised to
Q20.  Substituting the classic sRGB chart changes the target by up to ~0.135
per channel (the fitter's old 24-patch set), which is why this module refuses to
fall back to anything when the file is missing or its digest changed.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass

import numpy as np

from . import paths

#: sha256 of fpSup/fpSup/lut/checker_q20.bin at the pinned revision (2880 bytes)
CHECKER_Q20_SHA256 = "18f666aaf96b969669f3072572673fc1863895fcfe9448dd1d6d02a3573b283b"
CHECKER_Q20_BYTES = 2880
CHECKER_ROWS = 240
CHART_ROWS = 72
CHART_PREVIEW = (24, 48)          # 0 EV, the JFC1 block
EV_GROUPS = ((-1.0, 0, 24), (0.0, 24, 48), (1.0, 48, 72))

Q20 = 1 << 20


@dataclass(frozen=True)
class CheckerSet:
    """The native chart + grey axis, in camera RGB (white = 1.0)."""

    chart: np.ndarray              # (72, 3) camera RGB, -1 / 0 / +1 EV
    grey: np.ndarray               # (168, 3) camera RGB grey axis / dyed samples
    sha256: str
    source: str

    @property
    def preview(self) -> np.ndarray:
        """The 0 EV 24 patches shown in the camera's JFC1 block."""
        return self.chart[CHART_PREVIEW[0]:CHART_PREVIEW[1]]

    def ev_group(self, index: int) -> str:
        for ev, start, stop in EV_GROUPS:
            if start <= index < stop:
                return "chart-ev0" if ev == 0 else f"chart-ev{ev:+.0f}"
        return "chart"


def _path():
    return paths.CHECKER_Q20


def load() -> CheckerSet:
    """Read and verify ``checker_q20.bin``.  Raises instead of substituting a chart."""
    path = _path()
    if not path.is_file():
        raise FileNotFoundError(
            f"native Q20 checker missing: {path} (the fitter's protocol chart cannot be "
            "reconstructed from a normal ColorChecker; restore the reference checkout)")
    data = path.read_bytes()
    if len(data) != CHECKER_Q20_BYTES:
        raise ValueError(f"{path} is {len(data)} bytes, expected {CHECKER_Q20_BYTES}")
    digest = hashlib.sha256(data).hexdigest()
    if digest != CHECKER_Q20_SHA256:
        raise ValueError(f"{path} changed: sha256 {digest} != pinned {CHECKER_Q20_SHA256}")
    q = np.frombuffer(data, dtype="<i4").reshape(CHECKER_ROWS, 3).astype(np.float64) / Q20
    chart = q[:CHART_ROWS].copy()
    grey = q[CHART_ROWS:].copy()
    # integrity of the documented first block (unit test pins this exactly)
    if not np.allclose(chart[24], (0.15204811, 0.08753967, 0.06311989), atol=5e-9):
        raise ValueError("checker_q20.bin 0 EV block does not match the documented sample")
    return CheckerSet(chart=chart, grey=grey, sha256=digest, source=str(path))


def chart() -> np.ndarray:
    return load().chart


def preview() -> np.ndarray:
    return load().preview
