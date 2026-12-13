"""Acceptance D — sampling must not upcast the whole RAW to float64."""

import subprocess
import sys
import textwrap
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_decimate_selects_before_float64_conversion():
    code = textwrap.dedent(
        """
        import resource, numpy as np
        from server.app import _decimate_to_float64
        a = np.random.default_rng(0).random((4000, 4000, 3), dtype=np.float32)
        base = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        out = _decimate_to_float64(a, 262144)
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        delta_mb = (peak - base) / (1024 * 1024)
        assert out.dtype == np.float64 and out.shape == (262144, 3)
        # the old code made a 1.5 GiB float64 copy of the whole frame
        assert delta_mb < 220, delta_mb
        print(round(delta_mb, 1))
        """
    )
    res = subprocess.run([sys.executable, "-c", code], cwd=str(ROOT),
                         capture_output=True, text=True)
    assert res.returncode == 0, res.stderr
