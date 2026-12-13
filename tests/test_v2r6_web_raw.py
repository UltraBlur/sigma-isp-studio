"""Round-6 — the "常驻 DNG" load must not throw a ReferenceError in the raw panel.

The failure was `decodeMode is not defined`: `setRawDecodeVisible` was called
with five arguments (``isDng, wb_mode, highlight_mode, raw_mode,
exposure_mode``) but only declared three, and read the last two as free
variables.  The exception aborted the handler *after* the server had decoded
the DNG, so the image never appeared.
"""

import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest

from core import paths

APP_JS = paths.STUDIO / "web" / "app.js"


def _function_source(name: str) -> str:
    text = APP_JS.read_text()
    start = text.index(f"function {name}(")
    depth = 0
    i = text.index("{", start)
    body_start = i
    while i < len(text):
        if text[i] == "{":
            depth += 1
        elif text[i] == "}":
            depth -= 1
            if depth == 0:
                return text[start:i + 1]
        i += 1
    raise AssertionError(f"unbalanced braces in {name}")


def test_set_raw_decode_visible_declares_every_argument():
    src = _function_source("setRawDecodeVisible")
    head = src.split("{", 1)[0]
    assert "decodeMode" in head, "the 4th argument must be a declared parameter"
    assert "exposureMode" in head, "the 5th argument must be a declared parameter"
    # and the call sites really pass five values
    callers = re.findall(r"setRawDecodeVisible\(([^;]*?)\);", APP_JS.read_text(), re.S)
    five = [c for c in callers if c.count(",") >= 4]
    assert five, "expected call sites with isDng + 4 raw options"
    # the raw selects must follow the decoded sample
    assert 'rawDecodeMode' in src and 'rawExposureMode' in src


@pytest.mark.skipif(shutil.which("node") is None, reason="node is not installed")
def test_set_raw_decode_visible_runs_with_stubbed_dom():
    """Execute the real function with tiny DOM stubs: free variables would throw."""
    src = _function_source("setRawDecodeVisible")
    harness = f"""
const state = {{}};
const made = {{}};
function el(id) {{
  if (!made[id]) made[id] = {{ hidden: true, disabled: true, value: "" }};
  return made[id];
}}
{src}
setRawDecodeVisible(true, "camera", "clip", "native", "baseline");
const out = {{ state, dom: made }};
if (state.rawDecodeMode !== "native") throw new Error("rawDecodeMode not stored");
if (state.rawExposureMode !== "baseline") throw new Error("rawExposureMode not stored");
if (made.rawWbMode.value !== "camera") throw new Error("wb select not synced");
if (made.rawHighlightMode.value !== "clip") throw new Error("highlight select not synced");
if (made.rawDecodeMode && made.rawDecodeMode.value !== "native") throw new Error("decode select not synced");
if (made.rawExposureMode && made.rawExposureMode.value !== "baseline") throw new Error("exposure select not synced");
if (made.rawWbMode.disabled !== false) throw new Error("raw controls not enabled for a DNG");
setRawDecodeVisible(false);
if (made.rawWbMode.disabled !== true) throw new Error("raw controls not disabled for a non-DNG");
console.log("@@OK@@");
"""
    res = subprocess.run(["node", "-e", harness], capture_output=True, text=True)
    assert res.returncode == 0, res.stderr
    assert "@@OK@@" in res.stdout
