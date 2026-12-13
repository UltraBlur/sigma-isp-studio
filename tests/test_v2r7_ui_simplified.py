"""Round-7 UI simplification — one fitting method, advanced panels folded.

The page no longer offers the legacy/v1/seed choices: every fit is the current
method (balanced sampler + v2 objective + seed 302).  The hardware pipeline
(Matrix / Curves / YCMAT / CKNEE / CEQ / YGAM), the stock Color-Mode library and
the RAW decoder switches stay in the DOM but are hidden behind the header's
``高级`` toggle, so nothing was removed from the product.
"""

import re

from core import paths

HTML = (paths.STUDIO / "web" / "index.html").read_text()
JS = (paths.STUDIO / "web" / "app.js").read_text()
CSS = (paths.STUDIO / "web" / "style.css").read_text()


def test_the_fit_method_is_fixed_to_the_current_one():
    for gone in ('id="fitProfile"', 'id="fitSeed"', 'id="fitObjective"'):
        assert gone not in HTML, f"{gone} should not be a page option"
    assert 'const FIT_PROFILE = "balanced"' in JS
    assert 'const FIT_OBJECTIVE = "v2"' in JS
    assert "const FIT_SEED = 302" in JS
    # the request itself carries the fixed method
    assert "profile: FIT_PROFILE" in JS
    assert "objective_version: FIT_OBJECTIVE" in JS
    assert "seed: FIT_SEED" in JS
    # no stale lookups of the deleted controls
    assert not re.search(r'el\("fit(Profile|Seed|Objective)"\)', JS)
    # and the page explains what it now runs
    assert "balanced + v2" in HTML


def test_advanced_panels_are_folded_not_deleted():
    assert 'id="toggleAdvancedBtn"' in HTML
    assert 'data-group="fit"' in HTML
    # every hardware tab and its panel still exists in the DOM
    for tab in ("matrix", "curves", "ycmat", "cknee", "ceq", "ygam"):
        assert f'data-tab="{tab}"' in HTML
        assert f'id="panel-{tab}"' in HTML
    # folded by default, with the stage taking the freed width
    assert "body:not(.advanced-on) #panels { display: none; }" in CSS
    assert "grid-template-columns: 288px 1fr;" in CSS
    assert "body:not(.advanced-on) .advanced-only" in CSS
    # the compat/decoder switches are marked advanced, not removed
    assert 'class="sub-card advanced-only" id="stockModesCard"' in HTML
    assert "raw-decode advanced-only" in HTML
    for control in ("rawWbMode", "rawHighlightMode", "rawDecodeMode",
                    "rawExposureMode", "stockModeSelect"):
        assert f'id="{control}"' in HTML


def test_advanced_toggle_is_wired_and_remembered():
    assert "function setAdvancedVisible" in JS
    assert "function initAdvancedControls" in JS
    assert 'document.body.classList.toggle("advanced-on"' in JS
    assert 'localStorage.setItem("sigma.advanced"' in JS
    assert 'localStorage.getItem("sigma.advanced"' in JS
    assert 'el("toggleAdvancedBtn").addEventListener("click"' in JS
    # called from the boot sequence
    assert "initAdvancedControls();" in JS
