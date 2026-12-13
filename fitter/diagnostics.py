"""Self-contained HTML diagnostics for a fit.

The report is deliberately plain (no external assets): the 24-patch chart, the
ΔE00 distribution, the grey-axis drift, the saturation gain per hue sector and
a 24-sector error radar, all as inline SVG/CSS, so it can be archived with the
``.JFT`` it describes.
"""

from __future__ import annotations

import html
import json
from pathlib import Path

import numpy as np

from core import checker, colorspace, cube_io, deltae, isp_numpy, isp_params as K, jft_codec
from . import evaluation, sampler

PATCH_NAMES = ["dark skin", "light skin", "blue sky", "foliage", "blue flower", "bluish green",
               "orange", "purplish blue", "moderate red", "purple", "yellow green", "orange yellow",
               "blue", "green", "red", "yellow", "magenta", "cyan", "white 9.5", "neutral 8",
               "neutral 6.5", "neutral 5", "neutral 3.5", "black 2"]


# ------------------------------------------------------------------ helpers
def lab_to_srgb(lab: np.ndarray) -> np.ndarray:
    """Lab (D65) -> sRGB codes 0..1, clipped, for display only."""
    lab = np.asarray(lab, np.float64)
    fy = (lab[..., 0] + 16.0) / 116.0
    fx = fy + lab[..., 1] / 500.0
    fz = fy - lab[..., 2] / 200.0
    xyz = np.stack([np.where(fx ** 3 > 0.008856, fx ** 3, (fx - 16.0 / 116.0) / 7.787),
                    np.where(lab[..., 0] > 8.0, ((lab[..., 0] + 16.0) / 116.0) ** 3, lab[..., 0] / 903.3),
                    np.where(fz ** 3 > 0.008856, fz ** 3, (fz - 16.0 / 116.0) / 7.787)],
                   axis=-1) * colorspace._upstream().xyz_white((0.3127, 0.3290))
    return np.clip(colorspace.from_xyz(xyz, "srgb"), 0.0, 1.0)


def _hex(rgb) -> str:
    r, g, b = (int(round(float(c) * 255)) for c in rgb)
    return f"#{r:02x}{g:02x}{b:02x}"


def _svg_histogram(values: np.ndarray, bins: int = 24, width: int = 520, height: int = 140) -> str:
    values = np.asarray(values, np.float64)
    hi = max(float(values.max()), 1e-6)
    counts, edges = np.histogram(values, bins=bins, range=(0.0, hi))
    counts = counts.astype(float)
    top = max(counts.max(), 1.0)
    bar = width / bins
    bars = []
    for i, c in enumerate(counts):
        h = (c / top) * (height - 24)
        x = i * bar
        bars.append(f'<rect x="{x + 1:.1f}" y="{height - 18 - h:.1f}" width="{bar - 2:.1f}" '
                    f'height="{h:.1f}" fill="#4a7ec8"><title>'
                    f'{edges[i]:.2f}–{edges[i + 1]:.2f}: {int(c)}</title></rect>')
    ticks = "".join(f'<text x="{i * bar:.1f}" y="{height - 4}" font-size="9" fill="#666">'
                    f'{edges[i]:.2f}</text>' for i in range(0, bins + 1, max(1, bins // 6)))
    return (f'<svg viewBox="0 0 {width} {height}" class="hist" role="img" '
            f'aria-label="ΔE00 histogram">{"".join(bars)}{ticks}</svg>')


def _svg_radar(sector_de: np.ndarray, width: int = 320, height: int = 320) -> str:
    """24-sector error radar; radius is ΔE00 scaled to the maximum sector error."""
    cx, cy, r = width / 2, height / 2, min(width, height) / 2 - 28
    top = max(float(np.max(sector_de)), 1e-6)
    pts = []
    for i, v in enumerate(sector_de):
        ang = np.radians(i * 15 - 90)
        rr = r * (v / top)
        pts.append(f"{cx + rr * np.cos(ang):.1f},{cy + rr * np.sin(ang):.1f}")
    rings = "".join(
        f'<circle cx="{cx}" cy="{cy}" r="{r * f:.1f}" fill="none" stroke="#ddd"/>' for f in (0.25, 0.5, 0.75, 1.0))
    spokes = "".join(
        f'<line x1="{cx}" y1="{cy}" x2="{cx + r * np.cos(np.radians(i * 15 - 90)):.1f}" '
        f'y2="{cy + r * np.sin(np.radians(i * 15 - 90)):.1f}" stroke="#eee"/>' for i in range(24))
    labels = "".join(
        f'<text x="{cx + (r + 12) * np.cos(np.radians(i * 15 - 90)):.1f}" '
        f'y="{cy + (r + 12) * np.sin(np.radians(i * 15 - 90)):.1f}" font-size="9" '
        f'text-anchor="middle" fill="#666">{i * 15}</text>' for i in range(0, 24, 3))
    return (f'<svg viewBox="0 0 {width} {height}" class="radar" role="img" '
            f'aria-label="ΔE00 by hue sector">{rings}{spokes}'
            f'<polygon points="{" ".join(pts)}" fill="rgba(74,126,200,.28)" stroke="#4a7ec8" '
            f'stroke-width="1.5"/>{labels}</svg>'
            f'<p class="muted">radius 0–{top:.2f} ΔE00; the 24 samples are the hue ring</p>')


# ------------------------------------------------------------------ analysis
def analyse(result) -> dict:
    cube = result.cube
    cm = getattr(result, "color_matrix", "off")
    # native Q20 chart, 0 EV group (the 24 names below are the JFC1 preview order)
    src = getattr(result, "source_output", colorspace.DEFAULT_OUTPUT)
    isp = getattr(result, "isp_output", colorspace.DEFAULT_OUTPUT)
    patches = checker.preview()
    render = sampler.render_target(cube, patches, result.input_space, cm,
                                   source_output=src, isp_output=isp)
    want_codes = render.codes
    want_lab = isp_numpy.output_code_to_lab(want_codes, isp)
    P, tone = K.params_from_payload(result.payload)
    fit_lab = isp_numpy.output_code_to_lab(isp_numpy.code_rgb(patches, P, tone), isp)
    de = deltae.delta_e2000(fit_lab, want_lab)

    grey = sampler.grey_ramp()
    g_render = sampler.render_target(cube, grey, result.input_space, cm,
                                     source_output=src, isp_output=isp)
    g_want = isp_numpy.output_code_to_lab(g_render.codes, isp)
    g_fit = isp_numpy.output_code_to_lab(isp_numpy.code_rgb(grey, P, tone), isp)
    g_de = deltae.delta_e2000(g_fit, g_want)
    grey_drift = np.abs(g_fit[:, 0] - g_want[:, 0])

    # saturation gain per 15 degree hue sector, measured in code RGB
    ring = _hue_ring()
    r_render = sampler.render_target(cube, ring, result.input_space, cm,
                                     source_output=src, isp_output=isp)
    r_want = r_render.codes
    r_fit = np.clip(isp_numpy.code_rgb(ring, P, tone), 0, 1)
    de_ring = deltae.delta_e2000(isp_numpy.output_code_to_lab(r_fit, isp),
                                 isp_numpy.output_code_to_lab(r_want, isp))
    sectors = []
    for i in range(24):
        cw = float(np.max(r_want[i]) - np.min(r_want[i]))
        cf = float(np.max(r_fit[i]) - np.min(r_fit[i]))
        sectors.append(dict(hue=i * 15, want=cw, fit=cf, ratio=cf / max(cw, 1e-6),
                            de=float(de_ring[i])))
    radar = np.array([s["de"] for s in sectors])

    return dict(patch_want_codes=want_codes, patch_fit_codes=np.clip(isp_numpy.code_rgb(patches, P, tone), 0, 1),
                patch_de=de, grey=grey, grey_want=g_want, grey_fit=g_fit, grey_de=g_de,
                grey_drift=grey_drift, sectors=sectors, radar=radar)


def chart_block(result) -> dict | None:
    """The JFC1 block: native 72-point scoring, 24-pair (0 EV) preview.

    ``match`` is the camera's own metric (100 - round(10 x mean dE76 over all
    72 native samples), ``native/conv.c conv_pct``); the 48 patch words are the
    0 EV target/fit halves only.  Returns ``None`` when no real target exists.
    """
    ev = evaluation.evaluate_export(
        result.payload,
        evaluation.EvaluationSource.from_cube(result.cube),
        transform=evaluation.Transform(
            result.input_space, getattr(result, "color_matrix", "off"),
            getattr(result, "source_output", colorspace.DEFAULT_OUTPUT),
            getattr(result, "isp_output", colorspace.DEFAULT_OUTPUT)),
        include_chart=True)
    return ev.chart


def _hue_ring() -> np.ndarray:
    """24 saturated codes around the hue ring (for the sector radar)."""
    out = []
    for i in range(24):
        h = i / 24.0
        out.append(_hsv_to_rgb(h, 0.85, 0.75))
    return np.array(out)


def _hsv_to_rgb(h: float, s: float, v: float):
    i = int(h * 6) % 6
    f = h * 6 - int(h * 6)
    p, q, t = v * (1 - s), v * (1 - s * f), v * (1 - s * (1 - f))
    return [(v, t, p), (q, v, p), (p, v, t), (p, q, v), (t, p, v), (v, p, q)][i]


# ------------------------------------------------------------------ report
def report(result, path, *, write_png: bool = False) -> Path:
    data = analyse(result)
    ev = evaluation.evaluate_export(
        result.payload, evaluation.EvaluationSource.from_cube(result.cube),
        transform=evaluation.Transform(
            result.input_space, getattr(result, "color_matrix", "off"),
            getattr(result, "source_output", colorspace.DEFAULT_OUTPUT),
            getattr(result, "isp_output", colorspace.DEFAULT_OUTPUT)),
        include_chart=True)
    proto = ev.protocol or {}
    val = ev.validation or {}
    diags = cube_io.diagnose(result.cube)
    result_issues = jft_codec.fp_l_issues(result.hw)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    rows = []
    for i, name in enumerate(PATCH_NAMES):
        rows.append(
            f"<tr><td>{i + 1:02d}</td><td>{html.escape(name)}</td>"
            f'<td class="chip"><span style="background:{_hex(data["patch_want_codes"][i])}"></span>'
            f'{_hex(data["patch_want_codes"][i])}</td>'
            f'<td class="chip"><span style="background:{_hex(data["patch_fit_codes"][i])}"></span>'
            f'{_hex(data["patch_fit_codes"][i])}</td>'
            f'<td class="num">{data["patch_de"][i]:.3f}</td></tr>')

    grey_rows = "".join(
        f"<tr><td class='num'>{g:.3f}</td><td class='num'>{w:.2f}</td>"
        f"<td class='num'>{f:.2f}</td><td class='num'>{d:.3f}</td></tr>"
        for g, w, f, d in zip(data["grey"][:, 0], data["grey_want"][:, 0], data["grey_fit"][:, 0],
                              data["grey_de"]))

    sat_rows = "".join(
        f"<tr><td class='num'>{s['hue']}°</td><td class='num'>{s['want']:.3f}</td>"
        f"<td class='num'>{s['fit']:.3f}</td><td class='num'>{s['ratio']:.2f}</td>"
        f"<td class='num'>{s['de']:.2f}</td></tr>" for s in data["sectors"])

    diag_rows = "".join(
        f'<tr class="{d.severity}"><td><code>{d.code}</code></td><td>{d.severity}</td>'
        f'<td>{html.escape(d.message)}</td><td>{html.escape(d.hint)}</td></tr>' for d in diags) \
        or '<tr><td colspan="4" class="muted">no diagnostics — nothing suspicious</td></tr>'

    summary = result.stats.as_dict()
    baseline = result.baseline.as_dict()
    document = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<title>SIGMA ISP Studio — {html.escape(result.cube.title or result.cube.path)}</title>
<style>
 body{{font:14px/1.5 -apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif;margin:2rem auto;max-width:60rem;color:#1b1e23}}
 h1{{font-size:1.4rem;margin:0 0 .2rem}} h2{{font-size:1.05rem;margin:2rem 0 .6rem;border-bottom:1px solid #e6e8eb;padding-bottom:.3rem}}
 table{{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}}
 th,td{{text-align:left;padding:.3rem .5rem;border-bottom:1px solid #eef0f2;vertical-align:middle}}
 th{{font-weight:600;color:#41464d;font-size:.85rem;text-transform:uppercase;letter-spacing:.02em}}
 .num{{text-align:right}} .muted{{color:#6b7280}} code{{font-size:.85rem}}
 .chip span{{display:inline-block;width:1.6rem;height:1rem;border-radius:2px;border:1px solid #0002;margin-right:.4rem;vertical-align:middle}}
 .grid{{display:grid;grid-template-columns:1fr 1fr;gap:1.5rem}}
 .error td{{background:#fdecec}} .warning td{{background:#fff8e6}} .info td{{background:#eef6ff}}
 .hist,.radar{{width:100%;height:auto;background:#fff;border:1px solid #eef0f2;border-radius:6px}}
 .kv{{display:grid;grid-template-columns:12rem 1fr;gap:.2rem 1rem}}
 .kv div:nth-child(odd){{color:#6b7280}}
</style></head><body>
<h1>SIGMA ISP Studio — fit report</h1>
<p class="muted">{html.escape(result.cube.path or "(in memory)")} · cube SHA-256
 <code>{result.cube.source_sha256[:16]}…</code> · input space <code>{result.input_space}</code>
 · color matrix <code>{getattr(result, 'color_matrix', 'off')}</code> · {result.seconds:.1f}s</p>

<h2>Result — camera protocol vs Studio validation</h2>
<div class="kv">
 <div>protocol: native 72 ΔE76 mean / p95 / max</div><div><b>{proto.get('de76_mean', float('nan')):.4f}</b> / {proto.get('de76_p95', float('nan')):.4f} / {proto.get('de76_max', float('nan')):.4f}</div>
 <div>protocol match (conv.c)</div><div><b>{proto.get('match', '—')}%</b></div>
 <div>validation: native 72 ΔE00 mean / p95 / p99 / max</div><div>{val.get('de00_mean', float('nan')):.4f} / {val.get('de00_p95', float('nan')):.4f} / {val.get('de00_p99', float('nan')):.4f} / {val.get('de00_max', float('nan')):.4f}</div>
 <div>training set (not validation)</div><div>{summary['kind']}: {summary['de00_mean']:.4f} mean ΔE00 · {summary['match']}%</div>
 <div>camera baseline (jf_host_untied, train)</div><div>{baseline['de00_mean']:.4f} mean ΔE00 · {baseline['match']}%</div>
 <div>CKNEE · matrix shift</div><div>{'on' if result.hw.get('knee') else 'off'} · {result.hw['shift']}</div>
 <div>fp L 3.02 acceptance</div><div>{'<b>pass</b>' if not result_issues else '; '.join(result_issues)}</div>
 <div>payload SHA-256</div><div><code>{jft_codec.sha_prefix(result.payload)}</code></div>
</div>

<h2>Import diagnostics</h2>
<table><thead><tr><th>Code</th><th>Severity</th><th>What</th><th>Fix</th></tr></thead>
<tbody>{diag_rows}</tbody></table>

<h2>24-patch chart (0 EV, native Q20)</h2>
<table><thead><tr><th>#</th><th>Patch</th><th>Cube target</th><th>Fit</th><th>ΔE00</th></tr></thead>
<tbody>{''.join(rows)}</tbody></table>
<p class="muted">The JFC1 block is scored over all 72 native samples; this table previews the 24 at 0 EV.
 mean ΔE00 on the 0 EV preview: {data['patch_de'].mean():.3f} · max {data['patch_de'].max():.3f}</p>

<div class="grid">
<div><h2>ΔE00 distribution (training samples)</h2>{_svg_histogram(result.sample_de00)}
<p class="muted">Training-set distribution, not a validation score; the protocol
and validation numbers above are the native 72-point measurements.</p></div>
<div><h2>Error by hue sector</h2>{_svg_radar(data['radar'])}</div>
</div>

<h2>Grey axis</h2>
<table><thead><tr><th>input</th><th>target L*</th><th>fit L*</th><th>ΔE00</th></tr></thead>
<tbody>{grey_rows}</tbody></table>
<p class="muted">max |ΔL*| = {data['grey_drift'].max():.3f}</p>

<h2>Saturation by hue</h2>
<table><thead><tr><th>hue</th><th>cube chroma</th><th>fit chroma</th><th>ratio</th><th>ΔE00</th></tr></thead>
<tbody>{sat_rows}</tbody></table>

<h2>Log</h2><pre>{html.escape(chr(10).join(result.log))}</pre>
<p class="muted">Generated by SIGMA ISP Studio. The fit is offline: nothing here was
validated on a camera.</p>
</body></html>
"""
    path.write_text(document, encoding="utf-8")
    (path.with_suffix(".json")).write_text(json.dumps(result.receipt(), indent=2) + "\n")
    if write_png:
        _write_png(data, path.with_suffix(".png"))
    return path


def _write_png(data, path) -> None:
    """Optional raster of the chart (Pillow, when installed)."""
    try:
        from PIL import Image, ImageDraw
    except Exception:                                  # pragma: no cover - optional
        return
    cell = 48
    img = Image.new("RGB", (2 * 6 * cell, 2 * 4 * cell + 8), "white")
    draw = ImageDraw.Draw(img)
    for i in range(24):
        cx, cy = (i % 6) * 2 * cell, (i // 6) * 2 * cell
        for j, codes in enumerate((data["patch_want_codes"], data["patch_fit_codes"])):
            r, g, b = (int(round(float(c) * 255)) for c in codes[i])
            draw.rectangle([cx + j * cell, cy, cx + (j + 1) * cell - 2, cy + cell - 2],
                           fill=(r, g, b), outline=(0, 0, 0))
    img.save(path)
