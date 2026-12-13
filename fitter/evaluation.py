"""One evaluation path for every export surface (CLI, Web, SD, batch Look).

Historically each entry point re-derived the chart and its statistics, and the
Web export compared the fitted table with *itself* (ΔE76 = 0, match 100 %)
because no real target was attached.  This module is the single place where the
target and the prediction are computed:

* target — the original ``.cube`` rendered at the camera's own native Q20
  ColorChecker samples (``core.checker``), through ``sampler.cube_input`` ->
  ``Cube.apply`` and the project's Rec.709 Gamma 2.4 code clamp;
* prediction — the packed payload actually being exported, re-rendered on the
  same 72 inputs with ``isp_numpy.packed_lab``;
* both converted to Lab(D65) and compared with ΔE76 (the camera's protocol
  metric: 72 samples, ``mean`` / ``p95 = d[67] + 0.45 (d[68] - d[67])`` /
  ``max``) and with ΔE00 (the Studio's validation metric, incl. P99).

The JFC1 chart block is only the additional 24-patch preview of indices 24:48;
disabling it never changes the header statistics.  When there is no real
reference LUT every number is ``None`` — the caller must show "no reference
LUT, not evaluated" rather than invent a self-comparison.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field

import numpy as np

from core import checker, colorspace, cube_io, isp_numpy, isp_params as K, jft_codec

from . import sampler

METRICS_VERSION = 3
CHART_SOURCE = "checker_q20"


def protocol_p95(sorted_values: np.ndarray) -> float:
    """``conv.c conv_score_chk``: 72 sorted values, ``d[67] + 0.45 (d[68] - d[67])``.

    For other lengths the linear-interpolated 95th percentile is used; the
    protocol path always has 72.
    """
    d = np.sort(np.asarray(sorted_values, np.float64).ravel())
    if d.size == 0:
        return float("nan")
    if d.size == 72:
        return float(d[67] + 0.45 * (d[68] - d[67]))
    return float(np.percentile(d, 95))


@dataclass(frozen=True)
class Transform:
    """The effective input *and output* configuration of the target path."""

    input_space: str = sampler.CAMERA_LINEAR
    color_matrix: str = "off"
    source_output: str = colorspace.DEFAULT_OUTPUT
    isp_output: str = colorspace.DEFAULT_OUTPUT
    #: the camera's ``FPSUP_INPUT_RANGE`` reading of this cube ("unit" | "fp")
    input_range: str = "unit"

    def as_dict(self) -> dict:
        return dict(input_space=self.input_space, color_matrix=self.color_matrix,
                    source_output=self.source_output, isp_output=self.isp_output,
                    input_range=self.input_range,
                    encoding_version=METRICS_VERSION)

    def sha256(self) -> str:
        import json
        return hashlib.sha256(json.dumps(self.as_dict(), sort_keys=True).encode()).hexdigest()


@dataclass
class EvaluationSource:
    """What the export is being compared against.

    ``cube=None`` means "no reference LUT": a placeholder identity, a manually
    edited table with no retained source, or a saved Look whose association was
    cleared.  It is never replaced by a self-render.
    """

    cube: cube_io.Cube | None = None
    kind: str = "cube"                      # "cube" | "none"
    reason: str = ""
    source_sha256: str | None = None
    name: str | None = None
    chart_source: str = CHART_SOURCE

    @classmethod
    def none(cls, reason: str) -> "EvaluationSource":
        return cls(cube=None, kind="none", reason=reason)

    @classmethod
    def from_cube(cls, cube: cube_io.Cube, *, reason: str = "original LUT retained") -> "EvaluationSource":
        return cls(cube=cube, kind="cube", reason=reason,
                   source_sha256=cube.source_sha256 or None,
                   name=cube.title or cube.path or None)

    def as_dict(self) -> dict:
        return dict(kind=self.kind, reason=self.reason, name=self.name,
                    source_sha256=self.source_sha256, chart_source=self.chart_source)


@dataclass
class Evaluation:
    """Result of :func:`evaluate_export`; JSON-friendly through :meth:`as_dict`."""

    target_status: str
    reason: str
    metrics_version: int = METRICS_VERSION
    source: dict = field(default_factory=dict)
    transform: dict = field(default_factory=dict)
    payload_sha256: str | None = None
    chart_source: str = CHART_SOURCE
    protocol: dict | None = None          # ΔE76 over 72 (camera's header metric)
    validation: dict | None = None        # ΔE00 over 72 (Studio metric)
    chart: dict | None = None             # JFC1 block, or None
    per_sample: dict | None = None
    clip: dict | None = None

    def as_dict(self) -> dict:
        return dict(target_status=self.target_status, reason=self.reason,
                    metrics_version=self.metrics_version, source=self.source,
                    transform=self.transform, payload_sha256=self.payload_sha256,
                    chart_source=self.chart_source, protocol=self.protocol,
                    validation=self.validation, chart=self.chart,
                    per_sample=self.per_sample, clip=self.clip)


def _mean(values: np.ndarray) -> float:
    return float(np.mean(values))


def _percentile(values: np.ndarray, q: float) -> float:
    return float(np.percentile(np.asarray(values, np.float64), q))


def _group_validation(de00: np.ndarray, xs: np.ndarray) -> list[dict]:
    """Validation split by the protocol's EV groups (and white/over-white)."""
    groups = []
    for ev, start, stop in checker.EV_GROUPS:
        block = de00[start:stop]
        label = "chart-ev0" if ev == 0 else f"chart-ev{ev:+.0f}"
        groups.append(dict(group=label, n=int(block.size),
                           de00_mean=_mean(block), de00_p95=_percentile(block, 95),
                           de00_max=float(block.max())))
    over = xs.max(axis=1) > 1.0
    groups.append(dict(group="over-white", n=int(over.sum()),
                       de00_mean=_mean(de00[over]) if over.any() else None,
                       de00_p95=_percentile(de00[over], 95) if over.any() else None,
                       de00_max=float(de00[over].max()) if over.any() else None))
    return groups


def evaluate_export(payload: bytes | None, source: EvaluationSource | None, *,
                    transform: Transform | None = None,
                    include_chart: bool = False,
                    hw: dict | None = None,
                    source_bytes: bytes | None = None,
                    eval_cube: cube_io.Cube | None = None) -> Evaluation:
    """Score an export's payload against its original LUT on the native 72 points.

    Parameters
    ----------
    payload : the exact bytes that will be written to the ``.JFT``.
    source : :class:`EvaluationSource`; ``None``/``kind="none"`` -> no metrics.
    transform : the effective ``input_space`` / ``color_matrix`` of the target.
    include_chart : also build the JFC1 24-patch block (indices 24:48).  Header
        statistics are computed regardless.
    hw : optional hardware table (only used for clip diagnostics).
    source_bytes : raw ``.cube`` bytes when available; hashed and checked
        against ``source.cube.source_sha256`` so a stale token is caught.
    eval_cube : the *effective* input reading of the source (fp latitude
        applied).  The raw cube stays the provenance; targets are rendered from
        this copy when the camera would read the file differently.
    """
    transform = transform or Transform()
    if source is None or source.cube is None:
        detail = (source.reason if source is not None else "") or "no reference LUT is associated with this export"
        reason = detail if "not evaluated" in detail else f"{detail}; not evaluated"
        return Evaluation(target_status="no_reference_lut", reason=reason,
                          source=(source or EvaluationSource.none(reason)).as_dict(),
                          transform=transform.as_dict(),
                          payload_sha256=None if payload is None else jft_codec.sha_prefix(payload),
                          chart=None)

    cube = source.cube
    if source_bytes is not None and cube.source_sha256:
        actual = hashlib.sha256(source_bytes).hexdigest()
        if actual != cube.source_sha256:
            raise ValueError(f"source LUT bytes changed (sha256 {actual[:16]}… != "
                             f"{cube.source_sha256[:16]}…); re-associate it")
    if payload is None:
        return Evaluation(target_status="invalid_payload",
                          reason="no packed payload to evaluate",
                          source=source.as_dict(), transform=transform.as_dict())
    if len(payload) != K.PAYLOAD:
        raise ValueError(f"payload must be {K.PAYLOAD} bytes, got {len(payload)}")

    xs = checker.chart()
    render = sampler.render_target(eval_cube or cube, xs, transform.input_space,
                                   transform.color_matrix,
                                   source_output=transform.source_output,
                                   isp_output=transform.isp_output)
    target_codes = render.codes
    fit_codes = np.clip(isp_numpy.code_rgb(xs, *K.params_from_payload(payload)), 0.0, 1.0)

    # protocol metric: keep the codes and use the upstream-compatible 2.4 Lab on
    # both sides (M7.3 item 4).  This is not the physical EOTF claim.
    protocol_target_lab = isp_numpy.lab709(target_codes)
    protocol_fit_lab = isp_numpy.lab709(fit_codes)
    de76 = np.sqrt(np.sum((protocol_fit_lab - protocol_target_lab) ** 2, axis=-1))
    # Studio validation: both sides decoded with the configured output encoding.
    val_target_lab = isp_numpy.output_code_to_lab(target_codes, transform.isp_output)
    val_fit_lab = isp_numpy.output_code_to_lab(fit_codes, transform.isp_output)
    de00 = colorspace.delta_e2000(val_fit_lab, val_target_lab)

    mean76 = _mean(de76)
    p95_76 = protocol_p95(de76)
    max76 = float(de76.max())
    match = jft_codec.match_percent(mean76)

    protocol = dict(metric="dE76", n=int(de76.size), de76_mean=mean76,
                    de76_p95=p95_76, de76_max=max76, match=match,
                    match_rule="100 - round(10 x mean dE76), conv.c conv_pct")
    validation = dict(
        metric="dE00", n=int(de00.size), label="native-chart",
        independent_validation=False,
        note="native 72-point ColorChecker; balanced/adaptive also train on this chart, "
             "so selection/test metrics must be reported separately",
        de00_mean=_mean(de00), de00_p95=_percentile(de00, 95),
        de00_p99=_percentile(de00, 99), de00_max=float(de00.max()),
        groups=_group_validation(de00, xs),
    )
    chart = None
    if include_chart:
        lo, hi = checker.CHART_PREVIEW
        chart = jft_codec.chart_values(target_codes[lo:hi], fit_codes[lo:hi], mean76)

    clip = dict(source_converted=bool(render.converted),
                source_output=render.source_output, isp_output=render.isp_output,
                source_declared=render.source_declared, source_reason=render.source_reason,
                source_clip_fraction=render.clipped_fraction,
                target_out_of_unit=int((~np.isclose(target_codes, render.source_codes)).sum())
                if not render.converted else 0,
                target_min=float(target_codes.min()), target_max=float(target_codes.max()),
                input_min=float(xs.min()), input_max=float(xs.max()),
                inputs_above_one=int((xs.max(axis=1) > 1.0).sum()))

    per_sample = dict(
        chart_xs=xs.tolist(),
        target_codes=target_codes.tolist(),
        source_codes=render.source_codes.tolist(),
        fit_codes=fit_codes.tolist(),
        de76=[float(v) for v in de76],
        de00=[float(v) for v in de00],
    )
    return Evaluation(target_status="evaluated", reason=source.reason,
                      source=source.as_dict(), transform=transform.as_dict(),
                      payload_sha256=jft_codec.sha_prefix(payload), chart_source=CHART_SOURCE,
                      protocol=protocol, validation=validation, chart=chart,
                      per_sample=per_sample, clip=clip)


def header_stats(evaluation: Evaluation) -> tuple[float, float, float]:
    """The three header words: ΔE76 mean / p95 / max, or zeros only when unscored."""
    if evaluation.protocol is None:
        return (0.0, 0.0, 0.0)
    return (evaluation.protocol["de76_mean"], evaluation.protocol["de76_p95"],
            evaluation.protocol["de76_max"])


def group_rows(evaluation: Evaluation) -> list[dict]:
    """CSV/JSON rows for the validation groups (one row per EV / over-white group)."""
    if evaluation.validation is None:
        return []
    return list(evaluation.validation.get("groups") or [])
