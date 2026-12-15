"""Delivery scoring, package policy and the one shared export builder.

The header statistics must describe the bytes that are actually shipped.  A
Studio fit may be evaluated under ``camera-linear`` while the companion cube is
read as ``rec709/gamma24``; those are not equivalent.  Round 2 recomputed the
score from the final cube bytes, but passed the *fit's* source output to that
second evaluation — after ``bake_output_encoding`` the shipped cube is already
in ``isp_output``, so the output power curve was applied twice.  Round 3 fixes
that by resolving the effective output encoding of the shipped bytes first.

``camera_ok`` is not inferred from a scalar flag: :func:`camera_compat` hands
the exact bytes to the upstream ``cube.Cube`` and ``library.author_settings``
readers, which is the only evidence that the camera can rebuild the cache.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from core import colorspace, cube_io, isp_params as K, jft_codec, upstream

from . import evaluation, sampler

CAMERA_OUTPUT = "rec709-gamma24"
MAX_CUBE_BYTES = cube_io.MAX_SOURCE_BYTES
CAMERA_MAX_3D = 65


class ExportRejected(Exception):
    """A request that cannot be shipped honestly (the entry point maps the status)."""

    def __init__(self, status: int, message: str, detail: dict | None = None):
        super().__init__(message)
        self.status = status
        self.message = message
        self.detail = detail or {}


@dataclass
class DeliveryScore:
    original: evaluation.Evaluation
    delivered: evaluation.Evaluation
    delivered_input_space: str
    delivered_color_matrix: str
    delivered_output: str
    delivered_input_range: str
    delivered_input_info: dict
    requested_input_range: str | None
    delivered_output_declared: bool
    output_source: str
    output_conflict: bool
    binding_equivalent: bool
    max_target_code_delta: float
    reason: str

    def header_stats(self):
        return evaluation.header_stats(self.delivered)

    def chart(self):
        return self.delivered.chart

    def as_dict(self) -> dict:
        return dict(
            binding_equivalent=self.binding_equivalent,
            max_target_code_delta=float(self.max_target_code_delta),
            reason=self.reason,
            delivered_input_space=self.delivered_input_space,
            delivered_color_matrix=self.delivered_color_matrix,
            delivered_output=self.delivered_output,
            delivered_input_range=self.delivered_input_range,
            delivered_input_info=self.delivered_input_info,
            requested_input_range=self.requested_input_range,
            delivered_output_declared=self.delivered_output_declared,
            output_source=self.output_source,
            output_conflict=self.output_conflict,
            original=self.original.as_dict(),
            delivered=self.delivered.as_dict(),
        )


#: the two names denote the same input transform (no curve, no matrix): the
#: Studio's "camera-linear" is the camera menu's Rec.709 + Linear.
_SPACE_ALIASES = {"camera-linear": "linear-709"}


def _same_input_space(a: str, b: str) -> bool:
    a_norm = _SPACE_ALIASES.get(a, a)
    b_norm = _SPACE_ALIASES.get(b, b)
    if a_norm == b_norm:
        return True
    try:
        return colorspace.resolve_space(a_norm) == colorspace.resolve_space(b_norm)
    except (ValueError, TypeError):
        return False


def _codes_delta(a, b) -> float:
    x = np.asarray(a.per_sample["target_codes"], np.float64)
    y = np.asarray(b.per_sample["target_codes"], np.float64)
    if x.shape != y.shape:
        return float("inf")
    return float(np.abs(x - y).max())


def shipped_output_encoding(delivered_cube, *, source_output: str,
                            isp_output: str) -> tuple[str, bool, str, bool]:
    """The output encoding of the bytes that will ship.

    ``(encoding, declared, explanation, conflict)``.  A tag written by the bake
    wins.  An untagged cube is only safe to read under the fit's declaration
    when the bytes were *not* re-encoded (``source_output == isp_output``);
    otherwise the declaration and the bytes disagree and that is a conflict.
    """
    encoding, declared, why = sampler.default_source_output(delivered_cube)
    if declared:
        if encoding != isp_output:
            return (encoding, True,
                    f"the shipped cube declares {encoding}, but the fit target is "
                    f"{isp_output}", True)
        return encoding, True, f"declared by the shipped cube ({why})", False
    if source_output == isp_output:
        return (isp_output, False,
                "the cube carries no output tag and its bytes are unchanged, so the "
                f"fit's declared output ({isp_output}) applies", False)
    return (source_output, False,
            "the cube carries no output tag after a requested re-encoding; its actual "
            f"output is the source declaration ({source_output})", True)


def score_delivery(payload: bytes, *, original_cube, final_cube_bytes: bytes,
                   requested_space: str, requested_matrix: str,
                   source_output: str, isp_output: str,
                   include_chart: bool, fit_input_range: str | None = None,
                   color: int = 0) -> DeliveryScore:
    """Score the payload against both the requested and the *shipped* target.

    ``fit_input_range`` is the range the reference fit was performed with
    (``"unit"``/``"fp"``/``None`` = unknown).  The delivered side is always the
    copy the camera will evaluate: a plain 0..1 cube tagged ``fp`` is read over
    the gamma's fp latitude range, never as the raw table.
    """
    delivered_cube = cube_io.Cube.parse(final_cube_bytes)
    delivered_space = sampler.default_input_space(delivered_cube)
    delivered_matrix = sampler.default_color_matrix(delivered_cube)
    delivered_output, declared, output_source, conflict = shipped_output_encoding(
        delivered_cube, source_output=source_output, isp_output=isp_output)
    gamma_key = upstream.fp_gamma_key(delivered_space)
    delivered_fp = cube_io.fp_applies(final_cube_bytes, color=int(color))
    delivered_eval_cube, delivered_info = cube_io.effective_input_cube(
        delivered_cube, input_range="fp" if delivered_fp else "unit", gamma_key=gamma_key)

    requested_range = "fp" if fit_input_range == "fp" else (
        "unit" if fit_input_range else None)
    if requested_range == "fp":
        original_eval_cube, original_info = cube_io.effective_input_cube(
            original_cube, input_range="fp",
            gamma_key=upstream.fp_gamma_key(requested_space))
    else:
        original_eval_cube, original_info = original_cube, dict(
            applied=False, input_range="unit", gamma_key=None,
            reason="input range 0-1 as written")

    original = evaluation.evaluate_export(
        payload, evaluation.EvaluationSource.from_cube(original_cube),
        transform=evaluation.Transform(requested_space, requested_matrix,
                                       source_output, isp_output,
                                       original_info["input_range"]),
        include_chart=include_chart,
        eval_cube=original_eval_cube)
    delivered = evaluation.evaluate_export(
        payload, evaluation.EvaluationSource.from_cube(delivered_cube),
        transform=evaluation.Transform(delivered_space, delivered_matrix,
                                       delivered_output, isp_output,
                                       delivered_info["input_range"]),
        include_chart=include_chart,
        eval_cube=delivered_eval_cube)
    delta = _codes_delta(original, delivered)
    same_transform = (_same_input_space(delivered_space, requested_space)
                      and delivered_matrix == requested_matrix)
    delivered_range = delivered_info["input_range"]
    if fit_input_range == "fp":
        wanted_range = "fp" if original_info["applied"] else "unit"
        range_ok = delivered_range == wanted_range
        wanted_label = wanted_range
    elif fit_input_range == "unit":
        range_ok = delivered_range == "unit"
        wanted_label = "unit"
    else:
        # unknown provenance: only a delivery that does not remap is trusted
        range_ok = delivered_range == "unit"
        wanted_label = "an unknown input range"
    # 65^3 camera-capped output baking can leave a tiny shadow-knee residual
    # (typically 1e-4..4e-3 on real film LUTs, <= 1e-2); a genuine transform,
    # gamma, or input-range mismatch produces delta >> 5e-2.
    equivalent = bool(same_transform and not conflict
                      and delivered_output == isp_output and range_ok
                      and delta <= 1e-2)
    if equivalent:
        reason = "shipped cube's input/output definition equals the requested target"
    elif not range_ok:
        reason = (f"the camera reads this cube with {delivered_info['reason']}, but the "
                  f"reference fit used {wanted_label}; the delivered target is not the "
                  "fitted target")
    elif conflict:
        reason = output_source
    elif not same_transform:
        reason = (f"shipped cube reads as {delivered_space}/{delivered_matrix} but the fit "
                  f"target was {requested_space}/{requested_matrix}; the camera cannot "
                  "express the requested transform without a label change")
    elif delivered_output != isp_output:
        reason = (f"shipped cube output is {delivered_output} but the fit target is "
                  f"{isp_output}")
    else:
        reason = (f"shipped cube target differs from the requested target by up to "
                  f"{delta:.3e} code values")
    return DeliveryScore(original=original, delivered=delivered,
                         delivered_input_space=delivered_space,
                         delivered_color_matrix=delivered_matrix,
                         delivered_output=delivered_output,
                         delivered_input_range=delivered_range,
                         delivered_input_info=delivered_info,
                         requested_input_range=fit_input_range,
                         delivered_output_declared=declared,
                         output_source=output_source, output_conflict=conflict,
                         binding_equivalent=equivalent,
                         max_target_code_delta=delta, reason=reason)


# ------------------------------------------------------------------ camera gate
def camera_compat(cube_bytes: bytes, *, isp_output: str, delivered_output: str,
                  binding_equivalent: bool, delivered_input_range: str = "unit",
                  fit_input_range: str | None = None,
                  delivered_input_info: dict | None = None) -> tuple[bool, str | None, dict]:
    """Can the camera rebuild its cache from these exact bytes?

    Checks the file's size, then the upstream parser (`cube.py`) and the
    upstream author contract (`library.py`) — the two readers that decide it.
    Size/matrix/range problems are reported, never converted into a 500.
    """
    detail: dict = {"bytes": len(cube_bytes), "upstream": "passed",
                    "input_range": delivered_input_range}
    if len(cube_bytes) > MAX_CUBE_BYTES:
        detail["upstream"] = "not parsed"
        return False, (f"the shipped .cube is {len(cube_bytes)} bytes; the camera's "
                       f"parser refuses anything above 16 MiB"), detail
    try:
        parsed = upstream.read_cube(cube_bytes)
    except ValueError as exc:
        detail["upstream"] = "rejected"
        detail["error"] = str(exc)
        return False, f"the camera's .cube parser rejects the shipped bytes: {exc}", detail
    detail["size1d"] = len(parsed.table1d) if parsed.table1d is not None else 0
    detail["size3d"] = len(parsed.table3d) if parsed.table3d is not None else 0
    if parsed.table3d is not None and len(parsed.table3d) > CAMERA_MAX_3D:
        return (False,
                f"the shipped .cube was refined to {len(parsed.table3d)}^3, above the "
                f"camera's {CAMERA_MAX_3D}^3 limit", detail)
    try:
        author = upstream.author_settings(parsed)
    except ValueError as exc:
        detail["upstream"] = "rejected"
        detail["error"] = str(exc)
        return False, f"the camera's author contract rejects the shipped bytes: {exc}", detail
    detail["author"] = {key: author.get(key) for key in
                        ("input_space", "input_gamma", "color_matrix", "input_range",
                         "output_space", "output_gamma")}
    info = delivered_input_info or {}
    if delivered_input_range == "fp" and info.get("gamma_key") == "linear":
        detail["axis"] = "wide"
        return (False,
                "the Linear fp delivery needs the upstream wide (8x) axis, which the "
                "fp L .JFT importer rejects (its tables carry no axis metadata); this "
                "cannot be a camera auto-rebuild package", detail)
    if delivered_input_range == "fp" and not binding_equivalent:
        return (False,
                "the camera reads this plain 0..1 cube with the fp latitude input range, "
                f"but the reference fit used {fit_input_range or 'an unknown input range'}; "
                "the delivered target is not the fitted target (refusing to present the "
                "0-1 score as a camera score)", detail)
    if delivered_output != isp_output:
        return (False,
                f"the shipped cube's output is {delivered_output}, the fit target is "
                f"{isp_output}", detail)
    if isp_output != CAMERA_OUTPUT:
        return (False, f"output is {isp_output}; the camera contract is {CAMERA_OUTPUT}",
                detail)
    if not binding_equivalent:
        return False, "the shipped input definition differs from the fit target", detail
    return True, None, detail


def choose_package(requested: str, *, binding_equivalent: bool, isp_output: str,
                   camera_ok: bool | None = None,
                   camera_reason: str | None = None) -> tuple[str, str | None]:
    """Return ``("camera", refusal_reason)``.

    Only camera-ready ``fpSup/`` packages are supported.  ``camera_ok=None``
    keeps the scalar check for callers that only have the flag.
    """
    if requested not in ("auto", "camera"):
        raise ValueError(f"unknown package {requested!r}")
    if camera_ok is None:
        camera_ok = binding_equivalent and isp_output == CAMERA_OUTPUT
        reasons = []
        if isp_output != CAMERA_OUTPUT:
            reasons.append(f"output is {isp_output}, the camera contract is {CAMERA_OUTPUT}")
        if not binding_equivalent:
            reasons.append("the shipped input definition differs from the fit target")
        camera_reason = "; ".join(reasons) or None
    if not camera_ok:
        return "camera", camera_reason or "the shipped bytes are not camera-representable"
    return "camera", None


# ------------------------------------------------------------------ shared build
@dataclass
class DeliveredPackage:
    """Everything one export surface writes, decided in one place."""

    cube_filename: str
    cube_bytes: bytes
    cam_meta: dict
    cam_sha: bytes
    jft_bytes: bytes
    payload: bytes
    delivery: DeliveryScore
    package: str
    refusal: str | None
    camera_check: dict
    jfit_version: int
    axis: int
    chart: dict | None
    stats: tuple
    jft_rel: str

    @property
    def scoring(self) -> str:
        return "scored" if self.delivery.delivered.protocol is not None else "unscored"

    @property
    def cube_rel(self) -> str:
        return f"fpSup/LUT/{self.cube_filename}"

    @property
    def jft_name(self) -> str:
        return self.jft_rel.rsplit("/", 1)[-1]


def build_package(payload: bytes, *, stem: str, source_cube, raw_cube: bytes | None,
                  input_space: str = "rec709", input_gamma: str = "gamma24",
                  color_matrix: str = "off", input_range: str = "unit",
                  override_metadata: bool = False,
                  source_input_space: str | None = None,
                  source_color_matrix: str | None = None,
                  source_output: str | None = None, isp_output: str | None = None,
                  include_chart: bool = True, package: str = "camera",
                  amount: int = 100, jfit_version: int | None = None, axis: int = 1,
                  hash_name: bool = False, fit_input_range: str | None = None,
                  require_score: bool = True) -> DeliveredPackage:
    """Bake, label, validate, score and encode one companion cube + JFT pair.

    Both CLI entry points and the Web server call this, so the delivered
    definition, the package decision and the header statistics cannot drift.
    """
    cube_filename = f"{stem}.cube"
    src_effective = source_output or sampler.default_source_output(source_cube)[0]
    isp_effective = isp_output or CAMERA_OUTPUT
    try:
        baked = cube_io.bake_output_encoding(source_cube, src_effective, isp_effective)
    except ValueError as exc:
        raise ExportRejected(422, f"cannot re-encode the companion .cube: {exc}") from None
    body = baked.to_text().encode("utf-8") if baked is not None else (
        raw_cube if raw_cube is not None else source_cube.to_text().encode("utf-8"))
    try:
        final_cube_bytes, cam_meta = cube_io.ensure_fpsup_comments(
            body, title=stem, input_space=input_space, input_gamma=input_gamma,
            color_matrix=color_matrix, input_range=input_range,
            override_metadata=override_metadata)
    except ValueError as exc:
        raise ExportRejected(422, f"invalid cube or FPSUP metadata: {exc}") from None
    if len(final_cube_bytes) > MAX_CUBE_BYTES:
        raise ExportRejected(
            422,
            f"the companion .cube is {len(final_cube_bytes)} bytes, above the camera's "
            "16 MiB limit")

    req_space = source_input_space or sampler.default_input_space(source_cube)
    req_matrix = source_color_matrix or (
        color_matrix if color_matrix in ("off", "standard")
        else sampler.default_color_matrix(source_cube))
    # the camera's own verdict on the shipped bytes decides the _fp cache name
    camera_color = int(cam_meta["color"])
    cam_meta["is_fp_range"] = cube_io.fp_applies(final_cube_bytes, color=camera_color)
    delivery = score_delivery(
        payload, original_cube=source_cube, final_cube_bytes=final_cube_bytes,
        requested_space=req_space, requested_matrix=req_matrix,
        source_output=src_effective, isp_output=isp_effective,
        include_chart=include_chart, fit_input_range=fit_input_range,
        color=camera_color)
    camera_ok, camera_reason, camera_detail = camera_compat(
        final_cube_bytes, isp_output=isp_effective,
        delivered_output=delivery.delivered_output,
        binding_equivalent=delivery.binding_equivalent,
        delivered_input_range=delivery.delivered_input_range,
        fit_input_range=fit_input_range,
        delivered_input_info=delivery.delivered_input_info)
    chosen, refusal = choose_package(
        package, binding_equivalent=delivery.binding_equivalent,
        isp_output=isp_effective, camera_ok=camera_ok, camera_reason=camera_reason)
    if refusal:
        raise ExportRejected(409, refusal, dict(
            error="the camera auto-rebuild package would not represent this fit",
            reason=refusal, camera=camera_detail))
    if require_score and delivery.delivered.protocol is None:
        raise ExportRejected(409, "no reference LUT is associated with this export; "
                                  "not evaluated", dict(
            error="no reference LUT is associated with this export; not evaluated",
            target_status=delivery.delivered.target_status,
            reason=delivery.delivered.reason))

    chart = delivery.chart()
    stats = delivery.header_stats()
    cam_sha = jft_codec.camera_identity(cube_filename, len(final_cube_bytes))
    if hash_name:
        if jfit_version is None:
            raise ExportRejected(422, "a hash-named re-export needs the JFT's version")
        sha_hex = (source_cube.source_sha256 or "")[:16]
        if len(sha_hex) != 16:
            raise ExportRejected(422, "the source cube has no content hash")
        key = (bytes.fromhex(sha_hex), cam_meta["color"], cam_meta["gamma"],
               int(amount), cam_meta["matrix"])
        path = jft_codec.sd_path(sha_hex, fp=cam_meta["is_fp_range"])
    else:
        key = jft_codec.camera_jft_key(
            cube_filename, len(final_cube_bytes), color=cam_meta["color"],
            gamma=cam_meta["gamma"], amount=int(amount), matrix=cam_meta["matrix"])
        path = jft_codec.sd_path(cam_sha.hex(), fp=cam_meta["is_fp_range"])
    jft_rel = f"fpSup/LUTDATA/{path.rsplit('/', 1)[-1]}"
    encode_kwargs = dict(stats=stats, axis=axis, chart=chart)
    if jfit_version is not None:
        encode_kwargs["jfit_version"] = int(jfit_version)
    data = jft_codec.encode(payload, key, **encode_kwargs)
    return DeliveredPackage(
        cube_filename=cube_filename, cube_bytes=final_cube_bytes, cam_meta=cam_meta,
        cam_sha=cam_sha, jft_bytes=data, payload=payload, delivery=delivery,
        package=chosen, refusal=refusal or camera_reason, camera_check=camera_detail,
        jfit_version=int(jfit_version) if jfit_version is not None else K.JFIT_VERSION,
        axis=axis, chart=chart, stats=stats, jft_rel=jft_rel)
