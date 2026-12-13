"""Local static look library persisted as atomic JSON files under ``library/looks/``.

Each saved look is stored as ``<id>.json`` with a validated slug/UUID ID,
ISO-8601 UTC timestamps, optional fit/color-management metadata, and a canonical
hardware table in :func:`server.app._hw_to_json` format (base64 ``tone``).

Set ``$SIGMA_LOOKS_DIR`` to override the storage directory (used by tests to
keep the workspace clean).
"""

from __future__ import annotations

import base64
import binascii
import hashlib
import json
import os
import re
import tempfile
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from . import isp_params as K, jft_codec, paths

_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,79}$")
_SLUG_RE = re.compile(r"[^A-Za-z0-9_-]+")


class LookLibraryError(ValueError):
    """Base error for look library operations."""


class LookValidationError(LookLibraryError):
    """Raised when a look ID, metadata field, or hardware table is invalid."""


class LookNotFoundError(LookLibraryError):
    """Raised when a requested look ID does not exist."""


def get_looks_dir() -> Path:
    """Return the active looks directory, respecting ``$SIGMA_LOOKS_DIR``."""
    override = os.environ.get("SIGMA_LOOKS_DIR", "").strip()
    if override:
        return Path(override).expanduser()
    return paths.STUDIO / "library" / "looks"


def validate_look_id(look_id: str) -> str:
    """Validate that ``look_id`` is a safe single-segment slug/UUID identifier."""
    if not isinstance(look_id, str) or not _ID_RE.fullmatch(look_id):
        raise LookValidationError(
            "invalid look id: must match ^[A-Za-z0-9][A-Za-z0-9_-]{0,79}$"
        )
    return look_id


def _look_path(directory: Path, look_id: str) -> Path:
    safe_id = validate_look_id(look_id)
    base = directory.resolve()
    target = (base / f"{safe_id}.json").resolve()
    if target.parent != base:
        raise LookValidationError("invalid look id path")
    return target


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="microseconds").replace("+00:00", "Z")


def _as_int(value: Any, name: str, lo: int, hi: int) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise LookValidationError(f"{name} must be an integer")
    iv = int(value)
    if iv < lo or iv > hi:
        raise LookValidationError(f"{name} value {iv} out of range [{lo}, {hi}]")
    return iv


def _as_int_list(values: Any, name: str, length: int, lo: int, hi: int) -> list[int]:
    if not isinstance(values, (list, tuple)) or len(values) != length:
        raise LookValidationError(f"{name} must be a list of {length} integers")
    return [_as_int(v, f"{name}[{i}]", lo, hi) for i, v in enumerate(values)]


def decode_tone_b64(b64: Any) -> np.ndarray:
    """Decode base64 uint16 LE tone table into shape ``(3, NTONE)``."""
    if not isinstance(b64, str) or not b64:
        raise LookValidationError("tone must be a non-empty base64 string")
    try:
        raw = base64.b64decode(b64, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise LookValidationError(f"invalid base64 tone: {exc}") from None
    expected_bytes = 3 * K.NTONE * 2
    if len(raw) != expected_bytes:
        raise LookValidationError(
            f"tone must decode to {expected_bytes} bytes ({3 * K.NTONE} uint16), got {len(raw)}"
        )
    return np.frombuffer(raw, "<u2").reshape(3, K.NTONE).astype(np.int64)


def encode_tone_b64(tone: np.ndarray) -> str:
    """Encode ``(3, NTONE)`` tone table as canonical little-endian uint16 base64."""
    return base64.b64encode(np.asarray(tone, "<u2").tobytes()).decode("ascii")


def normalize_hw_json(payload: Any) -> tuple[dict, dict]:
    """Validate a browser/API ``hw`` dict and return ``(hw_int, hw_json)``."""
    if not isinstance(payload, dict):
        raise LookValidationError("hw must be a JSON object")
    for req in ("m2", "ycmat", "ceq", "ygam", "tone"):
        if req not in payload:
            raise LookValidationError(f"hardware table missing {req}")

    shift = _as_int(payload.get("shift", 0), "shift", 0, 7)
    m2 = _as_int_list(payload["m2"], "m2", 9, -32768, 32767)
    m1_raw = payload["m1"] if "m1" in payload and payload["m1"] is not None else m2
    m1 = _as_int_list(m1_raw, "m1", 9, -32768, 32767)
    ycmat = _as_int_list(payload["ycmat"], "ycmat", 7, -32768, 32767)

    ceq_raw = payload["ceq"]
    if not isinstance(ceq_raw, (list, tuple)) or len(ceq_raw) != 3:
        raise LookValidationError("ceq must be 3 planes of 24 integers")
    ceq = [_as_int_list(plane, f"ceq[{p}]", 24, 0, 65535) for p, plane in enumerate(ceq_raw)]

    ygam = _as_int_list(payload["ygam"], "ygam", 18, 0, 0xFFFFFFFF)
    tone = decode_tone_b64(payload["tone"])

    knee_raw = payload.get("knee")
    knee = None if not knee_raw else _as_int_list(knee_raw, "knee", 8, 0, 65535)

    hw_int = {
        "shift": shift,
        "m2": m2,
        "m1": m1,
        "ycmat": ycmat,
        "ceq": ceq,
        "ygam": ygam,
        "tone": tone,
        "knee": knee,
    }
    hw_json = {
        "shift": shift,
        "m2": m2,
        "m1": m1,
        "ycmat": ycmat,
        "ceq": ceq,
        "ygam": ygam,
        "tone": encode_tone_b64(tone),
        "knee": knee,
    }
    return hw_int, hw_json


def _summarize_hw(hw_int: dict) -> dict:
    return {
        "shift": int(hw_int["shift"]),
        "m1_eq_m2": hw_int["m1"] == hw_int["m2"],
        "knee": bool(hw_int.get("knee")),
        "fp_l_issues": jft_codec.fp_l_issues(hw_int),
    }


def get_sources_dir(root: Path | None = None) -> Path:
    """Private store for retained source cubes (never included in exported ZIPs)."""
    return (root or get_looks_dir()) / "sources"


def _source_path(sha256: str, root: Path | None = None) -> Path:
    return get_sources_dir(root) / f"{sha256[:16]}.cube"


def get_source_cube(record: dict, root: Path | None = None) -> bytes | None:
    """Return the retained source cube bytes for a saved look, if still present."""
    sha = record.get("source_cube_sha256")
    if not sha:
        return None
    path = _source_path(str(sha), root)
    if not path.is_file():
        return None
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != sha:
        return None
    return data


def _summarize_record(record: dict) -> dict:
    hw_int, _ = normalize_hw_json(record["hw"])
    return {
        "id": record["id"],
        "name": record["name"],
        "created_at": record["created_at"],
        "updated_at": record["updated_at"],
        "source": record.get("source", "manual"),
        "source_cube_name": record.get("source_cube_name"),
        "stats": record.get("stats"),
        "color_mgmt": record.get("color_mgmt"),
        "source_cube_sha256": record.get("source_cube_sha256"),
        "source_cube_file": record.get("source_cube_file"),
        "source_config": record.get("source_config"),
        "summary": {**_summarize_hw(hw_int),
                    "has_source": bool(record.get("source_cube_sha256"))},
    }


def _clean_name(name: Any) -> str:
    if not isinstance(name, str):
        raise LookValidationError("name must be a string")
    cleaned = name.strip()
    if not cleaned:
        raise LookValidationError("name must not be empty")
    if len(cleaned) > 120:
        raise LookValidationError("name must be <= 120 characters")
    return cleaned


def _clean_optional_dict(value: Any, label: str) -> dict | None:
    if value is None:
        return None
    if not isinstance(value, dict):
        raise LookValidationError(f"{label} must be a JSON object or null")
    return dict(value)


def _generate_look_id(name: str, directory: Path) -> str:
    slug = _SLUG_RE.sub("-", name).strip("-_").lower()[:32]
    prefix = slug if slug and slug[0].isalnum() else "look"
    for _ in range(16):
        candidate = f"{prefix}-{uuid.uuid4().hex[:8]}"
        if not (directory / f"{candidate}.json").exists():
            return candidate
    return f"look-{uuid.uuid4().hex[:12]}"


def _atomic_write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, ensure_ascii=False, indent=2) + "\n"
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{path.stem}.", suffix=".tmp", dir=str(path.parent)
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(text)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, path)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise


def list_looks(directory: Path | None = None) -> list[dict]:
    """Return lightweight metadata summaries for all saved looks sorted by ``updated_at`` desc."""
    root = directory or get_looks_dir()
    if not root.is_dir():
        return []
    items: list[dict] = []
    for entry in root.iterdir():
        if not entry.is_file() or entry.suffix != ".json" or entry.name.startswith("."):
            continue
        stem = entry.stem
        if not _ID_RE.fullmatch(stem):
            continue
        try:
            data = json.loads(entry.read_text(encoding="utf-8"))
            if not isinstance(data, dict) or "hw" not in data or "name" not in data:
                continue
            items.append(_summarize_record(data))
        except (OSError, ValueError, LookLibraryError):
            continue
    items.sort(
        key=lambda r: (r.get("updated_at") or "", r.get("created_at") or "", r.get("id") or ""),
        reverse=True,
    )
    return items


def get_look(look_id: str, directory: Path | None = None) -> dict:
    """Return the full saved look JSON (including ``hw``) for ``look_id``."""
    root = directory or get_looks_dir()
    path = _look_path(root, look_id)
    if not path.is_file():
        raise LookNotFoundError(f"unknown look: {look_id}")
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise LookLibraryError(f"corrupted look file {look_id}: {exc}") from None
    return data


def save_look(
    *,
    name: str,
    hw: dict,
    look_id: str | None = None,
    source: str = "manual",
    source_cube_name: str | None = None,
    stats: dict | None = None,
    color_mgmt: dict | None = None,
    source_cube: bytes | None = None,
    source_config: dict | None = None,
    directory: Path | None = None,
) -> dict:
    """Validate and atomically persist a look JSON file (create or overwrite by ``look_id``)."""
    root = directory or get_looks_dir()
    cleaned_name = _clean_name(name)
    _, hw_json = normalize_hw_json(hw)
    cleaned_source = (source or "manual").strip() if isinstance(source, str) else "manual"
    if not cleaned_source:
        cleaned_source = "manual"
    cube_name = (
        str(source_cube_name).strip() if isinstance(source_cube_name, str) and source_cube_name.strip() else None
    )
    stats_clean = _clean_optional_dict(stats, "stats")
    color_mgmt_clean = _clean_optional_dict(color_mgmt, "color_mgmt")
    source_config_clean = _clean_optional_dict(source_config, "source_config")

    now = _utc_now()
    if look_id is not None:
        safe_id = validate_look_id(look_id)
        target = _look_path(root, safe_id)
        created_at = now
        if target.is_file():
            try:
                existing = json.loads(target.read_text(encoding="utf-8"))
                if isinstance(existing, dict) and isinstance(existing.get("created_at"), str):
                    created_at = existing["created_at"]
            except (OSError, ValueError):
                pass
    else:
        safe_id = _generate_look_id(cleaned_name, root)
        target = _look_path(root, safe_id)
        created_at = now

    record = {
        "id": safe_id,
        "name": cleaned_name,
        "created_at": created_at,
        "updated_at": now,
        "source": cleaned_source,
        "source_cube_name": cube_name,
        "stats": stats_clean,
        "color_mgmt": color_mgmt_clean,
        "hw": hw_json,
    }
    if source_cube is not None:
        sha = hashlib.sha256(source_cube).hexdigest()
        store = _source_path(sha, root)
        store.parent.mkdir(parents=True, exist_ok=True)
        tmp = store.with_suffix(".tmp")
        tmp.write_bytes(source_cube)
        tmp.replace(store)
        record["source_cube_sha256"] = sha
        record["source_cube_file"] = f"sources/{sha[:16]}.cube"
    elif target.is_file():
        # keep an existing retained source when the caller does not resend it
        try:
            existing = json.loads(target.read_text(encoding="utf-8"))
            for key in ("source_cube_sha256", "source_cube_file"):
                if existing.get(key):
                    record[key] = existing[key]
        except (OSError, ValueError):
            pass
    if source_config_clean is not None or isinstance(color_mgmt_clean, dict):
        record["source_config"] = source_config_clean or color_mgmt_clean
    _atomic_write_json(target, record)
    return record


def rename_look(look_id: str, name: str, directory: Path | None = None) -> dict:
    """Rename an existing saved look and bump ``updated_at``."""
    root = directory or get_looks_dir()
    target = _look_path(root, look_id)
    if not target.is_file():
        raise LookNotFoundError(f"unknown look: {look_id}")
    cleaned_name = _clean_name(name)
    record = get_look(look_id, root)
    record["name"] = cleaned_name
    record["updated_at"] = _utc_now()
    _atomic_write_json(target, record)
    return record


def delete_look(look_id: str, directory: Path | None = None) -> dict:
    """Delete an existing saved look file."""
    root = directory or get_looks_dir()
    target = _look_path(root, look_id)
    if not target.is_file():
        raise LookNotFoundError(f"unknown look: {look_id}")
    target.unlink()
    return {"ok": True, "id": look_id}
