"""Calibration integration for ImageTaggerGUI (tagger_engine v0.5 Layer B).

Responsibilities:
- Resolve the per-app calibration context (model identity, effective provider,
  onnx_threads, model batch cap, fixed batch dimension, material source) and
  validate/inject the saved result through tagger_engine's calibration APIs.
- Persist one calibration result per app in ``calibration.json`` and invalidate it
  when conditions change (engine ``apply_calibration`` / transition rules).
- Acquire calibration material: A3 test-chart Release assets (primary) or a
  bounded sample extracted from a user folder.
- Run the sweep + full verification entirely in supervised child processes and
  apply the results incrementally.
- Offer calibration only before large local-tagger runs, and never when a valid
  saved result or explicit batch/workers settings already exist.
"""
from __future__ import annotations

import gc
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import time
import uuid
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from tagger_engine import (
    CalibrationContext,
    CalibrationValues,
    apply_calibration,
    auto_batch_value,
    calibration_proposal_suppressed,
    calibration_save_problems,
    classify_provider,
    deserialize_calibration,
    discover_labels_csv,
    fetch_calibration_material,
    make_calibration_payload,
    run_calibration_sweep,
    run_supervised_condition,
    serialize_calibration,
    transition_calibration_storage,
)
from tagger_engine import build_tagger as _engine_build_tagger
from tagger_engine.core import build_inference_config
from tagger_engine.registry import (
    config_mapping,
    get_model_entry,
    pixai_fallback_entry,
    primary_onnx_file_name,
)
from tagger_engine.text_io import atomic_write_text

import constants
from utils import write_debug_log

#: Release asset manifest for the A3 test charts (tagger_engine v0.5.0).
CALIBRATION_MATERIAL_URL = (
    "https://github.com/wai55555/tagger_engine/releases/download/v0.5.0/manifest.json"
)
CALIBRATION_MATERIAL_VERSION = "a3"
#: Measurement budget (the material acquisition is timed separately).
CALIBRATION_BUDGET_S = 120.0
CALIBRATION_CONDITION_TIMEOUT_S = 180.0
CALIBRATION_VERIFY_TIMEOUT_S = 180.0
CALIBRATION_TERMINATE_GRACE_S = 5.0
CALIBRATION_RECOVERY_TIMEOUT_S = 5.0
CALIBRATION_POLL_INTERVAL_S = 0.1
CALIBRATION_KNEE_FRACTION = 0.9
CALIBRATION_WORKERS_CEILING = 4
CALIBRATION_MAX_REAL_IMAGES = 18
CALIBRATION_WORKER_FLAG = "--calibration-worker"

_ENV_RUN_ID = "TAGGER_ENGINE_CALIBRATION_RUN_ID"
_ENV_RESULT_PATH = "TAGGER_ENGINE_CALIBRATION_RESULT_PATH"
_ENV_BATCH = "TAGGER_ENGINE_CALIBRATION_BATCH"
_ENV_WORKERS = "TAGGER_ENGINE_CALIBRATION_WORKERS"


@dataclass(frozen=True)
class CalibrationMaterialSet:
    """Measured material paths plus provenance/source metadata."""

    paths: tuple[Path, ...]
    provenance: str
    material_source: str
    version: str
    elapsed_s: float


@dataclass(frozen=True)
class SavedCalibrationStatus:
    """Current saved result status for the UI."""

    status: str  # none | valid | invalid
    payload: dict[str, Any] | None
    problems: tuple[str, ...]
    batch: int | None = None
    workers: int | None = None
    provider: str | None = None
    material_source: str | None = None


@dataclass(frozen=True)
class CalibrationRunResult:
    """Result of one calibration run (sweep + full verification + storage)."""

    status: str  # ok | failed | cancelled | undetermined
    reason: str
    payload: dict[str, Any] | None
    material_elapsed_s: float
    measurement_elapsed_s: float
    problems: tuple[str, ...] = ()
    storage_action: str = ""

    def as_dict(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "reason": self.reason,
            "payload": self.payload,
            "material_elapsed_s": self.material_elapsed_s,
            "measurement_elapsed_s": self.measurement_elapsed_s,
            "problems": list(self.problems),
            "storage_action": self.storage_action,
        }


# ---------------------------------------------------------------------------
# Storage (one saved result per app)
# ---------------------------------------------------------------------------

def calibration_store_path() -> Path:
    return Path(constants.CALIBRATION_STORE_PATH)


def calibration_material_dir() -> Path:
    return Path(constants.CALIBRATION_MATERIAL_DIR)


def _read_stored_calibration() -> tuple[str | None, tuple[str, ...]]:
    """Read calibration.json; unreadable/corrupt files count as existing-invalid."""
    path = calibration_store_path()
    try:
        if not path.is_file():
            return None, ()
    except OSError:
        return None, ()
    try:
        return path.read_text(encoding="utf-8"), ()
    except UnicodeDecodeError:
        return "", ("saved calibration is not valid UTF-8",)
    except OSError as exc:
        return "", (f"saved calibration could not be read: {type(exc).__name__}",)


def load_stored_calibration_text() -> str | None:
    text, _problems = _read_stored_calibration()
    return text


def load_stored_calibration_payload() -> tuple[dict[str, Any] | None, str | None, tuple[str, ...]]:
    text, read_problems = _read_stored_calibration()
    if text is None:
        return None, None, ()
    if text == "":
        return None, text, read_problems or ("saved calibration is not readable",)
    payload, problems = deserialize_calibration(text)
    if payload is None or problems:
        return None, text, tuple(problems) or ("saved calibration is not readable",)
    return payload, text, ()


def delete_stored_calibration() -> bool:
    path = calibration_store_path()
    try:
        path.unlink(missing_ok=True)
        return True
    except OSError as exc:
        write_debug_log(f"calibration: failed to delete saved result: {type(exc).__name__}: {exc}")
        return False


def _finalize_storage(
    new_payload: dict[str, Any] | None,
    *,
    context: CalibrationContext,
    existing_text: str | None,
) -> tuple[dict[str, Any] | None, str, tuple[str, ...]]:
    """Apply the engine storage transition and persist the resulting payload."""
    transition = transition_calibration_storage(existing_text, new_payload, context=context)
    if transition.payload is None:
        delete_stored_calibration()
        return None, transition.action, tuple(transition.problems)
    try:
        text = serialize_calibration(transition.payload, context=context)
    except (ValueError, TypeError) as exc:
        # A kept-previous payload was valid before; if it cannot be serialized now,
        # drop it rather than leaving an unusable file behind.
        delete_stored_calibration()
        return None, "dropped", (str(exc),)
    if transition.action == "updated" or existing_text is None or existing_text != text:
        try:
            atomic_write_text(calibration_store_path(), text, fsync=True, verify=True)
        except Exception as exc:  # noqa: BLE001
            return transition.payload, transition.action, (f"{type(exc).__name__}: {exc}",)
    return transition.payload, transition.action, tuple(transition.problems)


# ---------------------------------------------------------------------------
# Model identity / calibration context
# ---------------------------------------------------------------------------

def _partial_fingerprint(path: Path) -> str:
    """Same partial fingerprint shape as tagger_engine.tagger_identity."""
    try:
        if not path.is_file():
            return "unavailable"
        size = path.stat().st_size
        digest = hashlib.sha256()
        digest.update(str(size).encode())
        with path.open("rb") as handle:
            digest.update(handle.read(1024 * 1024))
            if size > 1024 * 1024:
                handle.seek(max(0, size - 1024 * 1024))
                digest.update(handle.read(1024 * 1024))
        return digest.hexdigest()[:16]
    except OSError:
        return "unavailable"


def _resolve_model_entry(settings: Any):
    try:
        entry = get_model_entry(
            settings.model.model_id, constants.model_roots(), constants.pixai_model_dir())
    except Exception:  # noqa: BLE001 - fallback entry on lookup failure
        entry = None
    if entry is not None:
        return entry
    return pixai_fallback_entry(constants.pixai_model_dir())


def _model_identity(entry: Any) -> str:
    onnx_name = primary_onnx_file_name(entry)
    onnx_path = Path(entry.model_dir) / onnx_name
    tags_name = config_mapping(entry.config, "tags_csv").get("file_name")
    tags_path = (Path(entry.model_dir) / str(tags_name)) if tags_name else None
    if tags_path is None:
        try:
            tags_path = discover_labels_csv(Path(entry.model_dir), None)
        except Exception:  # noqa: BLE001 - identity fallback
            tags_path = None
    identity = {
        "model_id": str(entry.model_id),
        "model_type": str(entry.model_type),
        "weights_partial_fingerprint": _partial_fingerprint(onnx_path),
        "tags_partial_fingerprint": _partial_fingerprint(tags_path) if tags_path else "unavailable",
        "inference": entry.config.get("inference") if isinstance(entry.config, dict) else None,
        "tags_csv": entry.config.get("tags_csv") if isinstance(entry.config, dict) else None,
    }
    return json.dumps(identity, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False, default=str)


def _normalized_onnx_threads(value: Any) -> int:
    try:
        n = int(value)
    except (TypeError, ValueError):
        return 0
    if isinstance(value, bool) or n <= 0:
        return 0
    return min(n, os.cpu_count() or 32)


def _max_batch_for_provider(max_batch: Any, provider_class: str) -> int | None:
    if isinstance(max_batch, dict):
        items = max_batch.items()
    elif isinstance(max_batch, (tuple, list)):
        items = max_batch
    else:
        return None
    try:
        for item in items:
            if (isinstance(item, (tuple, list)) and len(item) == 2
                    and item[0] == provider_class):
                value = item[1]
                if isinstance(value, int) and not isinstance(value, bool) and value > 0:
                    return value
    except Exception:  # noqa: BLE001 - malformed declaration means no cap
        return None
    return None


def _predicted_effective_provider(settings: Any) -> str:
    """Configured route provider, used only for preflight UI/proposal checks."""
    try:
        from tagger_engine.providers import resolve_providers

        providers = resolve_providers(
            str(getattr(settings.behavior, "onnx_device", "auto") or "auto"),
            base_dir=constants.WRITABLE_BASE_DIR,
        )
        if providers:
            first = providers[0]
            if isinstance(first, tuple):
                return str(first[0])
            return str(first)
    except Exception as exc:  # noqa: BLE001 - fallback to CPU on probe failure
        write_debug_log(f"calibration: provider probe failed: {exc!r}")
    return "CPUExecutionProvider"


def build_calibration_context(
    settings: Any,
    *,
    entry: Any = None,
    tagger: Any = None,
    material_source: str | None = None,
    effective_provider: str | None = None,
    fixed_batch_dim: int | None = None,
) -> CalibrationContext:
    """Build the condition context used to validate/invalidate saved results."""
    if entry is None:
        entry = _resolve_model_entry(settings)
    if tagger is not None:
        provider = str(getattr(tagger, "effective_provider", "") or "CPUExecutionProvider")
        cfg = getattr(tagger, "inference_config", None)
        raw_fixed = getattr(tagger, "input_batch_dim", None)
        if isinstance(raw_fixed, int) and not isinstance(raw_fixed, bool) and raw_fixed > 0:
            fixed_batch_dim = raw_fixed
    else:
        provider = effective_provider or _predicted_effective_provider(settings)
        try:
            cfg = build_inference_config(entry.config)
        except Exception:  # noqa: BLE001 - fall back to config mapping below
            cfg = None
    provider_class = classify_provider(provider)
    # The fixed batch dimension is known only from a built tagger. Before that
    # probe (proposal/suppression/status/early failure), skip the declared
    # max_batch check so a fixed-dimension model (which may legitimately exceed
    # its declared cap) is not treated as invalid.
    max_batch = None
    if tagger is not None and cfg is not None:
        max_batch = _max_batch_for_provider(getattr(cfg, "max_batch", ()), provider_class)
    return CalibrationContext(
        app=constants.APP_NAME,
        model_identity=_model_identity(entry),
        effective_provider=provider,
        onnx_threads=_normalized_onnx_threads(getattr(settings.behavior, "onnx_threads", 0)),
        max_batch=max_batch,
        fixed_batch_dim=fixed_batch_dim,
        material_source=material_source,
    )


def _tagger_inference_config(tagger: Any):
    cfg = getattr(tagger, "inference_config", None)
    if cfg is None:
        return None
    return cfg


def resolve_calibration_values_for_tagger(
    tagger: Any,
    settings: Any,
) -> tuple[CalibrationValues | None, tuple[str, ...]]:
    """Load the saved result and apply it to ``tagger``'s current context.

    Returns ``(values, problems)``; ``values`` is None when there is no saved
    result or it is not valid for the current conditions. Explicit settings are
    never consulted here; they are separated by the caller's injection point.
    """
    existing = load_stored_calibration_text()
    if existing is None:
        return None, ()
    try:
        context = build_calibration_context(settings, tagger=tagger, material_source=None)
        application = apply_calibration(existing, context=context)
    except Exception as exc:  # noqa: BLE001 - never break tagging setup
        write_debug_log(f"calibration: could not apply saved result: {exc!r}")
        return None, (f"{type(exc).__name__}: {exc}",)
    if not application.applied or application.values is None:
        write_debug_log(
            "calibration: saved result is not applied for the current conditions: "
            + "; ".join(application.problems))
        return None, tuple(application.problems)
    write_debug_log(
        f"calibration: applied saved result batch={application.values.batch} "
        f"workers={application.values.workers} provider={context.effective_provider}")
    return application.values, ()


def resolve_effective_pipeline_values(
    tagger: Any,
    settings: dict[str, Any],
) -> tuple[int, int, Any]:
    """Resolve explicit settings + injected CalibrationValues through the engine.

    ``CALIBRATION_VALUES`` is the distinct injection point (a
    ``CalibrationValues`` instance, never merged into the explicit settings).
    """
    import tagger_engine

    og_batch = settings.get("ONNX_BATCH_SIZE", 0)
    og_workers = settings.get("ONNX_PREPROCESS_WORKERS", 0)
    calibration = settings.get("CALIBRATION_VALUES")
    if not isinstance(calibration, tagger_engine.CalibrationValues):
        calibration = None
    cfg = _tagger_inference_config(tagger)
    provider = str(getattr(tagger, "effective_provider", "") or "CPUExecutionProvider")
    provider_class = classify_provider(provider)
    size = getattr(cfg, "input_size", 448) if cfg is not None else 448
    if isinstance(size, bool) or not isinstance(size, int) or size <= 0:
        size = 448
    max_batch = None
    if cfg is not None:
        max_batch = _max_batch_for_provider(getattr(cfg, "max_batch", ()), provider_class)
    fixed_raw = getattr(tagger, "input_batch_dim", None)
    fixed_dim = fixed_raw if (isinstance(fixed_raw, int) and not isinstance(fixed_raw, bool)
                              and fixed_raw > 0) else None
    resolution = tagger_engine.resolve_batch_workers_with_calibration(
        provider_class=provider_class,
        input_size=size,
        batch_setting=og_batch,
        workers_setting=og_workers,
        onnx_threads=_normalized_onnx_threads(settings.get("ONNX_THREADS", 0)),
        logical_cores=os.cpu_count(),
        max_batch=max_batch,
        fixed_batch_dim=fixed_dim,
        calibration=calibration,
    )
    write_debug_log(
        f"calibration injection: batch={resolution.values.batch}({resolution.batch_source}) "
        f"workers={resolution.values.workers}({resolution.workers_source}) "
        f"reason={resolution.reason}")
    batch_value = resolution.values.batch
    workers_value = resolution.values.workers
    return int(batch_value or 1), int(workers_value or 1), resolution


# ---------------------------------------------------------------------------
# Proposal decision and saved-result status
# ---------------------------------------------------------------------------

def proposal_suppressed_for_settings(
    settings: Any,
    *,
    model_type: str = "tagger",
    stored_text: str | None = None,
) -> bool:
    """Whether calibration proposal is suppressed without scanning image counts.

    True for non-tagger models, explicit batch/worker settings, or a valid saved
    result matching the current conditions. Any check failure suppresses the
    proposal instead of blocking the normal start flow.
    """
    if model_type != "tagger":
        return True
    batch_setting = getattr(settings.behavior, "onnx_batch_size", 0)
    workers_setting = getattr(settings.behavior, "onnx_preprocess_workers", 0)
    try:
        if _normalized_positive_setting(batch_setting) or _normalized_positive_setting(workers_setting):
            return True
        if stored_text is None:
            stored_text = load_stored_calibration_text()
        context = build_calibration_context(settings, material_source=None)
        return bool(calibration_proposal_suppressed(
            payload=stored_text,
            context=context,
            batch_setting=batch_setting,
            workers_setting=workers_setting,
        ))
    except Exception as exc:  # noqa: BLE001 - never block the start flow
        write_debug_log(f"calibration: proposal check failed: {exc!r}")
        return True


def propose_calibration(
    settings: Any,
    image_count: int,
    *,
    model_type: str = "tagger",
    stored_text: str | None = None,
) -> bool:
    """True only for a large local-tagger run without saved/explicit values."""
    if model_type != "tagger":
        return False
    if proposal_suppressed_for_settings(
            settings, model_type=model_type, stored_text=stored_text):
        return False
    return int(image_count) >= int(constants.CALIBRATION_PROPOSAL_MIN_IMAGES)


def _normalized_positive_setting(value: Any) -> bool:
    try:
        return int(value) > 0 and not isinstance(value, bool)
    except (TypeError, ValueError):
        return False


def count_target_images(
    settings: Any,
    *,
    selected_path: Path | None = None,
    failed_paths: Sequence[Path] = (),
    stop_at: int | None = None,
) -> int:
    """Count images for the configured target mode, optionally stopping early."""
    input_dir = Path(str(getattr(settings.paths, "input_dir", "") or ""))
    if not str(input_dir) or not input_dir.is_dir():
        return 0
    mode = str(getattr(settings.behavior, "target_mode", "ALL") or "ALL").strip().upper()
    if mode not in ("ALL", "UNPROCESSED", "FAILED", "SELECTED"):
        mode = "ALL"
    exts = {ext.lower() for ext in constants.IMAGE_EXTENSIONS}
    limit = int(stop_at) if isinstance(stop_at, int) and stop_at > 0 else None

    def _has_image_ext(path: Path) -> bool:
        return path.suffix.lower() in exts

    if mode == "SELECTED":
        if selected_path is None:
            return 0
        path = Path(selected_path)
        try:
            return 1 if (path.is_file() and _has_image_ext(path)) else 0
        except OSError:
            return 0
    if mode == "FAILED":
        count = 0
        seen: set[Path] = set()
        for raw in failed_paths:
            path = Path(raw)
            if path in seen:
                continue
            seen.add(path)
            try:
                if not path.is_file() or not _has_image_ext(path):
                    continue
                resolved = path.resolve()
                base = input_dir.resolve()
                if resolved != base and base not in resolved.parents:
                    continue
            except OSError:
                continue
            count += 1
            if limit is not None and count >= limit:
                return count
        return count
    count = 0
    try:
        for root, _dirs, files in os.walk(input_dir):
            for name in files:
                path = Path(root) / name
                if not _has_image_ext(path):
                    continue
                if mode == "UNPROCESSED":
                    try:
                        if path.with_suffix(".txt").is_file():
                            continue
                    except OSError:
                        continue
                count += 1
                if limit is not None and count >= limit:
                    return count
    except OSError:
        return count
    return count


def describe_saved_calibration(settings: Any) -> SavedCalibrationStatus:
    payload, text, parse_problems = load_stored_calibration_payload()
    if text is None:
        return SavedCalibrationStatus(status="none", payload=None, problems=())
    if payload is None:
        return SavedCalibrationStatus(status="invalid", payload=None, problems=parse_problems)
    try:
        context = build_calibration_context(settings, material_source=None)
        problems = tuple(calibration_save_problems(payload, context=context))
    except Exception as exc:  # noqa: BLE001
        problems = (f"{type(exc).__name__}: {exc}",)
    if problems:
        return SavedCalibrationStatus(
            status="invalid", payload=payload, problems=problems,
            batch=payload.get("batch"), workers=payload.get("workers"),
            provider=payload.get("effective_provider"),
            material_source=payload.get("material_source"))
    return SavedCalibrationStatus(
        status="valid", payload=payload, problems=(),
        batch=payload.get("batch"), workers=payload.get("workers"),
        provider=payload.get("effective_provider"),
        material_source=payload.get("material_source"))


# ---------------------------------------------------------------------------
# Material acquisition
# ---------------------------------------------------------------------------

def validate_real_material_dir(real_dir: str | os.PathLike[str] | None) -> str | None:
    """Return an error code when the real-image folder choice is unusable."""
    if real_dir is None:
        return "real_image_folder_required"
    try:
        raw = os.fspath(real_dir)
    except TypeError:
        return "real_image_folder_required"
    if not str(raw).strip():
        return "real_image_folder_required"
    try:
        path = Path(raw)
        if not path.is_dir():
            return "real_image_folder_not_found"
    except OSError:
        return "real_image_folder_not_found"
    return None


def extract_real_material(
    source_dir: str | os.PathLike[str],
    dest_dir: str | os.PathLike[str],
    *,
    max_images: int = CALIBRATION_MAX_REAL_IMAGES,
) -> list[Path]:
    """Copy a deterministic bounded sample of real images into the cache dir."""
    if source_dir is None:
        raise ValueError("real image folder is required")
    try:
        raw_source = os.fspath(source_dir)
    except TypeError:
        raise ValueError("real image folder is required") from None
    if not str(raw_source).strip():
        raise ValueError("real image folder is required")
    src = Path(raw_source)
    if not src.is_dir():
        raise ValueError(f"real image folder not found: {src}")
    exts = {ext.lower() for ext in constants.IMAGE_EXTENSIONS}
    candidates: list[Path] = []
    for root, _dirs, files in os.walk(src):
        for name in files:
            path = Path(root) / name
            if path.suffix.lower() not in exts:
                continue
            try:
                size = path.stat().st_size
            except OSError:
                continue
            if 0 < size <= 64 * 1024 * 1024:
                candidates.append(path)
    candidates.sort(key=lambda p: str(p).lower())
    if not candidates:
        return []
    limit = max(1, int(max_images))
    if len(candidates) <= limit:
        selected = candidates
    else:
        step = (len(candidates) - 1) / (limit - 1) if limit > 1 else 0
        indexes = sorted({round(i * step) for i in range(limit)})
        selected = [candidates[i] for i in indexes]
    dest = Path(dest_dir)
    dest.mkdir(parents=True, exist_ok=True)
    # Clear our own previous extracted samples only.
    for old in dest.glob("real-*"):
        try:
            if old.is_file():
                old.unlink()
        except OSError:
            pass
    out: list[Path] = []
    for index, path in enumerate(selected, start=1):
        target_name = f"real-{index:02d}{path.suffix.lower()}"
        target = dest / target_name
        tmp = dest / (target_name + ".part")
        try:
            shutil.copy2(path, tmp)
            os.replace(tmp, target)
            out.append(target)
        except OSError:
            try:
                tmp.unlink(missing_ok=True)
            except OSError:
                pass
            continue
    return out


def acquire_material(
    material_mode: str,
    *,
    real_dir: str | os.PathLike[str] | None = None,
    progress_callback: Callable[[str, dict[str, Any]], None] | None = None,
) -> tuple[CalibrationMaterialSet | None, float, tuple[str, ...]]:
    """Acquire material and report acquisition time separately."""
    started = time.perf_counter()
    if progress_callback is not None:
        progress_callback("material", {})
    try:
        if material_mode == "real":
            dir_problem = validate_real_material_dir(real_dir)
            if dir_problem is not None:
                elapsed = max(0.0, time.perf_counter() - started)
                message = ("real image folder is required"
                           if dir_problem == "real_image_folder_required"
                           else f"real image folder not found: {real_dir}")
                return None, elapsed, (message,)
            assert real_dir is not None
            paths = extract_real_material(real_dir, calibration_material_dir() / "extracted_real")
            elapsed = max(0.0, time.perf_counter() - started)
            if not paths:
                return None, elapsed, ("no real images found in the selected folder",)
            return CalibrationMaterialSet(
                paths=tuple(paths),
                provenance="extracted_real",
                material_source="original",
                version="real",
                elapsed_s=elapsed,
            ), elapsed, ()
        fetch = fetch_calibration_material(
            manifest_url=CALIBRATION_MATERIAL_URL,
            version=CALIBRATION_MATERIAL_VERSION,
            cache_dir=calibration_material_dir(),
            provenance="generated_test_charts",
        )
        try:
            elapsed = float(fetch.elapsed_s)
            if not math.isfinite(elapsed) or elapsed < 0:
                elapsed = max(0.0, time.perf_counter() - started)
        except (TypeError, ValueError):
            elapsed = max(0.0, time.perf_counter() - started)
        if not fetch.ok or fetch.material is None:
            return None, elapsed, tuple(fetch.problems) or ("calibration material fetch failed",)
        mat = fetch.material
        return CalibrationMaterialSet(
            paths=tuple(Path(p) for p in mat.paths),
            provenance=str(mat.provenance),
            material_source=str(mat.material_source),
            version=str(mat.version),
            elapsed_s=elapsed,
        ), elapsed, ()
    except Exception as exc:  # noqa: BLE001 - material failure falls back to table values
        elapsed = max(0.0, time.perf_counter() - started)
        return None, elapsed, (f"{type(exc).__name__}: {exc}",)


# ---------------------------------------------------------------------------
# Child-process command / job
# ---------------------------------------------------------------------------

def build_calibration_worker_command(job_path: str | os.PathLike[str]) -> list[str]:
    job_arg = str(job_path)
    if getattr(sys, "frozen", False):
        return [os.path.abspath(sys.executable), CALIBRATION_WORKER_FLAG, job_arg]
    script = Path(__file__).resolve().parent / "image_tagger_gui.py"
    return [os.path.abspath(sys.executable), str(script), CALIBRATION_WORKER_FLAG, job_arg]


def _spawn_calibration_child(command: Sequence[str], **kwargs: Any):
    if os.name == "nt" and hasattr(subprocess, "CREATE_NO_WINDOW"):
        try:
            kwargs["creationflags"] = int(kwargs.get("creationflags", 0)) | int(
                subprocess.CREATE_NO_WINDOW)
        except (TypeError, ValueError):
            pass
    return subprocess.Popen(command, **kwargs)


def _fallback_model_path(settings: Any, entry: Any) -> Path:
    if entry is not None and entry.model_id == "pixai-tagger-v0.9":
        return Path(constants.MODEL_PATH)
    return Path(constants.BASE_DIR) / settings.paths.model_dir / settings.paths.model_filename


def _build_job_payload(
    settings: Any,
    image_paths: Sequence[Path],
    entry: Any,
    context: CalibrationContext,
) -> dict[str, Any]:
    return {
        "model_id": str(settings.model.model_id),
        "models_dir": str(constants.MODELS_DIR),
        "resource_root": str(constants.MODELS_RESOURCE_DIR),
        "base_dir": str(constants.WRITABLE_BASE_DIR),
        "fallback_model_path": str(_fallback_model_path(settings, entry)),
        "expected_provider": str(context.effective_provider),
        "onnx_device": str(getattr(settings.behavior, "onnx_device", "auto") or "auto"),
        "onnx_threads": _normalized_onnx_threads(
            getattr(settings.behavior, "onnx_threads", 0)),
        "image_paths": [str(Path(p).resolve()) for p in image_paths],
    }


def _build_context_tagger(settings: Any):
    """Build a tagger once to obtain the real provider/fixed batch dimension.

    This is only a context probe; every measurement (sweep conditions and the
    full confirmation pass) runs in supervised child processes.
    """
    entry = _resolve_model_entry(settings)
    built = _engine_build_tagger(
        str(settings.model.model_id),
        constants.MODELS_DIR,
        device=str(getattr(settings.behavior, "onnx_device", "auto") or "auto"),
        onnx_threads=_normalized_onnx_threads(getattr(settings.behavior, "onnx_threads", 0)),
        resource_root=constants.MODELS_RESOURCE_DIR,
        fallback_model_path=_fallback_model_path(settings, entry),
        get_string=None,
        base_dir=constants.WRITABLE_BASE_DIR,
    )
    return built, entry


def _sweep_grid(context: CalibrationContext, tagger: Any) -> tuple[int, int, int, int]:
    provider_class = classify_provider(context.effective_provider)
    cfg = _tagger_inference_config(tagger)
    size = getattr(cfg, "input_size", 448) if cfg is not None else 448
    if isinstance(size, bool) or not isinstance(size, int) or size <= 0:
        size = 448
    if context.fixed_batch_dim is not None:
        batch_target = context.fixed_batch_dim
    else:
        auto_batch = auto_batch_value(provider_class, size)
        batch_target = auto_batch
        if context.max_batch is not None:
            batch_target = min(batch_target, context.max_batch)
    batch_target = max(1, int(batch_target))
    # About 4 batch steps (1, ..., target) to keep the sweep within the 2-minute budget.
    batch_step = max(1, (batch_target + 1) // 3)
    workers_ceiling = CALIBRATION_WORKERS_CEILING
    workers_step = 1
    return batch_step, workers_step, batch_target, workers_ceiling


def _run_child_condition(
    *,
    job_path: Path,
    result_dir: Path,
    run_id: str,
    batch: int,
    workers: int,
    timeout_s: float,
    cancel_checker: Callable[[], bool] | None,
) -> Any:
    result_path = result_dir / f"result-{run_id}.json"
    return run_supervised_condition(
        run_id=run_id,
        command=build_calibration_worker_command(job_path),
        batch=batch,
        workers=workers,
        result_path=result_path,
        timeout_s=timeout_s,
        terminate_grace_s=CALIBRATION_TERMINATE_GRACE_S,
        recovery_timeout_s=CALIBRATION_RECOVERY_TIMEOUT_S,
        poll_interval_s=CALIBRATION_POLL_INTERVAL_S,
        cancel_checker=cancel_checker,
        cwd=str(constants.BASE_DIR),
        spawn=_spawn_calibration_child,
    )


def _remaining_timeout(
    deadline: float,
    cap: float,
    *,
    now: float | None = None,
    budget: float | None = None,
) -> float | None:
    """Limit a child timeout to the remaining shared measurement budget."""
    moment = time.monotonic() if now is None else float(now)
    remaining = float(deadline) - moment
    if budget is not None:
        # Floating-point deadline arithmetic can exceed the budget by an ulp
        # (e.g. start + 120 - start == 120.00000000000003); clamp it so callers
        # never receive a timeout slightly larger than the shared budget.
        remaining = min(remaining, float(budget))
    if remaining <= 0.0:
        return None
    return max(0.001, min(float(cap), remaining))


def _retention_context_without_tagger(settings: Any, entry: Any) -> CalibrationContext | None:
    try:
        return build_calibration_context(settings, entry=entry, material_source=None)
    except Exception as exc:  # noqa: BLE001 - best-effort early cleanup context
        write_debug_log(f"calibration: could not build early retention context: {exc!r}")
        return None


def _finalize_failure_storage(
    existing_text: str | None,
    context: CalibrationContext | None,
) -> tuple[str, tuple[str, ...]]:
    """Drop invalid/stale saved results on early failure paths when possible."""
    if existing_text is None:
        return "", ()
    if context is None:
        payload, problems = (
            deserialize_calibration(existing_text) if existing_text
            else (None, ["saved calibration is not readable"]))
        if payload is None:
            delete_stored_calibration()
            return "dropped", tuple(problems) or ("saved calibration is not readable",)
        return "", ()
    _, action, problems = _finalize_storage(
        None, context=context, existing_text=existing_text)
    return action, tuple(problems)


def run_calibration(
    settings: Any,
    *,
    material_mode: str = "charts",
    real_dir: str | os.PathLike[str] | None = None,
    cancel_checker: Callable[[], bool] | None = None,
    progress_callback: Callable[[str, dict[str, Any]], None] | None = None,
) -> CalibrationRunResult:
    """Build context, acquire material, sweep in child processes, verify, and save."""
    def _cancelled() -> bool:
        if cancel_checker is None:
            return False
        try:
            return bool(cancel_checker())
        except Exception:  # noqa: BLE001
            return True

    existing_text = load_stored_calibration_text()
    entry = _resolve_model_entry(settings)
    if _cancelled():
        retention = _retention_context_without_tagger(settings, entry)
        action, storage_problems = _finalize_failure_storage(existing_text, retention)
        return CalibrationRunResult(
            status="cancelled", reason="cancelled", payload=None,
            material_elapsed_s=0.0, measurement_elapsed_s=0.0,
            problems=("cancelled",) + storage_problems, storage_action=action)

    # Validate that the model can be built before fetching calibration material.
    built, entry = _build_context_tagger(settings)
    if getattr(built, "tagger", None) is None:
        reason = str(
            getattr(built, "reason", "") or getattr(built, "kind", "")
            or "tagger initialization failed")
        retention = _retention_context_without_tagger(settings, entry)
        action, storage_problems = _finalize_failure_storage(existing_text, retention)
        return CalibrationRunResult(
            status="failed", reason="tagger_init_failed", payload=None,
            material_elapsed_s=0.0, measurement_elapsed_s=0.0,
            problems=(reason,) + storage_problems, storage_action=action)
    tagger = built.tagger
    try:
        # Retention checks ignore material_source so changing the material type
        # does not delete an otherwise valid saved result on failure/cancel.
        retention_context = build_calibration_context(
            settings, entry=entry, tagger=tagger, material_source=None)
        batch_step, workers_step, batch_ceiling, workers_ceiling = _sweep_grid(
            retention_context, tagger)
    finally:
        try:
            tagger.__dict__.pop("session", None)
        except Exception:  # noqa: BLE001, S110 - best-effort session release
            pass
        del tagger
        gc.collect()

    # Acquire material after the context probe; its elapsed time is separate.
    material, material_elapsed, material_problems = acquire_material(
        material_mode, real_dir=real_dir, progress_callback=progress_callback)
    if _cancelled():
        _, action, transition_problems = _finalize_storage(
            None, context=retention_context, existing_text=existing_text)
        return CalibrationRunResult(
            status="cancelled", reason="cancelled", payload=None,
            material_elapsed_s=material_elapsed, measurement_elapsed_s=0.0,
            problems=("cancelled",) + tuple(transition_problems), storage_action=action)
    if material is None:
        _, action, transition_problems = _finalize_storage(
            None, context=retention_context, existing_text=existing_text)
        return CalibrationRunResult(
            status="failed", reason="material_failed", payload=None,
            material_elapsed_s=material_elapsed, measurement_elapsed_s=0.0,
            problems=tuple(material_problems) + tuple(transition_problems),
            storage_action=action)

    save_context = replace(retention_context, material_source=material.material_source)
    if progress_callback is not None:
        progress_callback("material_done", {"seconds": material_elapsed})

    measurement_started = time.monotonic()
    deadline = measurement_started + CALIBRATION_BUDGET_S
    try:
        with tempfile.TemporaryDirectory(
                prefix="calibration-", dir=str(constants.WRITABLE_BASE_DIR)) as tmp:
            work = Path(tmp)
            job_path = work / "job.json"
            job_payload = _build_job_payload(settings, material.paths, entry, save_context)
            job_path.write_text(json.dumps(job_payload, ensure_ascii=False), encoding="utf-8")
            result_dir = work / "results"
            result_dir.mkdir(parents=True, exist_ok=True)
            base_run = uuid.uuid4().hex

            def measure(condition: Any) -> Any:
                if progress_callback is not None:
                    progress_callback(
                        "measure",
                        {"batch": condition.batch, "workers": condition.workers})
                timeout = _remaining_timeout(
                    deadline, CALIBRATION_CONDITION_TIMEOUT_S, budget=CALIBRATION_BUDGET_S)
                if timeout is None:
                    return {"batch": condition.batch, "workers": condition.workers,
                            "failed": True}
                run_id = f"{base_run}-m-{condition.batch}x{condition.workers}"
                return _run_child_condition(
                    job_path=job_path,
                    result_dir=result_dir,
                    run_id=run_id,
                    batch=condition.batch,
                    workers=condition.workers,
                    timeout_s=timeout,
                    cancel_checker=cancel_checker,
                )

            sweep = run_calibration_sweep(
                measure=measure,
                context=save_context,
                material_source=material.material_source,
                batch_step=batch_step,
                workers_step=workers_step,
                batch_ceiling=batch_ceiling,
                workers_ceiling=workers_ceiling,
                budget_s=CALIBRATION_BUDGET_S,
                knee_fraction=CALIBRATION_KNEE_FRACTION,
                max_batch=save_context.max_batch,
                fixed_batch_dim=save_context.fixed_batch_dim,
                composition="measured",
                full_verification=False,
                cancel_checker=cancel_checker,
            )
            if sweep.status != "ok" or sweep.payload is None:
                measurement_elapsed = max(0.0, time.monotonic() - measurement_started)
                status = "cancelled" if sweep.status == "cancelled" else (
                    "undetermined" if sweep.status in ("undetermined", "rejected") else "failed")
                _, action, transition_problems = _finalize_storage(
                    None, context=retention_context, existing_text=existing_text)
                return CalibrationRunResult(
                    status=status, reason=str(sweep.reason or sweep.status),
                    payload=None,
                    material_elapsed_s=material_elapsed,
                    measurement_elapsed_s=measurement_elapsed,
                    problems=tuple(sweep.problems) + tuple(transition_problems),
                    storage_action=action)

            selected = sweep.selection.values
            if selected is None or selected.batch is None or selected.workers is None:
                measurement_elapsed = max(0.0, time.monotonic() - measurement_started)
                _, action, transition_problems = _finalize_storage(
                    None, context=retention_context, existing_text=existing_text)
                return CalibrationRunResult(
                    status="undetermined", reason="no_selection", payload=None,
                    material_elapsed_s=material_elapsed,
                    measurement_elapsed_s=measurement_elapsed,
                    problems=tuple(transition_problems), storage_action=action)

            verify_timeout = _remaining_timeout(
                deadline, CALIBRATION_VERIFY_TIMEOUT_S, budget=CALIBRATION_BUDGET_S)
            if verify_timeout is None:
                measurement_elapsed = max(0.0, time.monotonic() - measurement_started)
                _, action, transition_problems = _finalize_storage(
                    None, context=retention_context, existing_text=existing_text)
                return CalibrationRunResult(
                    status="undetermined", reason="budget_exceeded", payload=None,
                    material_elapsed_s=material_elapsed,
                    measurement_elapsed_s=measurement_elapsed,
                    problems=("measurement budget exhausted before full verification",)
                    + tuple(transition_problems),
                    storage_action=action)
            if progress_callback is not None:
                progress_callback(
                    "verify",
                    {"batch": selected.batch, "workers": selected.workers})
            verify_run = f"{base_run}-v-{selected.batch}x{selected.workers}"
            verify = _run_child_condition(
                job_path=job_path,
                result_dir=result_dir,
                run_id=verify_run,
                batch=int(selected.batch),
                workers=int(selected.workers),
                timeout_s=verify_timeout,
                cancel_checker=cancel_checker,
            )
            measurement_elapsed = max(0.0, time.monotonic() - measurement_started)
            if verify.status == "cancelled" or _cancelled():
                _, action, transition_problems = _finalize_storage(
                    None, context=retention_context, existing_text=existing_text)
                return CalibrationRunResult(
                    status="cancelled", reason="cancelled", payload=None,
                    material_elapsed_s=material_elapsed,
                    measurement_elapsed_s=measurement_elapsed,
                    problems=tuple(verify.problems) + tuple(transition_problems),
                    storage_action=action)
            if not verify.adopted:
                _, action, transition_problems = _finalize_storage(
                    None, context=retention_context, existing_text=existing_text)
                problems = tuple(verify.problems) or ("full verification failed",)
                return CalibrationRunResult(
                    status="failed", reason="full_verification_failed", payload=None,
                    material_elapsed_s=material_elapsed,
                    measurement_elapsed_s=measurement_elapsed,
                    problems=problems + tuple(transition_problems),
                    storage_action=action)

            composition = (
                "synthetic" if material.provenance == "generated_test_charts" else "measured")
            try:
                final_payload = make_calibration_payload(
                    app=save_context.app,
                    model_identity=save_context.model_identity,
                    effective_provider=save_context.effective_provider,
                    onnx_threads=save_context.onnx_threads,
                    material_source=material.material_source,
                    batch=int(selected.batch),
                    workers=int(selected.workers),
                    composition=composition,
                    full_verification=True,
                )
            except ValueError as exc:
                _, action, transition_problems = _finalize_storage(
                    None, context=retention_context, existing_text=existing_text)
                return CalibrationRunResult(
                    status="failed", reason="invalid_payload", payload=None,
                    material_elapsed_s=material_elapsed,
                    measurement_elapsed_s=measurement_elapsed,
                    problems=(str(exc),) + tuple(transition_problems),
                    storage_action=action)
            save_problems = calibration_save_problems(final_payload, context=save_context)
            if save_problems:
                _, action, transition_problems = _finalize_storage(
                    None, context=retention_context, existing_text=existing_text)
                return CalibrationRunResult(
                    status="failed", reason="not_saveable", payload=None,
                    material_elapsed_s=material_elapsed,
                    measurement_elapsed_s=measurement_elapsed,
                    problems=tuple(save_problems) + tuple(transition_problems),
                    storage_action=action)
            stored_payload, action, write_problems = _finalize_storage(
                final_payload, context=save_context, existing_text=existing_text)
            if stored_payload is None or write_problems:
                return CalibrationRunResult(
                    status="failed", reason="save_failed", payload=None,
                    material_elapsed_s=material_elapsed,
                    measurement_elapsed_s=measurement_elapsed,
                    problems=tuple(write_problems), storage_action=action)
            return CalibrationRunResult(
                status="ok", reason="ok", payload=stored_payload,
                material_elapsed_s=material_elapsed,
                measurement_elapsed_s=measurement_elapsed,
                storage_action=action)
    except Exception as exc:  # noqa: BLE001 - calibration failure must never break the run
        measurement_elapsed = max(0.0, time.monotonic() - measurement_started)
        _, action, transition_problems = _finalize_storage(
            None, context=retention_context, existing_text=existing_text)
        return CalibrationRunResult(
            status="failed", reason="exception", payload=None,
            material_elapsed_s=material_elapsed,
            measurement_elapsed_s=measurement_elapsed,
            problems=(f"{type(exc).__name__}: {exc}",) + tuple(transition_problems),
            storage_action=action)


__all__ = [
    "CALIBRATION_BUDGET_S",
    "CALIBRATION_KNEE_FRACTION",
    "CALIBRATION_MATERIAL_URL",
    "CALIBRATION_MATERIAL_VERSION",
    "CALIBRATION_WORKER_FLAG",
    "CalibrationMaterialSet",
    "CalibrationRunResult",
    "SavedCalibrationStatus",
    "acquire_material",
    "build_calibration_context",
    "build_calibration_worker_command",
    "calibration_material_dir",
    "calibration_store_path",
    "count_target_images",
    "delete_stored_calibration",
    "describe_saved_calibration",
    "extract_real_material",
    "load_stored_calibration_payload",
    "load_stored_calibration_text",
    "proposal_suppressed_for_settings",
    "propose_calibration",
    "resolve_calibration_values_for_tagger",
    "resolve_effective_pipeline_values",
    "run_calibration",
    "validate_real_material_dir",
]
