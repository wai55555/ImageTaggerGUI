"""Calibration measurement child process.

Invoked as ``image_tagger_gui.py --calibration-worker <job.json>`` (or the
frozen executable with the same flag) from ``calibration_core``'s supervisor.
The child builds the tagger, runs the tagging pipeline over the calibration
material at the condition supplied through the supervision environment, and
writes only a validated supervision result file. No Qt imports and no file
writes outside that result file.
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path
from typing import Any

_ENV_RUN_ID = "TAGGER_ENGINE_CALIBRATION_RUN_ID"
_ENV_RESULT_PATH = "TAGGER_ENGINE_CALIBRATION_RESULT_PATH"
_ENV_BATCH = "TAGGER_ENGINE_CALIBRATION_BATCH"
_ENV_WORKERS = "TAGGER_ENGINE_CALIBRATION_WORKERS"


def _write_failure(result_path: str | None, run_id: str | None,
                   batch: Any, workers: Any, message: str) -> bool:
    if not result_path or not run_id:
        return False
    try:
        from tagger_engine import write_supervision_result

        write_supervision_result(
            result_path,
            run_id=run_id,
            batch=int(batch),
            workers=int(workers),
            status="failed",
            throughput=None,
            error=message or "calibration measurement failed",
        )
        return True
    except Exception:  # noqa: BLE001 - failure reporting is best-effort
        return False


def _thresholds_for_entry(entry: Any) -> tuple[dict[Any, float], dict[Any, int]]:
    from tagger_engine import seed_thresholds_limits
    from tagger_engine.registry import config_mapping

    ui_cfg = config_mapping(getattr(entry, "config", None), "ui") if entry is not None else {}
    thresholds, limits = seed_thresholds_limits(ui_cfg, as_enum=True)
    return thresholds, limits


def _default_build_tagger(job: dict[str, Any]) -> tuple[Any, Any, Any]:
    from tagger_engine import build_tagger

    built = build_tagger(
        str(job["model_id"]),
        Path(job["models_dir"]),
        device=str(job.get("onnx_device", "auto") or "auto"),
        onnx_threads=int(job.get("onnx_threads", 0) or 0),
        resource_root=Path(job["resource_root"]) if job.get("resource_root") else None,
        fallback_model_path=(
            Path(job["fallback_model_path"]) if job.get("fallback_model_path") else None),
        get_string=None,
        base_dir=Path(job["base_dir"]) if job.get("base_dir") else None,
    )
    return built.tagger, built.entry, built


def _default_run_pipeline(
    tagger: Any,
    image_paths: list[Path],
    *,
    thresholds: Any,
    max_tags: Any,
    batch: int,
    workers: int,
    onnx_threads: int,
) -> Any:
    from tagger_engine import PipelineHooks, run_tagging

    def _write_noop(ctx: Any, tag_result: Any, account: Any) -> tuple[str, Any]:
        # No output files are created: the calibration measures inference and
        # preprocessing only, never writes .txt files.
        return "unchanged", None

    hooks = PipelineHooks(
        output_path_for=lambda path: path.with_suffix(".txt"),
        relative_path_for=lambda path: path.name,
        exists_fn=lambda _path: False,
        write_fn=_write_noop,
        mode="overwrite",
    )
    return run_tagging(
        tagger,
        image_paths,
        thresholds=thresholds,
        max_tags=max_tags,
        batch_setting=int(batch),
        workers_setting=int(workers),
        onnx_threads_setting=int(onnx_threads),
        hooks=hooks,
        progress_cb=None,
        stop_checker=None,
        failed_paths=[],
        stats={},
    )


def execute_calibration_job(
    job_path: str | os.PathLike[str],
    *,
    env: dict[str, str] | None = None,
    build_tagger_fn=None,
    run_pipeline_fn=None,
    clock=time.perf_counter,
) -> int:
    """Execute one supervised measurement and write its result file."""
    env_map = os.environ if env is None else env
    run_id = env_map.get(_ENV_RUN_ID)
    result_path = env_map.get(_ENV_RESULT_PATH)
    batch_raw = env_map.get(_ENV_BATCH)
    workers_raw = env_map.get(_ENV_WORKERS)
    try:
        batch = int(str(batch_raw))
        workers = int(str(workers_raw))
    except (TypeError, ValueError):
        batch = workers = 0
    try:
        job = json.loads(Path(job_path).read_text(encoding="utf-8"))
        if not isinstance(job, dict):
            raise TypeError("calibration job is not a JSON object")
        image_paths = [Path(p) for p in job.get("image_paths", [])]
        if not image_paths:
            raise ValueError("calibration job has no image paths")
        if not run_id or not result_path or batch <= 0 or workers <= 0:
            raise ValueError("supervision environment is incomplete")
        builder = build_tagger_fn or _default_build_tagger
        built = builder(job)
        if isinstance(built, tuple) and len(built) == 3:
            tagger, entry, build_result = built
        elif isinstance(built, tuple) and len(built) == 2:
            tagger, entry = built
            build_result = None
        else:
            raise ValueError("tagger builder returned an unexpected value")
        if tagger is None:
            reason = ""
            if build_result is not None:
                reason = str(getattr(build_result, "reason", "") or getattr(build_result, "kind", ""))
            _write_failure(result_path, run_id, batch, workers, reason or "tagger initialization failed")
            return 0
        expected_provider = str(job.get("expected_provider", "") or "").strip()
        if not expected_provider:
            raise ValueError("calibration job has no expected provider")
        actual_provider = str(getattr(tagger, "effective_provider", "") or "")
        if actual_provider != expected_provider:
            _write_failure(
                result_path, run_id, batch, workers,
                f"calibration provider mismatch: expected {expected_provider}, "
                f"got {actual_provider or 'unknown'}")
            return 0
        thresholds, max_tags = _thresholds_for_entry(entry)
        runner = run_pipeline_fn or _default_run_pipeline
        started = clock()
        result = runner(
            tagger,
            image_paths,
            thresholds=thresholds,
            max_tags=max_tags,
            batch=batch,
            workers=workers,
            onnx_threads=int(job.get("onnx_threads", 0) or 0),
        )
        elapsed = max(0.0, float(clock()) - float(started))
        total = int(getattr(result, "total", 0) or 0)
        errors = int(getattr(result, "errors", 0) or 0)
        stopped_at = getattr(result, "stopped_at", None)
        if errors or stopped_at is not None or total != len(image_paths):
            _write_failure(
                result_path, run_id, batch, workers,
                f"measurement failed: total={total} expected={len(image_paths)} "
                f"errors={errors} stopped_at={stopped_at!r}")
            return 0
        if elapsed <= 0.0:
            _write_failure(result_path, run_id, batch, workers, "measurement clock was not positive")
            return 0
        throughput = float(len(image_paths)) / elapsed
        from tagger_engine import write_supervision_result

        write_supervision_result(
            result_path,
            run_id=run_id,
            batch=batch,
            workers=workers,
            status="ok",
            throughput=throughput,
        )
        return 0
    except Exception as exc:  # noqa: BLE001 - always try to report a structured failure
        if not _write_failure(result_path, run_id, batch, workers,
                              f"{type(exc).__name__}: {exc}"):
            return 2
        return 0


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if len(args) != 1:
        return 2
    return execute_calibration_job(args[0])


if __name__ == "__main__":
    raise SystemExit(main())
