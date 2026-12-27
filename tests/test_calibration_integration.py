"""Tests for the ImageTaggerGUI calibration integration (tagger_engine 0.5 Layer B)."""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import pytest
from tagger_engine import (
    CalibrationContext,
    CalibrationValues,
    InferenceConfig,
    SupervisionResult,
    calibration_payload_problems,
    deserialize_calibration,
    make_calibration_payload,
    supervision_payload_problems,
)
from tagger_engine.registry import get_model_entry

import calibration_core as C
import constants


@pytest.fixture(autouse=True)
def _isolated_calibration_paths(monkeypatch, tmp_path):
    monkeypatch.setattr(constants, "CALIBRATION_STORE_PATH", tmp_path / "calibration.json")
    monkeypatch.setattr(constants, "CALIBRATION_MATERIAL_DIR", tmp_path / "material")
    return tmp_path


def _entry(model_id="camie_tagger_v2"):
    entry = get_model_entry(model_id, constants.model_roots(), constants.pixai_model_dir())
    assert entry is not None
    return entry


def _settings(*, batch=0, workers=0, threads=0, model_id="camie_tagger_v2", input_dir=None):
    return SimpleNamespace(
        model=SimpleNamespace(model_id=model_id),
        behavior=SimpleNamespace(
            onnx_threads=threads,
            onnx_batch_size=batch,
            onnx_preprocess_workers=workers,
            onnx_device="cpu",
            target_mode="ALL",
        ),
        paths=SimpleNamespace(
            input_dir=str(input_dir or ""),
            model_dir="pixai-tagger-v0.9",
            model_filename="model.onnx",
        ),
    )


def _fake_tagger(provider="CPUExecutionProvider", fixed_dim=None):
    return SimpleNamespace(
        effective_provider=provider,
        input_batch_dim=fixed_dim,
        inference_config=InferenceConfig(
            input_size=448, max_batch=(("cpu", 4), ("gpu", 4))),
        session=object(),
    )


def _valid_payload(context: CalibrationContext, *, batch=3, workers=2,
                   source="synthetic", composition="synthetic", full_verification=True):
    return make_calibration_payload(
        app=context.app,
        model_identity=context.model_identity,
        effective_provider=context.effective_provider,
        onnx_threads=context.onnx_threads,
        material_source=source,
        batch=batch,
        workers=workers,
        composition=composition,
        full_verification=full_verification,
    )


def _save_payload(payload, context):
    from tagger_engine import serialize_calibration
    from tagger_engine.text_io import atomic_write_text

    text = serialize_calibration(payload, context=context)
    atomic_write_text(C.calibration_store_path(), text, fsync=False, verify=False)


# --- context / apply / injection -------------------------------------------

def test_saved_calibration_applies_to_auto_items_without_touching_explicit():
    settings = _settings()
    tagger = _fake_tagger()
    ctx = C.build_calibration_context(settings, entry=_entry(), tagger=tagger)
    _save_payload(_valid_payload(ctx, batch=3, workers=2), ctx)

    values, problems = C.resolve_calibration_values_for_tagger(tagger, settings)
    assert problems == ()
    assert values == CalibrationValues(batch=3, workers=2)
    # Explicit settings remain untouched (and are never rewritten).
    assert settings.behavior.onnx_batch_size == 0
    assert settings.behavior.onnx_preprocess_workers == 0

    batch, workers, resolution = C.resolve_effective_pipeline_values(
        tagger,
        {"ONNX_BATCH_SIZE": 0, "ONNX_PREPROCESS_WORKERS": 0,
         "ONNX_THREADS": 0, "CALIBRATION_VALUES": values},
    )
    assert (batch, workers) == (3, 2)
    assert resolution.batch_source == "calibration"
    assert resolution.workers_source == "calibration"

    # Explicit items are not overwritten by calibration; the automatic item still uses it.
    batch2, workers2, resolution2 = C.resolve_effective_pipeline_values(
        tagger,
        {"ONNX_BATCH_SIZE": 4, "ONNX_PREPROCESS_WORKERS": 0,
         "ONNX_THREADS": 0, "CALIBRATION_VALUES": values},
    )
    assert batch2 == 4 and resolution2.batch_source == "explicit"
    assert workers2 == 2 and resolution2.workers_source == "calibration"


def test_saved_calibration_invalidated_when_conditions_change():
    settings = _settings()
    tagger = _fake_tagger()
    ctx = C.build_calibration_context(settings, entry=_entry(), tagger=tagger)
    _save_payload(_valid_payload(ctx), ctx)
    assert C.resolve_calibration_values_for_tagger(tagger, settings)[0] is not None

    # Effective provider change
    assert C.resolve_calibration_values_for_tagger(_fake_tagger("DmlExecutionProvider"), settings)[0] is None
    # onnx_threads change
    assert C.resolve_calibration_values_for_tagger(tagger, _settings(threads=4))[0] is None
    # model identity change (different model config)
    other_settings = _settings(model_id="haruka_tagger")
    other_entry = _entry("haruka_tagger")
    assert C.resolve_calibration_values_for_tagger(
        _fake_tagger(), other_settings)[0] is None
    assert C.build_calibration_context(
        other_settings, entry=other_entry, tagger=_fake_tagger()).model_identity != ctx.model_identity


def test_proposal_only_for_large_run_without_saved_or_explicit(monkeypatch):
    settings = _settings()
    tagger = _fake_tagger()
    entry = _entry()
    ctx = C.build_calibration_context(settings, entry=entry, tagger=tagger)
    monkeypatch.setattr(C, "_predicted_effective_provider", lambda _s: "CPUExecutionProvider")
    assert C.propose_calibration(settings, constants.CALIBRATION_PROPOSAL_MIN_IMAGES - 1) is False
    assert C.propose_calibration(settings, constants.CALIBRATION_PROPOSAL_MIN_IMAGES) is True
    # explicit settings suppress the proposal without a count scan
    assert C.proposal_suppressed_for_settings(_settings(batch=2)) is True
    assert C.propose_calibration(
        _settings(batch=2), constants.CALIBRATION_PROPOSAL_MIN_IMAGES) is False
    assert C.propose_calibration(
        _settings(workers=2), constants.CALIBRATION_PROPOSAL_MIN_IMAGES) is False
    # a valid saved result for current conditions suppresses it
    _save_payload(_valid_payload(ctx), ctx)
    assert C.proposal_suppressed_for_settings(settings) is True
    assert C.propose_calibration(settings, constants.CALIBRATION_PROPOSAL_MIN_IMAGES) is False
    # condition change invalidates the saved result -> proposal reappears
    assert C.propose_calibration(
        _settings(threads=4), constants.CALIBRATION_PROPOSAL_MIN_IMAGES) is True
    # non-tagger models are never offered calibration
    assert C.propose_calibration(
        settings, constants.CALIBRATION_PROPOSAL_MIN_IMAGES, model_type="captioner") is False


# --- storage transitions / run_calibration ---------------------------------

class _FakeMaterial:
    def __init__(self, paths, provenance="generated_test_charts", source="synthetic", elapsed=1.5):
        self.paths = tuple(paths)
        self.provenance = provenance
        self.material_source = source
        self.version = "a3"
        self.elapsed_s = elapsed


def _fake_supervision(run_id, batch, workers, *, ok=True, throughput=None):
    if not ok:
        return SupervisionResult(
            run_id=run_id, batch=batch, workers=workers, status="failed",
            payload={"schema_version": 1, "run_id": run_id, "batch": batch,
                     "workers": workers, "complete": True, "status": "failed",
                     "throughput": None, "error": "boom"},
            problems=("boom",), returncode=0, recovered=True)
    tp = float(throughput if throughput is not None else (batch * 10 + workers))
    payload = {
        "schema_version": 1, "run_id": run_id, "batch": batch, "workers": workers,
        "complete": True, "status": "ok", "throughput": tp,
    }
    return SupervisionResult(
        run_id=run_id, batch=batch, workers=workers, status="ok", payload=payload,
        problems=(), returncode=0, recovered=True)


def _setup_run(monkeypatch, tmp_path, *, verify_ok=True, material_ok=True,
               material_source="synthetic", provenance="generated_test_charts",
               verify_cancel=False, sweep_cancel_flag=None, timeouts=None,
               job_providers=None, acquire_calls=None, build_calls=None):
    settings = _settings()
    entry = _entry()
    tagger = _fake_tagger()
    chart = tmp_path / "chart.png"
    chart.write_bytes(b"x")

    def fake_acquire(mode, *, real_dir=None, progress_callback=None):
        if acquire_calls is not None:
            acquire_calls.append(mode)
        if progress_callback:
            progress_callback("material", {})
        if not material_ok:
            return None, 2.25, ("fetch failed",)
        mat = _FakeMaterial(
            [chart], provenance=provenance, source=material_source, elapsed=1.25)
        return mat, 1.25, ()

    def fake_build(_settings):
        if build_calls is not None:
            build_calls.append(_settings)
        return SimpleNamespace(tagger=tagger), entry

    seen_conditions = []

    def fake_supervise(*, run_id, command, batch, workers, result_path,
                       timeout_s, terminate_grace_s, recovery_timeout_s,
                       poll_interval_s, cancel_checker=None, cwd=None, spawn=None):
        assert command[1].endswith("image_tagger_gui.py") or getattr(sys, "frozen", False)
        seen_conditions.append((batch, workers, run_id))
        if timeouts is not None:
            timeouts.append(float(timeout_s))
        if job_providers is not None:
            try:
                job = json.loads(Path(command[-1]).read_text(encoding="utf-8"))
                job_providers.append(job.get("expected_provider"))
            except OSError:
                job_providers.append(None)
        if "-v-" in run_id:
            if verify_cancel:
                return SupervisionResult(
                    run_id=run_id, batch=batch, workers=workers, status="cancelled",
                    payload=None, problems=("cancelled",), returncode=None, recovered=True)
            return _fake_supervision(run_id, batch, workers, ok=verify_ok)
        if sweep_cancel_flag is not None:
            sweep_cancel_flag[0] = True
        return _fake_supervision(run_id, batch, workers,
                                 throughput=float(batch * 10 + workers))

    monkeypatch.setattr(C, "acquire_material", fake_acquire)
    monkeypatch.setattr(C, "_build_context_tagger", fake_build)
    monkeypatch.setattr(C, "run_supervised_condition", fake_supervise)
    monkeypatch.setattr(C, "CALIBRATION_BUDGET_S", 120.0)
    return settings, tagger, entry, seen_conditions

def test_run_calibration_sweeps_supervises_verifies_saves_and_reports_times(monkeypatch, tmp_path):
    timeouts: list[float] = []
    job_providers: list[str | None] = []
    settings, _tagger, _entry_obj, seen = _setup_run(
        monkeypatch, tmp_path, timeouts=timeouts, job_providers=job_providers)
    result = C.run_calibration(settings, material_mode="charts")
    assert result.status == "ok", result
    assert job_providers and all(p == "CPUExecutionProvider" for p in job_providers)
    assert timeouts and all(t <= C.CALIBRATION_BUDGET_S for t in timeouts)
    assert result.payload is not None
    assert result.payload["composition"] == "synthetic"
    assert result.payload["full_verification"] is True
    assert result.payload["material_source"] == "synthetic"
    assert result.material_elapsed_s == pytest.approx(1.25)
    assert result.measurement_elapsed_s >= 0.0
    # The full verification pass is also executed through the supervisor.
    assert any("-v-" in rid for _batch, _workers, rid in seen)
    assert len(seen) > 1
    text = C.load_stored_calibration_text()
    assert text is not None
    loaded, problems = deserialize_calibration(text)
    assert problems == [] and loaded == result.payload
    assert calibration_payload_problems(loaded) == []


def test_run_calibration_failure_keeps_old_only_when_conditions_match(monkeypatch, tmp_path):
    settings, tagger, entry, _seen = _setup_run(monkeypatch, tmp_path)
    ctx = C.build_calibration_context(settings, entry=entry, tagger=tagger)
    old = _valid_payload(ctx, batch=2, workers=1)
    _save_payload(old, ctx)

    # Same conditions: recalibration failure keeps the old valid result.
    monkeypatch.setattr(
        C, "run_supervised_condition",
        lambda **kw: _fake_supervision(
            kw["run_id"], kw["batch"], kw["workers"], ok=False))
    failed = C.run_calibration(settings, material_mode="charts")
    assert failed.status in ("failed", "undetermined")
    assert C.load_stored_calibration_payload()[0] == old

    # Changed conditions: failure drops the now-invalid old result.
    changed = _settings(threads=4)
    failed2 = C.run_calibration(changed, material_mode="charts")
    assert failed2.status in ("failed", "undetermined")
    assert C.load_stored_calibration_payload()[0] is None


def test_run_calibration_material_failure_or_cancel_never_saves(monkeypatch, tmp_path):
    settings, _tagger, _entry_obj, _seen = _setup_run(monkeypatch, tmp_path, material_ok=False)
    res = C.run_calibration(settings, material_mode="charts")
    assert res.status == "failed" and res.reason == "material_failed"
    assert res.payload is None
    assert res.material_elapsed_s == pytest.approx(2.25)
    assert res.measurement_elapsed_s == 0.0
    assert C.load_stored_calibration_payload()[0] is None

    settings2, _t, _e, _s = _setup_run(monkeypatch, tmp_path)
    res2 = C.run_calibration(settings2, material_mode="charts",
                             cancel_checker=lambda: True)
    assert res2.status == "cancelled"
    assert res2.payload is None
    assert C.load_stored_calibration_payload()[0] is None


# --- material ---------------------------------------------------------------

def test_extract_real_material_is_bounded_deterministic_and_measured(tmp_path):
    src = tmp_path / "src"
    src.mkdir()
    for i in range(25):
        suffix = [".png", ".jpg", ".webp"][i % 3]
        (src / f"img-{i:02d}{suffix}").write_bytes(b"data")
    dest = tmp_path / "out"
    first = C.extract_real_material(src, dest, max_images=5)
    second = C.extract_real_material(src, dest, max_images=5)
    assert len(first) == 5
    assert [p.name for p in first] == [p.name for p in second]
    assert all(p.is_file() for p in first)
    assert len(list(dest.glob("real-*"))) == 5

    material, elapsed, problems = C.acquire_material(
        "real", real_dir=str(src))
    assert problems == ()
    assert material is not None
    assert material.provenance == "extracted_real"
    assert material.material_source == "original"
    assert len(material.paths) == C.CALIBRATION_MAX_REAL_IMAGES
    assert material.elapsed_s == pytest.approx(elapsed)
    assert elapsed >= 0.0


def test_chart_fetch_time_is_reported_separately(monkeypatch, tmp_path):
    chart = tmp_path / "chart.png"
    chart.write_bytes(b"x")

    class _Fetch:
        status = "ok"
        material = _FakeMaterial([chart], elapsed=4.75)
        elapsed_s = 4.75
        problems = ()
        ok = True

    monkeypatch.setattr(C, "fetch_calibration_material", lambda **kwargs: _Fetch())
    material, elapsed, problems = C.acquire_material("charts")
    assert problems == () and material is not None
    assert elapsed == pytest.approx(4.75)
    assert material.elapsed_s == pytest.approx(4.75)
    assert material.material_source == "synthetic"


# --- child process ----------------------------------------------------------

def test_calibration_child_writes_valid_supervision_result(tmp_path, monkeypatch):
    import calibration_child as CHILD

    image = tmp_path / "chart.png"
    image.write_bytes(b"x")
    job = tmp_path / "job.json"
    job.write_text(json.dumps({
        "model_id": "fake", "image_paths": [str(image)],
        "expected_provider": "CPUExecutionProvider",
        "onnx_threads": 3, "onnx_device": "cpu",
    }), encoding="utf-8")
    result_path = tmp_path / "result.json"
    env = {
        "TAGGER_ENGINE_CALIBRATION_RUN_ID": "run-1",
        "TAGGER_ENGINE_CALIBRATION_RESULT_PATH": str(result_path),
        "TAGGER_ENGINE_CALIBRATION_BATCH": "2",
        "TAGGER_ENGINE_CALIBRATION_WORKERS": "3",
    }
    calls = []

    class _Result:
        total = 1
        errors = 0
        stopped_at = None

    def fake_runner(tagger, image_paths, *, thresholds, max_tags, batch, workers, onnx_threads):
        calls.append((len(image_paths), batch, workers, onnx_threads))
        return _Result()

    rc = CHILD.execute_calibration_job(
        job, env=env,
        build_tagger_fn=lambda _job: (_fake_tagger(), SimpleNamespace(config={"ui": {}}), None),
        run_pipeline_fn=fake_runner,
        clock=iter([1.0, 1.5, 1.5, 2.0, 2.5]).__next__,
    )
    assert rc == 0
    payload = json.loads(result_path.read_text(encoding="utf-8"))
    assert supervision_payload_problems(payload) == []
    assert payload["status"] == "ok"
    assert payload["throughput"] == pytest.approx(2.0)
    assert calls == [(1, 2, 3, 3)] or calls[0][1:] == (2, 3, 3)

    # Failed measurement is reported as a supervision failure, not ok.
    result_path2 = tmp_path / "result2.json"
    env2 = dict(env, TAGGER_ENGINE_CALIBRATION_RESULT_PATH=str(result_path2),
                TAGGER_ENGINE_CALIBRATION_RUN_ID="run-2")

    class _FailedResult:
        total = 1
        errors = 1
        stopped_at = None

    rc2 = CHILD.execute_calibration_job(
        job, env=env2,
        build_tagger_fn=lambda _job: (_fake_tagger(), SimpleNamespace(config={"ui": {}}), None),
        run_pipeline_fn=lambda *a, **k: _FailedResult(),
    )
    assert rc2 == 0
    payload2 = json.loads(result_path2.read_text(encoding="utf-8"))
    assert payload2["status"] == "failed"
    assert "error" in payload2


def test_calibration_child_rejects_provider_fallback(tmp_path):
    import calibration_child as CHILD

    image = tmp_path / "chart.png"
    image.write_bytes(b"x")
    job = tmp_path / "job.json"
    job.write_text(json.dumps({
        "model_id": "fake", "image_paths": [str(image)],
        "expected_provider": "DmlExecutionProvider",
        "onnx_threads": 0, "onnx_device": "auto",
    }), encoding="utf-8")
    result_path = tmp_path / "result.json"
    env = {
        "TAGGER_ENGINE_CALIBRATION_RUN_ID": "run-provider",
        "TAGGER_ENGINE_CALIBRATION_RESULT_PATH": str(result_path),
        "TAGGER_ENGINE_CALIBRATION_BATCH": "2",
        "TAGGER_ENGINE_CALIBRATION_WORKERS": "1",
    }
    calls = []

    def runner(*args, **kwargs):
        calls.append(True)
        raise AssertionError("pipeline must not run on provider mismatch")

    rc = CHILD.execute_calibration_job(
        job, env=env,
        build_tagger_fn=lambda _job: (
            _fake_tagger("CPUExecutionProvider"), SimpleNamespace(config={"ui": {}}), None),
        run_pipeline_fn=runner,
    )
    assert rc == 0
    payload = json.loads(result_path.read_text(encoding="utf-8"))
    assert payload["status"] == "failed"
    assert "provider mismatch" in payload["error"]
    assert calls == []


def test_calibration_worker_command_source_and_frozen(monkeypatch, tmp_path):
    cmd = C.build_calibration_worker_command(tmp_path / "job.json")
    assert C.CALIBRATION_WORKER_FLAG in cmd
    assert cmd[-1].endswith("job.json")
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(sys, "executable", "/opt/app/ImageTaggerGUI.exe")
    cmd2 = C.build_calibration_worker_command(tmp_path / "job.json")
    assert cmd2[0].endswith("ImageTaggerGUI.exe")
    assert cmd2[1] == C.CALIBRATION_WORKER_FLAG


# --- review regression tests -----------------------------------------------

@pytest.mark.parametrize("failure_mode", [
    "material_failure", "verify_failure", "sweep_cancel", "verify_cancel",
])
def test_material_source_change_failure_keeps_old_valid_result(
        monkeypatch, tmp_path, failure_mode):
    cancel_flag = [False]
    kwargs = {}
    cancel_checker = None
    if failure_mode == "material_failure":
        kwargs["material_ok"] = False
    elif failure_mode == "verify_failure":
        kwargs["verify_ok"] = False
    elif failure_mode == "sweep_cancel":
        kwargs["sweep_cancel_flag"] = cancel_flag
        cancel_checker = lambda: cancel_flag[0]
    else:
        kwargs["verify_cancel"] = True
    settings, tagger, entry, _seen = _setup_run(
        monkeypatch, tmp_path,
        material_source="original", provenance="extracted_real", **kwargs)
    ctx = C.build_calibration_context(settings, entry=entry, tagger=tagger)
    old = _valid_payload(ctx, batch=2, workers=1)
    _save_payload(old, ctx)
    result = C.run_calibration(
        settings, material_mode="real", real_dir=str(tmp_path),
        cancel_checker=cancel_checker)
    assert result.status != "ok"
    assert C.load_stored_calibration_payload()[0] == old


@pytest.mark.parametrize("failure_mode", [
    "verify_failure", "sweep_cancel", "verify_cancel",
])
def test_verification_failure_or_cancel_keeps_old_valid_result(
        monkeypatch, tmp_path, failure_mode):
    cancel_flag = [False]
    kwargs = {}
    cancel_checker = None
    if failure_mode == "verify_failure":
        kwargs["verify_ok"] = False
    elif failure_mode == "sweep_cancel":
        kwargs["sweep_cancel_flag"] = cancel_flag
        cancel_checker = lambda: cancel_flag[0]
    else:
        kwargs["verify_cancel"] = True
    settings, tagger, entry, _seen = _setup_run(monkeypatch, tmp_path, **kwargs)
    ctx = C.build_calibration_context(settings, entry=entry, tagger=tagger)
    old = _valid_payload(ctx, batch=2, workers=1)
    _save_payload(old, ctx)
    result = C.run_calibration(
        settings, material_mode="charts", cancel_checker=cancel_checker)
    if failure_mode == "verify_failure":
        assert result.status == "failed" and result.reason == "full_verification_failed"
    else:
        assert result.status == "cancelled"
    assert result.payload is None
    assert C.load_stored_calibration_payload()[0] == old


def test_acquire_material_real_rejects_empty_and_missing_folder(monkeypatch, tmp_path):
    called = []
    original_extract = C.extract_real_material
    monkeypatch.setattr(
        C, "extract_real_material",
        lambda *a, **k: called.append((a, k)) or [])
    for bad in (None, "", "   ", tmp_path / "missing"):
        material, elapsed, problems = C.acquire_material("real", real_dir=bad)
        assert material is None
        assert problems
        assert elapsed >= 0.0
    assert called == [], "empty/missing folders must not scan or copy"
    assert C.validate_real_material_dir(None) == "real_image_folder_required"
    assert C.validate_real_material_dir("") == "real_image_folder_required"
    assert C.validate_real_material_dir(tmp_path / "missing") == "real_image_folder_not_found"
    assert C.validate_real_material_dir(tmp_path) is None
    with pytest.raises(ValueError):
        original_extract("", tmp_path / "out")
    with pytest.raises(ValueError):
        original_extract(tmp_path / "missing", tmp_path / "out")


def test_count_target_images_stops_at_limit_and_matches_modes(tmp_path):
    input_dir = tmp_path / "images"
    input_dir.mkdir()
    paths = []
    for i in range(20):
        path = input_dir / f"img-{i:02d}.png"
        path.write_bytes(b"x")
        paths.append(path)
    for path in paths[:10]:
        path.with_suffix(".txt").write_text("tag", encoding="utf-8")
    settings = _settings(input_dir=str(input_dir))
    assert C.count_target_images(settings, stop_at=5) == 5
    assert C.count_target_images(settings) == 20
    settings.behavior.target_mode = "UNPROCESSED"
    assert C.count_target_images(settings, stop_at=3) == 3
    assert C.count_target_images(settings) == 10
    settings.behavior.target_mode = "FAILED"
    assert C.count_target_images(settings, failed_paths=paths[:2]) == 2
    settings.behavior.target_mode = "SELECTED"
    assert C.count_target_images(settings, selected_path=paths[0]) == 1
    settings.paths.input_dir = ""
    assert C.count_target_images(settings) == 0


def test_calibration_translations_are_per_language():
    import configparser

    langs = ("en", "ja", "de", "fr", "es", "ko", "ru", "zh_CN", "zh_TW")
    parsed = {}
    for lang in langs:
        cfg = configparser.ConfigParser(interpolation=None)
        cfg.read(Path(__file__).resolve().parent.parent / "lang" / f"{lang}.ini",
                 encoding="utf-8")
        assert cfg.has_section("Calibration")
        parsed[lang] = cfg["Calibration"]
    key_sets = {frozenset(cfg.keys()) for cfg in parsed.values()}
    assert len(key_sets) == 1
    assert len({cfg["Window_Title"] for cfg in parsed.values()}) > 5
    assert "キャリブレーション" in parsed["ja"]["Window_Title"]
    assert parsed["zh_TW"]["Window_Title"] != parsed["ja"]["Window_Title"]
    assert parsed["en"]["Prompt_Title"] != parsed["zh_TW"]["Prompt_Title"]
    for cfg in parsed.values():
        assert "{count}" in cfg["Prompt_Body"]


def test_invalid_utf8_saved_calibration_is_invalid_and_recoverable(
        monkeypatch, tmp_path):
    settings = _settings()
    store = C.calibration_store_path()
    store.parent.mkdir(parents=True, exist_ok=True)
    store.write_bytes(b"\xff\xfe\x00broken")
    assert C.load_stored_calibration_text() == ""
    payload, text, problems = C.load_stored_calibration_payload()
    assert payload is None and text == "" and problems
    status = C.describe_saved_calibration(settings)
    assert status.status == "invalid" and status.problems
    assert C.proposal_suppressed_for_settings(settings) is False
    assert C.delete_stored_calibration() is True
    assert not store.exists()

    # Recalibration also replaces an invalid file.
    store.write_bytes(b"\xff\xfe\x00broken")
    settings2, _t, _e, _seen = _setup_run(monkeypatch, tmp_path)
    result = C.run_calibration(settings2, material_mode="charts")
    assert result.status == "ok"
    loaded, parse_problems = deserialize_calibration(
        C.load_stored_calibration_text() or "")
    assert parse_problems == [] and loaded == result.payload


def test_cancel_after_material_acquisition_does_not_start_sweep(
        monkeypatch, tmp_path):
    cancel_flag = [False]
    settings, _tagger, _entry_obj, _seen = _setup_run(monkeypatch, tmp_path)
    chart = tmp_path / "chart.png"
    chart.write_bytes(b"x")

    def fake_acquire(mode, *, real_dir=None, progress_callback=None):
        cancel_flag[0] = True
        return _FakeMaterial([chart], elapsed=0.5), 0.5, ()

    supervisor_calls = []
    monkeypatch.setattr(C, "acquire_material", fake_acquire)
    monkeypatch.setattr(
        C, "run_supervised_condition",
        lambda **kwargs: supervisor_calls.append(kwargs))
    result = C.run_calibration(
        settings, material_mode="charts", cancel_checker=lambda: cancel_flag[0])
    assert result.status == "cancelled"
    assert supervisor_calls == []


def test_remaining_timeout_is_bounded_by_shared_deadline():
    assert C._remaining_timeout(100.0, 180.0, now=40.0) == pytest.approx(60.0)
    assert C._remaining_timeout(100.0, 15.0, now=40.0) == pytest.approx(15.0)
    assert C._remaining_timeout(100.0, 180.0, now=100.0) is None
    assert C._remaining_timeout(100.0, 180.0, now=101.0) is None
    # Floating-point deadline arithmetic must not produce a timeout slightly
    # above the shared budget.
    overshoot = C._remaining_timeout(
        120.0 + 1e-14, 180.0, now=0.0, budget=120.0)
    assert overshoot == 120.0
    assert C._remaining_timeout(
        120.0 + 1e-14, 180.0, now=0.0, budget=120.0) <= 120.0


def test_pipeline_batch_resolution_falls_back_on_calibration_error(monkeypatch):
    import calibration_core
    import tagging_core

    def boom(tagger, settings):
        raise RuntimeError("calibration resolver failed")

    monkeypatch.setattr(calibration_core, "resolve_effective_pipeline_values", boom)
    settings = {
        "ONNX_BATCH_SIZE": 4,
        "ONNX_PREPROCESS_WORKERS": 3,
        "CALIBRATION_VALUES": None,
    }
    assert tagging_core._resolve_pipeline_batch_workers(object(), settings) == (4, 3)


def test_tagger_init_failure_skips_material_and_cleans_stale_storage(
        monkeypatch, tmp_path):
    settings = _settings()
    entry = _entry()
    tagger = _fake_tagger()
    ctx = C.build_calibration_context(settings, entry=entry, tagger=tagger)
    old = _valid_payload(ctx, batch=2, workers=1)
    _save_payload(old, ctx)
    monkeypatch.setattr(C, "_predicted_effective_provider", lambda _s: "CPUExecutionProvider")
    acquire_calls = []
    monkeypatch.setattr(
        C, "acquire_material",
        lambda *a, **k: acquire_calls.append(True) or (None, 0.0, ("x",)))
    monkeypatch.setattr(
        C, "_build_context_tagger",
        lambda _s: (SimpleNamespace(tagger=None, reason="missing", kind="missing"), entry))

    # Same conditions: early tagger failure keeps the old valid result.
    same = C.run_calibration(settings, material_mode="charts")
    assert same.status == "failed" and same.reason == "tagger_init_failed"
    assert acquire_calls == []
    assert C.load_stored_calibration_payload()[0] == old

    # Changed conditions: early failure drops the stale old result.
    changed = _settings(threads=4)
    stale = C.run_calibration(changed, material_mode="charts")
    assert stale.status == "failed" and stale.reason == "tagger_init_failed"
    assert acquire_calls == []
    assert C.load_stored_calibration_payload()[0] is None


def test_early_cancel_cleans_stale_storage(monkeypatch, tmp_path):
    settings = _settings()
    entry = _entry()
    tagger = _fake_tagger()
    ctx = C.build_calibration_context(settings, entry=entry, tagger=tagger)
    old = _valid_payload(ctx, batch=2, workers=1)
    _save_payload(old, ctx)
    monkeypatch.setattr(C, "_predicted_effective_provider", lambda _s: "CPUExecutionProvider")

    def must_not_build(_settings):
        raise AssertionError("early cancel must return before building the tagger")

    monkeypatch.setattr(C, "_build_context_tagger", must_not_build)
    changed = _settings(threads=4)
    result = C.run_calibration(
        changed, material_mode="charts", cancel_checker=lambda: True)
    assert result.status == "cancelled"
    assert C.load_stored_calibration_payload()[0] is None


# --- R3 regressions --------------------------------------------------------

def test_unknown_fixed_batch_dim_keeps_valid_saved_result(monkeypatch, tmp_path):
    settings = _settings()
    entry = _entry()
    tagger = _fake_tagger(fixed_dim=8)  # fixed dim exceeds declared max_batch=4
    ctx = C.build_calibration_context(settings, entry=entry, tagger=tagger)
    old = _valid_payload(ctx, batch=8, workers=1)
    _save_payload(old, ctx)
    monkeypatch.setattr(C, "_predicted_effective_provider", lambda _s: "CPUExecutionProvider")

    early = C.build_calibration_context(settings, entry=entry, material_source=None)
    assert early.fixed_batch_dim is None
    assert early.max_batch is None
    assert calibration_payload_problems(old, context=early) == []

    assert C.proposal_suppressed_for_settings(settings) is True
    assert C.describe_saved_calibration(settings).status == "valid"

    monkeypatch.setattr(
        C, "_build_context_tagger",
        lambda _s: (SimpleNamespace(tagger=None, reason="missing", kind="missing"), entry))
    monkeypatch.setattr(
        C, "acquire_material",
        lambda *a, **k: (_ for _ in ()).throw(AssertionError("must not acquire material")))
    result = C.run_calibration(settings, material_mode="charts")
    assert result.status == "failed" and result.reason == "tagger_init_failed"
    assert C.load_stored_calibration_payload()[0] == old


def test_calibration_dialog_reports_folder_check_oserror(monkeypatch, tmp_path):
    _qapp()
    import calibration_dialog as CD
    from calibration_dialog import CalibrationDialog

    settings = _settings(input_dir=str(tmp_path))
    calls = []
    strings = {
        "Window_Title": "Calibration", "Description": "desc",
        "Material_Label": "Material", "Material_Charts": "Charts",
        "Material_Real": "Real", "Real_Folder_Label": "Folder",
        "Real_Folder_Placeholder": "Folder", "Browse_Button": "Browse",
        "Select_Real_Folder_Title": "Select", "Saved_Group": "Saved",
        "Saved_None": "None", "Saved_Valid": "Valid {batch} {workers} {material_source} {provider}",
        "Saved_Invalid": "Invalid {reasons}", "Saved_Unreadable": "Unreadable {reasons}",
        "Calibrate_Button": "Calibrate", "Recalibrate_Button": "Recalibrate",
        "Delete_Button": "Delete", "Close_Button": "Close",
        "Status_Running": "Running",
        "Error_Real_Folder_Required": "Real folder required",
        "Error_Real_Folder_Not_Found": "Real folder not found",
        "Error_Real_Folder_Check_Failed": "Folder check failed: {reason}",
    }

    def get_string(section, key, **kwargs):
        assert section == "Calibration"
        value = strings[key]
        return value.format(**kwargs) if kwargs else value

    dialog = CalibrationDialog(
        None, get_string=get_string, settings=settings,
        on_calibrate=lambda mode, folder: calls.append((mode, folder)),
        on_delete=lambda: None,
        status_provider=lambda: C.SavedCalibrationStatus(status="none", payload=None, problems=()),
    )
    try:
        dialog.material_combo.setCurrentIndex(1)
        dialog.real_dir_line.setText(str(tmp_path / "restricted"))

        class _BadPath:
            def __init__(self, value):
                pass

            def is_dir(self):
                raise PermissionError("permission denied")

        monkeypatch.setattr(CD, "Path", _BadPath)
        dialog.calibrate_button.click()
        assert calls == []
        assert dialog.status_label.text() == "Folder check failed: permission denied"
    finally:
        dialog.close()


def test_main_window_prompt_uses_at_least_count_when_capped(monkeypatch, tmp_path):
    w = _main_window_for_calibration(monkeypatch, tmp_path)
    try:
        _qapp().processEvents()
        import main_window

        started = []
        workflow_starts = []
        shown_texts = []
        monkeypatch.setattr(w, "_start_tagging_thread", lambda: started.append(True))
        monkeypatch.setattr(w, "_is_model_available", lambda: True)
        monkeypatch.setattr(
            w, "_current_model_entry",
            lambda: SimpleNamespace(model_type="tagger", model_id="camie_tagger_v2"))
        monkeypatch.setattr(w, "_target_image_count", lambda limit=None: limit)
        w._calibration_workflow = SimpleNamespace(
            is_running=lambda: False,
            start=lambda **kw: workflow_starts.append(kw) or True,
            stop_all=lambda: None,
        )

        class _FakeBox:
            Icon = main_window.QMessageBox.Icon
            ButtonRole = main_window.QMessageBox.ButtonRole

            def __init__(self, parent):
                self.buttons = []

            def setIcon(self, icon):
                pass

            def setWindowTitle(self, title):
                pass

            def setText(self, text):
                shown_texts.append(text)

            def addButton(self, label, role):
                btn = object()
                self.buttons.append(btn)
                return btn

            def exec(self):
                pass

            def clickedButton(self):
                return self.buttons[1]

            def deleteLater(self):
                pass

        monkeypatch.setattr(main_window, "QMessageBox", _FakeBox)
        import calibration_core
        monkeypatch.setattr(calibration_core, "propose_calibration", lambda *a, **k: True)
        w._request_tagging_start_with_calibration()
        min_images = constants.CALIBRATION_PROPOSAL_MIN_IMAGES
        assert shown_texts == [
            w.locale_manager.get_string(
                "Calibration", "Prompt_Body_At_Least", count=min_images)]
        assert started == [True]
    finally:
        w.close()


# --- dialog / MainWindow integration ---------------------------------------

def _qapp():
    from PySide6.QtWidgets import QApplication
    return QApplication.instance() or QApplication([])


def test_calibration_dialog_material_choice_and_delete(tmp_path):
    _qapp()
    from calibration_dialog import CalibrationDialog

    settings = _settings(input_dir=str(tmp_path))
    calls = []
    status = C.SavedCalibrationStatus(
        status="valid", payload={}, problems=(), batch=3, workers=2,
        provider="CPUExecutionProvider", material_source="synthetic")
    strings = {
        "Window_Title": "Calibration", "Description": "desc",
        "Material_Label": "Material", "Material_Charts": "Charts",
        "Material_Real": "Real", "Real_Folder_Label": "Folder",
        "Real_Folder_Placeholder": "Folder", "Browse_Button": "Browse",
        "Select_Real_Folder_Title": "Select", "Saved_Group": "Saved",
        "Saved_None": "None", "Saved_Valid": "Valid {batch} {workers} {material_source} {provider}",
        "Saved_Invalid": "Invalid {reasons}", "Saved_Unreadable": "Unreadable {reasons}",
        "Calibrate_Button": "Calibrate", "Recalibrate_Button": "Recalibrate",
        "Delete_Button": "Delete", "Close_Button": "Close",
        "Status_Running": "Running",
        "Error_Real_Folder_Required": "Real folder required",
        "Error_Real_Folder_Not_Found": "Real folder not found",
    }

    def get_string(section, key, **kwargs):
        assert section == "Calibration"
        value = strings[key]
        return value.format(**kwargs) if kwargs else value

    dialog = CalibrationDialog(
        None, get_string=get_string, settings=settings,
        on_calibrate=lambda mode, folder: calls.append(("cal", mode, folder)),
        on_delete=lambda: calls.append(("del",)),
        status_provider=lambda: status,
    )
    try:
        assert dialog.material_combo.count() == 2
        assert dialog.material_combo.itemData(0) == "charts"
        assert dialog.material_combo.itemData(1) == "real"
        assert dialog.calibrate_button.text() == "Recalibrate"
        assert dialog.delete_button.isEnabled() is True
        dialog.material_combo.setCurrentIndex(1)
        real_dir = tmp_path / "imgs"
        real_dir.mkdir()
        dialog.real_dir_line.setText(str(real_dir))
        dialog.calibrate_button.click()
        assert calls[-1] == ("cal", "real", str(real_dir))
        dialog.delete_button.click()
        assert calls[-1] == ("del",)
        status = C.SavedCalibrationStatus(status="none", payload=None, problems=())
        dialog.refresh_saved_status()
        assert dialog.calibrate_button.text() == "Calibrate"
        assert dialog.delete_button.isEnabled() is False

        # Unreadable/invalid saved files stay invalid but deletable/recalibratable.
        status = C.SavedCalibrationStatus(
            status="invalid", payload=None, problems=("saved calibration is not valid UTF-8",))
        dialog.refresh_saved_status()
        assert dialog.calibrate_button.text() == "Recalibrate"
        assert dialog.delete_button.isEnabled() is True
        assert "Invalid" in dialog.saved_status_label.text()
    finally:
        dialog.close()


def test_calibration_dialog_rejects_empty_or_missing_real_folder(tmp_path):
    _qapp()
    from calibration_dialog import CalibrationDialog

    settings = _settings(input_dir=str(tmp_path))
    calls = []
    strings = {
        "Window_Title": "Calibration", "Description": "desc",
        "Material_Label": "Material", "Material_Charts": "Charts",
        "Material_Real": "Real", "Real_Folder_Label": "Folder",
        "Real_Folder_Placeholder": "Folder", "Browse_Button": "Browse",
        "Select_Real_Folder_Title": "Select", "Saved_Group": "Saved",
        "Saved_None": "None", "Saved_Valid": "Valid {batch} {workers} {material_source} {provider}",
        "Saved_Invalid": "Invalid {reasons}", "Saved_Unreadable": "Unreadable {reasons}",
        "Calibrate_Button": "Calibrate", "Recalibrate_Button": "Recalibrate",
        "Delete_Button": "Delete", "Close_Button": "Close",
        "Status_Running": "Running",
        "Error_Real_Folder_Required": "Real folder required",
        "Error_Real_Folder_Not_Found": "Real folder not found",
    }

    def get_string(section, key, **kwargs):
        assert section == "Calibration"
        value = strings[key]
        return value.format(**kwargs) if kwargs else value

    dialog = CalibrationDialog(
        None, get_string=get_string, settings=settings,
        on_calibrate=lambda mode, folder: calls.append((mode, folder)),
        on_delete=lambda: None,
        status_provider=lambda: C.SavedCalibrationStatus(status="none", payload=None, problems=()),
    )
    try:
        dialog.material_combo.setCurrentIndex(1)
        dialog.real_dir_line.setText("   ")
        assert dialog.current_material() == ("real", None)
        dialog.calibrate_button.click()
        assert calls == []
        assert dialog.status_label.text() == "Real folder required"

        dialog.real_dir_line.setText(str(tmp_path / "missing"))
        dialog.calibrate_button.click()
        assert calls == []
        assert dialog.status_label.text() == "Real folder not found"

        dialog.real_dir_line.setText(str(tmp_path))
        dialog.calibrate_button.click()
        assert calls == [("real", str(tmp_path))]
    finally:
        dialog.close()


def test_main_window_rejects_missing_real_folder_before_workflow(monkeypatch, tmp_path):
    w = _main_window_for_calibration(monkeypatch, tmp_path)
    try:
        _qapp().processEvents()
        logs = []
        statuses = []
        workflow_starts = []
        monkeypatch.setattr(w, "update_log", lambda message, color="black": logs.append(message))
        monkeypatch.setattr(w, "_is_model_available", lambda: True)
        monkeypatch.setattr(
            w, "_current_model_entry",
            lambda: SimpleNamespace(model_type="tagger", model_id="camie_tagger_v2"))
        monkeypatch.setattr(w, "_calibration_workflow", SimpleNamespace(
            is_running=lambda: False,
            start=lambda **kw: workflow_starts.append(kw) or True,
            stop_all=lambda: None,
        ))
        monkeypatch.setattr(w, "calibration_dialog", None, raising=False)
        w._calibration_dialog = SimpleNamespace(set_status=statuses.append, set_running=lambda _r: None)
        w._start_calibration_from_dialog("real", None)
        assert workflow_starts == []
        assert logs and logs[-1] == w.locale_manager.get_string(
            "Calibration", "Error_Real_Folder_Required")
        assert statuses and statuses[-1] == logs[-1]
    finally:
        w.close()


def test_main_window_skips_count_scan_when_proposal_suppressed(monkeypatch, tmp_path):
    w = _main_window_for_calibration(monkeypatch, tmp_path)
    try:
        _qapp().processEvents()
        started = []
        monkeypatch.setattr(w, "_start_tagging_thread", lambda: started.append(True))
        monkeypatch.setattr(w, "_is_model_available", lambda: True)
        monkeypatch.setattr(
            w, "_current_model_entry",
            lambda: SimpleNamespace(model_type="tagger", model_id="camie_tagger_v2"))

        def fail_count(*args, **kwargs):
            raise AssertionError("target image count must not be scanned when suppressed")

        monkeypatch.setattr(w, "_target_image_count", fail_count)
        w.settings.behavior.onnx_batch_size = 4
        w._request_tagging_start_with_calibration()
        assert started == [True]

        # A valid saved result also suppresses without scanning.
        w.settings.behavior.onnx_batch_size = 0
        monkeypatch.setattr(C, "_predicted_effective_provider", lambda _s: "CPUExecutionProvider")
        tagger = _fake_tagger()
        ctx = C.build_calibration_context(w.settings, tagger=tagger)
        _save_payload(_valid_payload(ctx, batch=2, workers=1), ctx)
        w._request_tagging_start_with_calibration()
        assert started == [True, True]
    finally:
        w.close()


def _main_window_for_calibration(monkeypatch, tmp_path):
    _qapp()
    import app_settings
    import main_window
    import tagging_core
    import utils

    config_path = tmp_path / "config.ini"
    monkeypatch.setattr(app_settings, "CONFIG_PATH", config_path)
    monkeypatch.setattr(constants, "CONFIG_PATH", config_path)
    monkeypatch.setattr(utils, "CONFIG_PATH", config_path)
    monkeypatch.setattr(tagging_core, "CONFIG_PATH", config_path)
    monkeypatch.setattr(main_window.MainWindow, "_maybe_prompt_gpu_setup", lambda self: None)
    monkeypatch.setattr(main_window.MainWindow, "_maybe_prompt_update_check", lambda self: None)
    return main_window.MainWindow()


def test_cancelled_calibration_resumes_original_target_after_folder_change(monkeypatch, tmp_path):
    from PySide6.QtCore import Qt
    from PySide6.QtWidgets import QListWidgetItem

    import main_window
    import worker_host

    w = _main_window_for_calibration(monkeypatch, tmp_path)
    try:
        _qapp().processEvents()
        old_dir = tmp_path / "old"
        new_dir = tmp_path / "new"
        old_dir.mkdir()
        new_dir.mkdir()
        old_image = old_dir / "old.png"
        old_image.write_bytes(b"x")
        old_failed = old_dir / "failed.png"
        old_failed.write_bytes(b"x")
        w.settings.paths.input_dir = str(old_dir)
        w.settings.behavior.target_mode = "FAILED"
        w.settings.model.model_id = "camie_tagger_v2"
        w._batch_failed_paths = [old_failed]
        item = QListWidgetItem("old.png")
        item.setData(Qt.ItemDataRole.UserRole + 1, "old.png")
        w.image_list.addItem(item)
        w.image_list.setCurrentItem(item)

        monkeypatch.setattr(w, "_is_model_available", lambda: True)
        monkeypatch.setattr(w, "_target_image_count", lambda limit=None: 1000)
        workflow_starts = []
        w._calibration_workflow = SimpleNamespace(
            is_running=lambda: False,
            start=lambda **kw: workflow_starts.append(kw) or True,
            stop_all=lambda: None,
        )

        class _ConfirmBox:
            Icon = main_window.QMessageBox.Icon
            ButtonRole = main_window.QMessageBox.ButtonRole

            def __init__(self, parent):
                self.buttons = []

            def setIcon(self, icon):
                pass

            def setWindowTitle(self, title):
                pass

            def setText(self, text):
                pass

            def addButton(self, label, role):
                btn = object()
                self.buttons.append(btn)
                return btn

            def exec(self):
                pass

            def clickedButton(self):
                return self.buttons[0]

            def deleteLater(self):
                pass

        monkeypatch.setattr(main_window, "QMessageBox", _ConfirmBox)
        import calibration_core
        monkeypatch.setattr(calibration_core, "propose_calibration", lambda *a, **k: True)
        w._request_tagging_start_with_calibration()
        assert workflow_starts
        assert w._calibration_pending_snapshot is not None

        # Simulate changing the folder/target during the cancel wait.
        w.settings.paths.input_dir = str(new_dir)
        w.settings.behavior.target_mode = "ALL"
        w._batch_failed_paths = []
        w.image_list.clear()

        captured = []
        captured_args = []

        class _Signal:
            def connect(self, *args, **kwargs):
                pass

        class _FakeThread:
            def __init__(self):
                self.started = _Signal()
                self.finished = _Signal()

            def isRunning(self):
                return False

            def start(self):
                pass

            def quit(self):
                pass

            def deleteLater(self):
                pass

        class _FakeWorker:
            def __init__(self, snapshot, *args, **kwargs):
                captured.append(snapshot)
                captured_args.append((kwargs.get("selected_file_path"), kwargs.get("failed_paths")))
                self.log_message = _Signal()
                self.batch_completed = _Signal()
                self.batch_failed = _Signal()
                self.progress_update = _Signal()
                self.model_status_changed = _Signal()
                self.finished = _Signal()

            def moveToThread(self, thread):
                pass

            def run_tagging(self):
                pass

            def deleteLater(self):
                pass

        monkeypatch.setattr(worker_host, "new_qthread", lambda: _FakeThread())
        monkeypatch.setattr(main_window, "TaggerThreadWorker", _FakeWorker)
        w._on_calibration_finished({
            "status": "cancelled", "reason": "cancelled", "payload": None,
            "material_elapsed_s": 1.0, "measurement_elapsed_s": 0.0,
            "problems": ["cancelled"], "storage_action": "dropped",
        })
        assert captured, "pending run must start after cancelled calibration"
        resumed = captured[0]
        assert resumed.paths.input_dir == str(old_dir)
        assert resumed.behavior.target_mode == "FAILED"
        assert captured_args == [(old_image, [old_failed])]
    finally:
        w.close()


def test_calibration_finish_discards_pending_resume_when_processing(monkeypatch, tmp_path):
    w = _main_window_for_calibration(monkeypatch, tmp_path)
    try:
        _qapp().processEvents()
        logs = []
        started = []
        monkeypatch.setattr(w, "update_log", lambda message, color="black": logs.append(message))
        monkeypatch.setattr(w, "_start_tagging_thread", lambda: started.append(True))
        old_snapshot = SimpleNamespace()
        w._calibration_pending_start = True
        w._calibration_pending_snapshot = (old_snapshot, None, [], "tagger")
        w._is_bulk_deleting = True  # another run is active
        w._on_calibration_finished({
            "status": "cancelled", "reason": "cancelled", "payload": None,
            "material_elapsed_s": 0.0, "measurement_elapsed_s": 0.0,
            "problems": ["cancelled"], "storage_action": "dropped",
        })
        assert started == []
        assert w._pending_start_snapshot is None
        assert w._calibration_pending_snapshot is None
        assert logs
        assert logs[-1] == w.locale_manager.get_string(
            "Calibration", "Log_Pending_Resume_Cancelled")
    finally:
        w._is_bulk_deleting = False
        w.close()


def test_worker_host_discards_pending_resume_on_processing_guard(monkeypatch, tmp_path):
    w = _main_window_for_calibration(monkeypatch, tmp_path)
    try:
        _qapp().processEvents()
        logs = []
        monkeypatch.setattr(w, "update_log", lambda message, color="black": logs.append(message))
        old_snapshot = SimpleNamespace()
        w._pending_start_snapshot = (old_snapshot, None, [], "tagger")
        w._is_bulk_deleting = True
        w._workers._start_tagging_thread()
        assert w._pending_start_snapshot is None
        assert logs
        assert logs[-1] == w.locale_manager.get_string(
            "Calibration", "Log_Pending_Resume_Cancelled")
    finally:
        w._is_bulk_deleting = False
        w.close()


def test_calibration_start_rejects_unavailable_or_non_tagger_model(monkeypatch, tmp_path):
    w = _main_window_for_calibration(monkeypatch, tmp_path)
    try:
        _qapp().processEvents()
        logs = []
        statuses = []
        running = []
        starts = []
        monkeypatch.setattr(w, "update_log", lambda message, color="black": logs.append(message))
        monkeypatch.setattr(w, "_is_model_available", lambda: False)
        monkeypatch.setattr(
            w, "_current_model_entry",
            lambda: SimpleNamespace(model_type="tagger", model_id="camie_tagger_v2"))
        w._calibration_dialog = SimpleNamespace(
            set_status=statuses.append, set_running=running.append)
        w._calibration_workflow = SimpleNamespace(
            is_running=lambda: False,
            start=lambda **kw: starts.append(kw) or True,
            stop_all=lambda: None,
        )
        w._start_calibration_from_dialog("charts", None)
        assert starts == []
        assert logs[-1] == w.locale_manager.get_string(
            "Calibration", "Error_Model_Not_Installed")
        assert statuses[-1] == logs[-1]

        monkeypatch.setattr(w, "_is_model_available", lambda: True)
        monkeypatch.setattr(
            w, "_current_model_entry",
            lambda: SimpleNamespace(model_type="captioner", model_id="florence2_base_ft"))
        w._start_calibration_from_dialog("charts", None)
        assert starts == []
        assert logs[-1] == w.locale_manager.get_string(
            "Calibration", "Error_Not_Tagger")
        assert statuses[-1] == logs[-1]

        monkeypatch.setattr(
            w, "_current_model_entry",
            lambda: SimpleNamespace(model_type="tagger", model_id="camie_tagger_v2"))
        w._start_calibration_from_dialog("charts", None)
        assert len(starts) == 1
    finally:
        w.close()


def test_calibration_failure_logs_problem_details(monkeypatch, tmp_path):
    w = _main_window_for_calibration(monkeypatch, tmp_path)
    try:
        _qapp().processEvents()
        logs = []
        monkeypatch.setattr(w, "update_log", lambda message, color="black": logs.append(message))
        w._on_calibration_finished({
            "status": "failed", "reason": "tagger_init_failed", "payload": None,
            "material_elapsed_s": 0.0, "measurement_elapsed_s": 0.0,
            "problems": ["model file not found: C:/missing/model.onnx"],
            "storage_action": "dropped",
        })
        detail = w.locale_manager.get_string(
            "Calibration", "Log_Result_Problems",
            problems="model file not found: C:/missing/model.onnx")
        assert detail in logs
    finally:
        w.close()


def test_main_window_calibration_button_and_inline_failure_continues(monkeypatch, tmp_path):
    w = _main_window_for_calibration(monkeypatch, tmp_path)
    try:
        _qapp().processEvents()
        assert hasattr(w, "calibration_button")
        assert w.calibration_button.text() == w.locale_manager.get_string(
            "MainWindow", "Calibration_Button")
        started = []
        monkeypatch.setattr(w, "_start_tagging_thread", lambda: started.append(True))
        w._calibration_pending_start = True
        w._on_calibration_finished({
            "status": "cancelled", "reason": "cancelled", "payload": None,
            "material_elapsed_s": 1.0, "measurement_elapsed_s": 2.0,
            "problems": ["cancelled"], "storage_action": "dropped",
        })
        assert started == [True]
    finally:
        w.close()


def test_main_window_large_run_prompt_accept_queues_inline_calibration(monkeypatch, tmp_path):
    w = _main_window_for_calibration(monkeypatch, tmp_path)
    try:
        _qapp().processEvents()
        import calibration_core
        import main_window

        started_tagging = []
        workflow_starts = []
        monkeypatch.setattr(w, "_start_tagging_thread", lambda: started_tagging.append(True))
        monkeypatch.setattr(w, "_is_model_available", lambda: True)
        monkeypatch.setattr(
            w, "_current_model_entry",
            lambda: SimpleNamespace(model_type="tagger", model_id="camie_tagger_v2"))
        monkeypatch.setattr(w, "_target_image_count", lambda limit=None: 1000)
        w._calibration_workflow = SimpleNamespace(
            is_running=lambda: False,
            start=lambda **kw: workflow_starts.append(kw) or True,
            stop_all=lambda: None,
        )

        class _FakeBox:
            Icon = main_window.QMessageBox.Icon
            ButtonRole = main_window.QMessageBox.ButtonRole

            def __init__(self, parent):
                self.buttons = []

            def setIcon(self, icon):
                pass

            def setWindowTitle(self, title):
                pass

            def setText(self, text):
                self.text = text

            def addButton(self, label, role):
                btn = object()
                self.buttons.append(btn)
                return btn

            def exec(self):
                pass

            def clickedButton(self):
                return self.buttons[0]

            def deleteLater(self):
                pass

        monkeypatch.setattr(main_window, "QMessageBox", _FakeBox)
        monkeypatch.setattr(
            calibration_core, "propose_calibration", lambda *a, **k: True)
        w._request_tagging_start_with_calibration()
        assert workflow_starts == [{
            "material_mode": "charts", "real_dir": None, "show_progress_dialog": True}]
        assert w._calibration_pending_start is True
        assert started_tagging == []
        # When calibration finishes successfully/fails, original processing starts.
        w._on_calibration_finished({
            "status": "failed", "reason": "material_failed", "payload": None,
            "material_elapsed_s": 1.0, "measurement_elapsed_s": 0.0,
            "problems": ["offline"], "storage_action": "dropped",
        })
        assert started_tagging == [True]
        assert w._calibration_pending_start is False
    finally:
        w.close()
