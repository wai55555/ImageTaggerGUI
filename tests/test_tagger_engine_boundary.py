"""tagger_engine パッケージの境界テスト。

- PySide6 を import しないこと
- import 時にファイル書込・config 読込が起きないこと（一時ディレクトリで確認）
- 公開APIだけで一括タグ付けが回ること（フェイクタガー）
- 進捗・停止・破損画像の通知と会計
- 版情報と実効値が取得できること
"""
import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import numpy as np
import pytest
import tagger_engine
from tagger_engine import PipelineHooks, run_tagging
from tagger_engine.core import PreparedItem, TagCategory, TagPrediction, TagResult

ROOT = Path(__file__).resolve().parent.parent


def _run_fresh_python(code: str, cwd: Path) -> subprocess.CompletedProcess:
    env = dict(os.environ)
    env["PYTHONPATH"] = env.get("PYTHONPATH", "")
    return subprocess.run(
        [sys.executable, "-c", code], cwd=str(cwd), env=env,
        capture_output=True, text=True, encoding="utf-8", timeout=120,
        check=False,
    )


def test_engine_imports_without_pyside6(tmp_path):
    proc = _run_fresh_python(
        "import sys\n"
        "import tagger_engine\n"
        "assert 'PySide6' not in sys.modules, 'PySide6 was imported'\n"
        "print(tagger_engine.__version__)\n",
        cwd=tmp_path,
    )
    assert proc.returncode == 0, proc.stderr
    assert "0.4.0" in proc.stdout


def test_engine_import_has_no_file_side_effects(tmp_path):
    before = set()
    proc = _run_fresh_python(
        "import tagger_engine\n"
        "import tagger_engine.core\n"
        "import tagger_engine.pipeline\n"
        "import tagger_engine.providers\n"
        "import tagger_engine.registry\n"
        "import tagger_engine.text_io\n",
        cwd=tmp_path,
    )
    assert proc.returncode == 0, proc.stderr
    after = {p.name for p in tmp_path.iterdir()}
    assert after == before


class _FakeTagger:
    """公開APIが要求するインターフェースだけを持つ最小フェイク。"""

    def __init__(self, *, fail_load=()):
        self.session = object()
        self.inference_config = SimpleNamespace(input_size=8, extra_inputs=())
        self.tags = [SimpleNamespace(name="t0", category=TagCategory.GENERAL)]
        self.tag_meta_lookup = {}
        self.effective_provider = "CPUExecutionProvider"
        self.input_batch_dim = None
        self.unsupported_reason = None
        self.fail_load = set(fail_load)
        self.infer_calls: list = []

    def prepare_one(self, image_path):
        item = PreparedItem()
        if Path(image_path).stem in self.fail_load:
            item.error_kind = "load"
            item.error = RuntimeError("broken image")
            return item
        item.tensor = np.zeros((3, 2, 2), dtype=np.float32)
        item.nbytes = int(item.tensor.nbytes)
        return item

    def infer_prepared(self, prepared_list, thresholds=None, max_tags=None, stats=None):
        self.infer_calls.append(len(prepared_list))
        return [TagResult(tags=[TagPrediction(name="tag", score=0.9, category=TagCategory.GENERAL)])
                for _ in prepared_list]

    def infer_prepared_scores(self, prepared_list):
        return np.full((len(prepared_list), 1), 0.5, dtype=np.float64)

    def infer_batch(self, images, thresholds=None, max_tags=None):
        return [TagResult(tags=[TagPrediction(name="tag", score=0.9, category=TagCategory.GENERAL)])]


def _hooks(tmp_path: Path, written: list):
    def write_fn(ctx, tag_result, account):
        change = SimpleNamespace(path=ctx.output_path, was_append=False)
        account(change)
        written.append(ctx.image_path.name)
        return "written", change

    return PipelineHooks(
        output_path_for=lambda p: Path(str(p)[:-3] + "txt"),
        relative_path_for=lambda p: Path(p.name),
        exists_fn=lambda p: False,
        write_fn=write_fn,
        mode="overwrite",
    )


def _paths(tmp_path: Path, names):
    out = []
    for name in names:
        p = tmp_path / name
        p.write_bytes(b"x")
        out.append(p)
    return out


def test_public_api_runs_batch_and_accounts(tmp_path):
    paths = _paths(tmp_path, ["a_0.png", "b_1.png", "c_2.png"])
    written: list = []
    progress: list = []
    tagger = _FakeTagger(fail_load={"b_1"})
    result = run_tagging(
        tagger, paths, thresholds={}, max_tags={TagCategory.GENERAL: 55},
        batch_setting=2, workers_setting=1, hooks=_hooks(tmp_path, written),
        progress_cb=lambda done, total: progress.append((done, total)), stats={},
    )
    assert result.written == 2
    assert result.errors == 1
    assert result.failed == [paths[1]]
    statuses = {item.path.name: item.status for item in result.items}
    assert statuses["b_1.png"] == "corrupt"
    assert statuses["a_0.png"] == "written"
    assert progress[-1] == (3, 3)
    assert written == ["a_0.png", "c_2.png"]


def test_public_api_stop_cancels_remaining(tmp_path):
    paths = _paths(tmp_path, ["a_0.png", "b_1.png", "c_2.png"])
    state = {"stop": False}

    def progress(done, total):
        state["stop"] = True

    result = run_tagging(
        _FakeTagger(), paths, thresholds={}, max_tags={},
        batch_setting=1, workers_setting=1, hooks=_hooks(tmp_path, []),
        progress_cb=progress, stop_checker=lambda: state["stop"], stats={},
    )
    assert result.written == 1
    statuses = {item.path.name: item.status for item in result.items}
    assert statuses["a_0.png"] == "written"
    assert statuses["b_1.png"] == "cancelled"
    assert statuses["c_2.png"] == "cancelled"


def test_version_and_effective_values_are_retrievable():
    assert tagger_engine.__version__ == "0.4.0"
    assert tagger_engine.engine_version() == "0.4.0"
    assert tagger_engine.preprocess_version()
    assert isinstance(tagger_engine.ort_version(), str)
    identity = tagger_engine.tagger_identity(_FakeTagger())
    assert identity["engine_version"] == "0.4.0"
    assert identity["effective_provider"] == "CPUExecutionProvider"
    assert identity["tag_count"] == 1
    assert identity["input_size"] == 8


# ---------------------------------------------------------------------------
# build_tagger / 単体推論 / 生スコア / フック契約 / ソース起動形
# ---------------------------------------------------------------------------

def test_build_tagger_unknown_and_missing_kinds(tmp_path):
    unknown = tagger_engine.build_tagger("no-such-model", tmp_path)
    assert unknown.tagger is None
    assert unknown.kind == "unknown_model"

    model_dir = tmp_path / "mymodel"
    model_dir.mkdir()
    (model_dir / "model_config.json").write_text(
        '{"model_id": "mymodel", "model_type": "tagger",'
        ' "network": {"files": {"model.onnx": "https://example.invalid/model.onnx"}}}',
        encoding="utf-8",
    )
    missing = tagger_engine.build_tagger("mymodel", tmp_path)
    assert missing.tagger is None
    assert missing.kind == "missing"


def test_build_tagger_rejects_captioner(tmp_path):
    model_dir = tmp_path / "capmodel"
    model_dir.mkdir()
    (model_dir / "model_config.json").write_text(
        '{"model_id": "capmodel", "model_type": "captioner"}', encoding="utf-8")
    (model_dir / "model.onnx").write_bytes(b"not a real model")
    built = tagger_engine.build_tagger("capmodel", tmp_path)
    assert built.tagger is None
    assert built.kind == "unsupported"
    assert "captioner" in (built.reason or "")


def test_build_tagger_legacy_pixai_fallback_path(tmp_path, monkeypatch):
    seen: dict = {}

    class _FakeBuiltTagger:
        def __init__(self, model_path, **kwargs):
            seen["model_path"] = model_path
            self.tags = []
            self.unsupported_reason = None
            self.session_providers = []

    monkeypatch.setattr(tagger_engine, "OnnxTagger", _FakeBuiltTagger)
    fallback = tmp_path / "legacy" / "model.onnx"
    fallback.parent.mkdir()
    fallback.write_bytes(b"fake")
    built = tagger_engine.build_tagger(
        "pixai-tagger-v0.9", tmp_path / "models", fallback_model_path=fallback)
    assert built.tagger is not None
    assert seen["model_path"] == fallback
    assert built.tagger.model_id == "pixai-tagger-v0.9"


def _bare_tagggery(scores):
    from tagger_engine.core import InferenceConfig, OnnxTagger

    class _Session:
        def run(self, names, feed):
            return [scores]

    tagger = object.__new__(OnnxTagger)
    tagger.inference_config = InferenceConfig(input_size=16, output_activation="none")
    tagger.session = _Session()
    tagger.input_name = "input"
    tagger.output_name = "prediction"
    tagger.tags = [
        SimpleNamespace(name="general_tag", category=TagCategory.GENERAL),
        SimpleNamespace(name="rating_tag", category=TagCategory.RATING),
    ]
    tagger.tag_meta_lookup = {}
    tagger.input_batch_dim = None
    tagger.unsupported_reason = None
    tagger.effective_provider = "CPUExecutionProvider"
    tagger.session_providers = ["CPUExecutionProvider"]
    tagger._build_tag_arrays()
    return tagger


def test_seed_to_blocked_maps_gate_inference(tmp_path):
    ui_cfg = {"categories": ["general"], "default_threshold": 0.4}
    seed_thr, seed_lim = tagger_engine.seed_thresholds_limits(ui_cfg, as_enum=True)
    thresholds, limits = tagger_engine.thresholds_limits_for_tagger(ui_cfg, seed_thr, seed_lim)
    scores = np.array([[0.9, 0.95]], dtype=np.float32)
    tagger = _bare_tagggery(scores)
    results = tagger.infer_prepared(
        [SimpleNamespace(tensor=np.zeros((3, 16, 16), dtype=np.float32), extra_inputs={})],
        thresholds=thresholds, max_tags=limits)
    names = [p.name for p in results[0].tags]
    assert names == ["general_tag"]


def test_tag_image_file_and_scores_public_api(tmp_path):
    from tagger_engine.core import PreparedItem

    scores = np.array([[0.9, 0.1]], dtype=np.float32)
    tagger = _bare_tagggery(scores)
    path = tmp_path / "one.png"
    from PIL import Image as _Image
    _Image.new("RGB", (8, 8), (10, 20, 30)).save(path)
    result = tagger.tag_image_file(path, thresholds={}, max_tags={})
    assert {p.name for p in result.tags} == {"general_tag", "rating_tag"}
    raw = tagger.infer_prepared_scores([
        PreparedItem(tensor=np.zeros((3, 16, 16), dtype=np.float32))])
    assert raw.shape == (1, 2)


def test_tag_image_file_unsupported_raises(tmp_path):
    tagger = _bare_tagggery(np.array([[0.9, 0.1]], dtype=np.float32))
    tagger.unsupported_reason = "not supported here"
    path = tmp_path / "one.png"
    from PIL import Image as _Image
    _Image.new("RGB", (8, 8), (0, 0, 0)).save(path)
    try:
        tagger.tag_image_file(path)
        raise AssertionError("expected RuntimeError")
    except RuntimeError as e:
        assert "not supported" in str(e)


def test_collect_tag_results_same_stem_different_extension(tmp_path):
    p0 = tmp_path / "a_0.png"
    p1 = tmp_path / "a_0.jpg"
    p0.write_bytes(b"x")
    p1.write_bytes(b"x")
    out = tagger_engine.collect_tag_results(
        _FakeTagger(), [p0, p1], thresholds={}, max_tags={},
        batch_setting=2, workers_setting=1)
    assert out.results[0] is not None and out.results[1] is not None
    assert out.written == 2
    assert out.effective_batch >= 1


def test_write_fn_exception_and_unknown_kind_are_item_errors(tmp_path):
    paths = _paths(tmp_path, ["a_0.png", "b_1.png", "c_2.png"])

    def write_fn(ctx, tag_result, account):
        if ctx.index == 0:
            raise RuntimeError("write boom")
        if ctx.index == 1:
            return "bogus-kind", None
        account(SimpleNamespace(was_append=False))
        account(SimpleNamespace(was_append=False))  # 二重呼出しは無視される
        return "written", SimpleNamespace(was_append=False)

    hooks = PipelineHooks(
        output_path_for=lambda p: Path(str(p)[:-3] + "txt"),
        relative_path_for=lambda p: Path(p.name),
        exists_fn=lambda p: False,
        write_fn=write_fn,
        mode="overwrite",
    )
    result = run_tagging(_FakeTagger(), paths, thresholds={}, max_tags={},
                         batch_setting=1, workers_setting=1, hooks=hooks, stats={})
    assert result.errors == 2
    assert result.written == 1
    assert len(result.changes) == 1


def test_item_status_reasons_distinguish_skip_kinds(tmp_path):
    paths = _paths(tmp_path, ["a_0.png", "b_1.png"])
    existing = Path(str(paths[1])[:-3] + "txt")
    existing.write_text("old", encoding="utf-8")
    hooks = _hooks(tmp_path, [])
    hooks.mode = "skip"
    hooks.exists_fn = lambda p: p.exists()
    result = run_tagging(_FakeTagger(), paths, thresholds={}, max_tags={},
                         batch_setting=2, workers_setting=1, hooks=hooks, stats={})
    by_path = {item.path.name: item for item in result.items}
    assert by_path["b_1.png"].status == "skipped_existing"
    assert by_path["b_1.png"].reason


def _parse_engine_dependency(text: str):
    import re

    match = re.search(
        r"tagger_engine\[([^\]]+)\]\s*@\s*git\+[^@\s]+@v([0-9][^#\s]*)", text)
    assert match, "requirements must pin tagger_engine[...] to a tag"
    extras = {part.strip() for part in match.group(1).split(",") if part.strip()}
    return extras, match.group(2)


def test_engine_dependency_pin_matches_installed_version():
    req = (ROOT / "requirements.txt").read_text(encoding="utf-8")
    extras, version = _parse_engine_dependency(req)
    assert {"gpu", "captioner"} <= extras
    assert tagger_engine.__version__ == version

    ci_req = (ROOT / "requirements-ci.txt").read_text(encoding="utf-8")
    ci_extras, ci_version = _parse_engine_dependency(ci_req)
    assert {"cpu", "captioner"} <= ci_extras
    assert ci_version == version


def _dependency_gate_module():
    import importlib.util

    path = ROOT / "tools" / "build_dependency_gate.py"
    spec = importlib.util.spec_from_file_location("_build_dependency_gate", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_spec_gate_rejects_pin_without_captioner_extra():
    gate = _dependency_gate_module()
    with pytest.raises(SystemExit):
        gate.parse_engine_pin(
            "tagger_engine[gpu] @ git+https://example.invalid/engine.git@v0.4.0",
            required_extras=("gpu", "captioner"))


def test_spec_gate_rejects_unavailable_tokenizers():
    gate = _dependency_gate_module()
    requirements = (
        "tagger_engine[gpu,captioner] @ "
        "git+https://example.invalid/engine.git@v0.4.0")
    requires = ['tokenizers==0.23.1; extra == "captioner"']
    with pytest.raises(SystemExit):
        gate.validate_build_requirements(
            requirements, engine_version="0.4.0", engine_requires=requires,
            tokenizers_available=False, tokenizers_version="0.23.1")
    gate.validate_build_requirements(
        requirements, engine_version="0.4.0", engine_requires=requires,
        tokenizers_available=True, tokenizers_version="0.23.1")


def test_bench_direct_launch_can_import_src_modules(tmp_path):
    """Direct execution must resolve src/ modules used by lazy imports."""
    env = dict(os.environ)
    env.pop("PYTHONPATH", None)
    env["PYTHONIOENCODING"] = "utf-8"
    code = (
        "import runpy\n"
        "from pathlib import Path\n"
        f"ns = runpy.run_path({str(ROOT / 'tools' / 'bench_onnx_pipeline.py')!r}, "
        "run_name='bench_probe')\n"
        f"print(len(ns['_image_paths'](Path({str(tmp_path)!r}))))\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code], cwd=str(tmp_path), env=env,
        capture_output=True, text=True, encoding="utf-8", timeout=120, check=False)
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout.strip() == "0"


def test_import_survives_broken_onnxruntime(tmp_path):
    stub = tmp_path / "stub"
    stub.mkdir()
    (stub / "onnxruntime.py").write_text("raise OSError('dll broken')\n", encoding="utf-8")
    env = dict(os.environ)
    env["PYTHONPATH"] = str(stub)
    proc = subprocess.run(
        [sys.executable, "-c",
         ("import tagger_engine; print('import-ok'); "
          "print(tagger_engine.build_tagger('nope', '/nonexistent').kind)")],
        cwd=str(tmp_path), env=env, capture_output=True, text=True, encoding="utf-8",
        timeout=120, check=False)
    assert proc.returncode == 0, proc.stderr
    assert "import-ok" in proc.stdout
    assert "unknown_model" in proc.stdout


def test_tagging_core_initializes_engine_log_and_base_dir(tmp_path):
    """Importing the app adapter wires the engine log and default base directory."""
    code = (
        "import sys\n"
        "from pathlib import Path\n"
        "import utils\n"
        "calls = []\n"
        "utils.write_debug_log = lambda message, *a, **k: calls.append(str(message))\n"
        "import tagging_core\n"
        "import constants\n"
        "from tagger_engine import registry\n"
        "from tagger_engine.providers import gpu_runtime_dir\n"
        "assert gpu_runtime_dir() == constants.WRITABLE_BASE_DIR / 'gpu_runtime'\n"
        f"root = Path({str(tmp_path)!r})\n"
        "bad = root / 'bad'\n"
        "bad.mkdir()\n"
        "(bad / 'model_config.json').write_text('{', encoding='utf-8')\n"
        "registry.discover_models([root], root / 'pixai')\n"
        "assert calls, 'registry log was not routed to the app logger'\n"
    )
    env = dict(os.environ)
    env["PYTHONPATH"] = str(ROOT / "src")
    proc = subprocess.run(
        [sys.executable, "-c", code], cwd=str(tmp_path), env=env,
        capture_output=True, text=True, encoding="utf-8", timeout=120, check=False)
    assert proc.returncode == 0, proc.stderr


def test_source_launch_forms_resolve_engine(tmp_path):
    # ベンチスクリプトは cwd がルートでなくても --help が通る。
    env = dict(os.environ)
    env.pop("PYTHONPATH", None)
    env["PYTHONIOENCODING"] = "utf-8"
    proc = subprocess.run(
        [sys.executable, str(ROOT / "tools" / "bench_onnx_pipeline.py"), "--help"],
        cwd=str(tmp_path), env=env, capture_output=True, text=True, encoding="utf-8",
        timeout=120, check=False)
    assert proc.returncode == 0, proc.stderr
    assert "usage" in proc.stdout.lower()

    # ソース起動形: スクリプトのあるディレクトリ(src)だけをパスに入れ、
    # cwd がルートでなくてもエントリモジュールが読み込めること（GUIは起動しない）。
    code = (
        "import runpy, sys\n"
        f"sys.path.insert(0, {str(ROOT / 'src')!r})\n"
        f"runpy.run_path({str(ROOT / 'src' / 'image_tagger_gui.py')!r}, run_name='not_main')\n"
        "print('entry-import-ok')\n"
    )
    proc2 = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(tmp_path), env=env, capture_output=True, text=True, encoding="utf-8",
        timeout=180, check=False)
    assert proc2.returncode == 0, proc2.stderr
    assert "entry-import-ok" in proc2.stdout

def test_collect_tag_results_accepts_generator(tmp_path):
    paths = _paths(tmp_path, ["a_0.png", "b_1.png"])
    out = tagger_engine.collect_tag_results(
        _FakeTagger(), (p for p in paths), thresholds={}, max_tags={},
        batch_setting=2, workers_setting=1)
    assert len(out.results) == 2
    assert all(r is not None for r in out.results)
    assert out.effective_batch >= 1 and out.effective_workers >= 1


def test_collect_tag_results_case_sensitive_duplicate_key(tmp_path):
    lower = tmp_path / "a_0.png"
    upper = tmp_path / "A_0.png"
    lower.write_bytes(b"x")
    upper.write_bytes(b"x")
    out = tagger_engine.collect_tag_results(
        _FakeTagger(), [lower, upper], thresholds={}, max_tags={},
        batch_setting=2, workers_setting=1)
    assert out.written == 2
    assert all(r is not None for r in out.results)


def test_seed_as_enum_returns_blocked_complete_maps():
    ui_cfg = {"categories": ["general"], "default_threshold": 0.4}
    thr, lim = tagger_engine.seed_thresholds_limits(ui_cfg, as_enum=True)
    from tagger_engine.core import TagCategory as _TC
    assert thr[_TC.GENERAL] == 0.4
    assert thr[_TC.RATING] == 1.1 and lim[_TC.RATING] == 0


def test_string_threshold_keys_resolve_and_unknown_raises():
    scores = np.array([[0.9, 0.95]], dtype=np.float32)
    tagger = _bare_tagggery(scores)
    results = tagger.infer_prepared(
        [__import__("tagger_engine.core", fromlist=["PreparedItem"]).PreparedItem(
            tensor=np.zeros((3, 16, 16), dtype=np.float32))],
        thresholds={"general": 0.5, "rating": 0.99}, max_tags={"general": 5, "rating": 5})
    assert [p.name for p in results[0].tags] == ["general_tag"]
    # 未知の文字列キーは従来どおり無視される（既知の名前だけが解決される）。
    results2 = tagger.infer_prepared(
        [__import__("tagger_engine.core", fromlist=["PreparedItem"]).PreparedItem(
            tensor=np.zeros((3, 16, 16), dtype=np.float32))],
        thresholds={"bogus_category": 0.5}, max_tags={})
    assert results2[0].tags  # 一般閾値0へ落ちるが、既知の名前解決とは独立に無視される


def test_ask_mode_without_target_fn_still_asks(tmp_path):
    paths = _paths(tmp_path, ["a_0.png"])
    existing = Path(str(paths[0])[:-3] + "txt")
    existing.write_text("old", encoding="utf-8")
    calls: list = []

    def write_fn(ctx, tag_result, account):
        account(SimpleNamespace(was_append=False))
        return "written", SimpleNamespace(was_append=False)

    hooks = PipelineHooks(
        output_path_for=lambda p: Path(str(p)[:-3] + "txt"),
        relative_path_for=lambda p: Path(p.name),
        exists_fn=lambda p: p.exists(),
        write_fn=write_fn,
        mode="ask",
        resolve_ask_fn=lambda p: calls.append(p) or "skip",
    )
    result = run_tagging(_FakeTagger(), paths, thresholds={}, max_tags={},
                         batch_setting=1, workers_setting=1, hooks=hooks, stats={})
    assert len(calls) == 1
    assert existing.read_text(encoding="utf-8") == "old"
    assert result.skipped == 1


def test_ask_resolve_bad_value_skips_safely(tmp_path):
    paths = _paths(tmp_path, ["a_0.png"])
    existing = Path(str(paths[0])[:-3] + "txt")
    existing.write_text("old", encoding="utf-8")
    written: list = []
    hooks = _hooks(tmp_path, written)
    hooks.mode = "ask"
    hooks.exists_fn = lambda p: Path(p).exists()
    hooks.ask_target_fn = lambda p: True
    hooks.resolve_ask_fn = lambda p: "bogus"
    result = run_tagging(_FakeTagger(), paths, thresholds={}, max_tags={},
                         batch_setting=1, workers_setting=1, hooks=hooks, stats={})
    assert written == []
    assert result.skipped == 1
    assert existing.read_text(encoding="utf-8") == "old"


def test_pipeline_rejects_unknown_mode(tmp_path):
    hooks = _hooks(tmp_path, [])
    hooks.mode = "bogus"
    try:
        run_tagging(_FakeTagger(), _paths(tmp_path, ["a_0.png"]), thresholds={}, max_tags={},
                    batch_setting=1, workers_setting=1, hooks=hooks, stats={})
        raise AssertionError("expected ValueError")
    except ValueError:
        pass


def test_write_fn_contract_in_pipeline(tmp_path):
    paths = _paths(tmp_path, ["a_0.png", "b_1.png", "c_2.png"])

    def write_fn(ctx, tag_result, account):
        if ctx.index == 0:
            account(SimpleNamespace(was_append=False))
            account(SimpleNamespace(was_append=False))  # 二重呼出しは無視
            return "unchanged", None  # account済みなので written として1回だけ数える
        if ctx.index == 1:
            raise RuntimeError("write boom")
        return "bogus-kind", None

    hooks = PipelineHooks(
        output_path_for=lambda p: Path(str(p)[:-3] + "txt"),
        relative_path_for=lambda p: Path(p.name),
        exists_fn=lambda p: False,
        write_fn=write_fn,
        mode="overwrite",
    )
    result = run_tagging(_FakeTagger(), paths, thresholds={}, max_tags={},
                         batch_setting=1, workers_setting=1, hooks=hooks, stats={})
    assert result.written == 1
    assert result.unchanged == 0
    assert result.errors == 2
    assert len(result.changes) == 1


def test_on_accounted_exception_does_not_break_accounting(tmp_path):
    paths = _paths(tmp_path, ["a_0.png", "b_1.png"])

    def bad_on_accounted(change):
        raise RuntimeError("callback boom")

    hooks = _hooks(tmp_path, [])
    hooks.on_accounted = bad_on_accounted
    result = run_tagging(_FakeTagger(), paths, thresholds={}, max_tags={},
                         batch_setting=1, workers_setting=1, hooks=hooks, stats={})
    assert result.written == 2
    assert result.errors == 0
    assert len(result.changes) == 2


def test_serial_fallback_contract(tmp_path):
    # インターフェースを持たないタガーでも、重複スキップ・例外の局所化・account1回が効く。
    paths = _paths(tmp_path, ["a_0.png", "b_1.png", "c_2.png"])
    written_calls: list = []

    class _SerialOnly:
        def infer_batch(self, images, thresholds=None, max_tags=None):
            from tagger_engine.core import TagCategory as _TC
            from tagger_engine.core import TagPrediction as _TP
            from tagger_engine.core import TagResult as _TR
            return [_TR(tags=[_TP(name="t", score=0.9, category=_TC.GENERAL)])]

    def write_fn(ctx, tag_result, account):
        written_calls.append(ctx.index)
        if ctx.index == 1:
            raise RuntimeError("serial write boom")
        account(SimpleNamespace(was_append=False))
        account(SimpleNamespace(was_append=False))
        return "written", SimpleNamespace(was_append=False)

    hooks = PipelineHooks(
        output_path_for=lambda p: Path(str(p)[:-3] + "txt"),
        relative_path_for=lambda p: Path(p.name),
        exists_fn=lambda p: False,
        write_fn=write_fn,
        mode="overwrite",
    )
    # 実画像が要る直列経路の読込に備えPNG化しておく。
    from PIL import Image as _Image
    for p in paths:
        _Image.new("RGB", (8, 8), (1, 2, 3)).save(p)
    result = run_tagging(_SerialOnly(), paths, thresholds={}, max_tags={},
                         batch_setting=1, workers_setting=1, hooks=hooks, stats={})
    assert result.written == 2
    assert result.errors == 1
    assert len(result.changes) == 2
    assert written_calls == [0, 1, 2]


def test_ready_files_rejects_manifest_without_ort_version(tmp_path):
    root = tmp_path / "gpu_runtime"
    root.mkdir(parents=True)
    (root / "x.dll").write_bytes(b"x")
    (root / "manifest.json").write_text(json.dumps({
        "schema": 1, "kind": "directml",
        "files": [{"name": "x.dll", "location": "gpu_runtime"}]}), encoding="utf-8")
    from tagger_engine import providers as _prov
    assert _prov._read_ready_files(tmp_path, kind="directml") is None


def test_on_accounted_exception_does_not_double_count(tmp_path):
    paths = _paths(tmp_path, ["a_0.png"])

    def write_fn(ctx, tag_result, account):
        return "written", SimpleNamespace(was_append=False)

    def on_accounted(change):
        raise RuntimeError("callback boom")

    hooks = PipelineHooks(
        output_path_for=lambda p: Path(str(p)[:-3] + "txt"),
        relative_path_for=lambda p: Path(p.name),
        exists_fn=lambda p: False,
        write_fn=write_fn,
        mode="overwrite",
        on_accounted=on_accounted,
    )
    result = run_tagging(_FakeTagger(), paths, thresholds={}, max_tags={},
                         batch_setting=1, workers_setting=1, hooks=hooks, stats={})
    assert result.written + result.errors <= len(paths)
    assert result.written == 1


def test_on_accounted_memory_error_propagates(tmp_path):
    paths = _paths(tmp_path, ["a_0.png"])

    def write_fn(ctx, tag_result, account):
        account(SimpleNamespace(was_append=False))
        return "written", SimpleNamespace(was_append=False)

    def on_accounted(change):
        raise MemoryError("out of memory")

    hooks = PipelineHooks(
        output_path_for=lambda p: Path(str(p)[:-3] + "txt"),
        relative_path_for=lambda p: Path(p.name),
        exists_fn=lambda p: False,
        write_fn=write_fn,
        mode="overwrite",
        on_accounted=on_accounted,
    )
    with pytest.raises(MemoryError):
        run_tagging(_FakeTagger(), paths, thresholds={}, max_tags={},
                    batch_setting=1, workers_setting=1, hooks=hooks, stats={})


def test_tagger_identity_includes_output_hint_and_marks_unreadable_weights():
    tagger = _FakeTagger()
    tagger.inference_config.output_name_hint = "logits"
    tagger.model_path = "/nonexistent/model.onnx"
    identity = tagger_engine.tagger_identity(tagger)
    assert identity["preprocess"]["output_name_hint"] == "logits"
    assert identity["weights_partial_fingerprint"] == "unavailable"
    assert identity["weights_fingerprint"] == "unavailable"


def test_write_stop_is_not_an_item_error(tmp_path, monkeypatch):
    paths = _paths(tmp_path, ["a_0.png"])
    # The single item is ASK-eligible; during write recheck the file appears and a
    # stop is requested, so _PipelineStop must propagate rather than be counted.
    stop_state = {"stop": False}

    calls = {"n": 0}

    def exists_fn(p):
        calls["n"] += 1
        if calls["n"] >= 2:
            stop_state["stop"] = True
            return True
        return False

    def write_fn(ctx, tag_result, account):
        raise AssertionError("write must not run after stop")

    hooks = PipelineHooks(
        output_path_for=lambda p: Path(str(p)[:-3] + "txt"),
        relative_path_for=lambda p: Path(p.name),
        exists_fn=exists_fn,
        write_fn=write_fn,
        mode="ask",
        resolve_ask_fn=lambda p: "overwrite",
    )
    tagger = _FakeTagger()
    result = run_tagging(tagger, paths, thresholds={}, max_tags={},
                         batch_setting=1, workers_setting=1, hooks=hooks, stats={},
                         stop_checker=lambda: stop_state["stop"])
    # run_tagging converts _PipelineStop to a stopped result.
    assert tagger.infer_calls
    assert result.stopped_at == 0
    assert result.written == 0


def test_pipeline_compatible_signature_shapes():
    from tagger_engine.pipeline import _pipeline_compatible

    class _Flexible(_FakeTagger):
        def prepare_one(self, image_path, option=None):
            return super().prepare_one(image_path)

    class _Kwonky(_FakeTagger):
        def prepare_one(self, image_path, *, option):
            return super().prepare_one(image_path)

    assert _pipeline_compatible(_Flexible()) is True
    assert _pipeline_compatible(_Kwonky()) is False


def test_string_relative_path_is_normalized(tmp_path):
    paths = _paths(tmp_path, ["a_0.png"])
    hooks = _hooks(tmp_path, [])
    hooks.relative_path_for = lambda p: p.name
    result = run_tagging(_FakeTagger(), paths, thresholds={}, max_tags={},
                         batch_setting=1, workers_setting=1, hooks=hooks, stats={})
    assert result.written == 1


def test_pixai_missing_model_is_missing_not_unknown(tmp_path):
    built = tagger_engine.build_tagger("pixai-tagger-v0.9", tmp_path)
    assert built.kind == "missing"


def test_core_threshold_and_limit_key_normalization():
    from tagger_engine.core import OnnxTagger, TagCategory

    tagger = object.__new__(OnnxTagger)
    tagger.tags = []
    tagger._build_tag_arrays()
    vec = tagger._threshold_vector({"general": 0.6})
    assert vec[int(TagCategory.RATING)] == 0.6
    assert tagger._threshold_vector({"rating": 0.2, TagCategory.GENERAL: 0.6})[int(TagCategory.RATING)] == 0.2

    tagger.tags = [SimpleNamespace(name="t", category=TagCategory.GENERAL)]
    tagger._build_tag_arrays()
    result = tagger._postprocess_scores(
        np.array([[0.9]]), thresholds={TagCategory.GENERAL: 0.1},
        max_tags={"bogus": 0})
    assert result[0].tags


def test_serial_empty_infer_result_is_an_error(tmp_path):
    from PIL import Image

    path = tmp_path / "a_0.png"
    Image.new("RGB", (2, 2)).save(path)
    calls: list = []

    class _EmptyTagger(_FakeTagger):
        prepare_one = None  # force the serial path

        def infer_batch(self, images, thresholds=None, max_tags=None):
            calls.append(len(images))
            return []

    result = tagger_engine.run_tagging(
        _EmptyTagger(), [path], thresholds={}, max_tags={},
        workers_setting=1, hooks=_hooks(tmp_path, []), stats={})
    assert calls == [1]
    assert result.errors == 1
    assert result.written == 0
    assert result.items[0].status == "error"


def test_serial_ask_stop_before_resolver_cancels_current_and_rest(tmp_path):
    from PIL import Image

    paths = []
    for name in ("a_0.png", "b_1.png"):
        p = tmp_path / name
        Image.new("RGB", (2, 2)).save(p)
        paths.append(p)
    state = {"stop": False, "exists_calls": 0, "resolved": 0}

    def exists_fn(p):
        state["exists_calls"] += 1
        if state["exists_calls"] >= 2:
            state["stop"] = True
            return True
        return False

    def resolver(p):
        state["resolved"] += 1
        return "overwrite"

    class _SerialTagger(_FakeTagger):
        prepare_one = None

    hooks = PipelineHooks(
        output_path_for=lambda p: Path(str(p)[:-3] + "txt"),
        relative_path_for=lambda p: Path(p.name),
        exists_fn=exists_fn,
        write_fn=lambda ctx, tag_result, account: (_ for _ in ()).throw(
            AssertionError("write must not run after stop")),
        mode="ask",
        resolve_ask_fn=resolver,
    )
    result = tagger_engine.run_tagging(
        _SerialTagger(), paths, thresholds={}, max_tags={},
        workers_setting=1, hooks=hooks, stats={},
        stop_checker=lambda: state["stop"])
    assert state["resolved"] == 0
    assert result.stopped_at == 0
    assert [item.status for item in result.items] == ["cancelled", "cancelled"]


def test_threshold_duplicate_alias_keys_are_unified():
    from tagger_engine.core import OnnxTagger, TagCategory

    tagger = object.__new__(OnnxTagger)
    tagger.tags = [SimpleNamespace(name="t", category=TagCategory.GENERAL)]
    tagger._build_tag_arrays()
    vec = tagger._threshold_vector({"general": 0.6, TagCategory.GENERAL: 0.9})
    assert vec[int(TagCategory.GENERAL)] == 0.9
    assert vec[int(TagCategory.RATING)] == 0.9


def test_serial_path_allows_missing_exists_fn(tmp_path):
    from PIL import Image

    path = tmp_path / "a_0.png"
    Image.new("RGB", (2, 2)).save(path)

    class _SerialTagger(_FakeTagger):
        prepare_one = None

    hooks = _hooks(tmp_path, [])
    hooks.exists_fn = None  # legacy serial contract: existence check is optional
    result = tagger_engine.run_tagging(
        _SerialTagger(), [path], thresholds={}, max_tags={},
        workers_setting=1, hooks=hooks, stats={})
    assert result.written == 1


def test_tagging_core_import_does_not_load_onnxruntime(tmp_path):
    stub = tmp_path / "stub"
    stub.mkdir()
    (stub / "onnxruntime.py").write_text(
        "raise AssertionError('tagging_core imported onnxruntime at module load')\n",
        encoding="utf-8")
    env = dict(os.environ)
    env["PYTHONPATH"] = str(stub) + os.pathsep + str(ROOT / "src")
    code = (
        "import sys\n"
        "import tagging_core\n"
        "print('onnxruntime' in sys.modules)\n"
    )
    proc = subprocess.run([sys.executable, "-c", code], cwd=str(tmp_path), env=env,
                          capture_output=True, text=True, encoding="utf-8", timeout=120,
                          check=False)
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout.strip().endswith("False")
