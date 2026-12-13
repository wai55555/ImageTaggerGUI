"""tagger_engine パッケージの境界テスト。

- PySide6 を import しないこと
- import 時にファイル書込・config 読込が起きないこと（一時ディレクトリで確認）
- 公開APIだけで一括タグ付けが回ること（フェイクタガー）
- 進捗・停止・破損画像の通知と会計
- 版情報と実効値が取得できること
"""
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np

import tagger_engine
from tagger_engine import PipelineHooks, run_tagging
from tagger_engine.core import PreparedItem, TagCategory, TagPrediction, TagResult

ROOT = Path(__file__).resolve().parent.parent


def _run_fresh_python(code: str, cwd: Path) -> subprocess.CompletedProcess:
    env = dict(os.environ)
    env["PYTHONPATH"] = str(ROOT) + os.pathsep + env.get("PYTHONPATH", "")
    return subprocess.run(
        [sys.executable, "-c", code], cwd=str(cwd), env=env,
        capture_output=True, text=True, timeout=120, check=False,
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
    assert "0.1.0" in proc.stdout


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
    assert tagger_engine.__version__ == "0.1.0"
    assert tagger_engine.engine_version() == "0.1.0"
    assert tagger_engine.preprocess_version()
    assert isinstance(tagger_engine.ort_version(), str)
    identity = tagger_engine.tagger_identity(_FakeTagger())
    assert identity["engine_version"] == "0.1.0"
    assert identity["effective_provider"] == "CPUExecutionProvider"
    assert identity["tag_count"] == 1
    assert identity["input_size"] == 8
