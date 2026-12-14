"""ONNX タグ付けパイプライン（前処理プール＋単一セッションのバッチ推論）のテスト。

フェイクタガーで会計・順序・ASK flush・停止・失敗分離・有界性を固定する。
実セッションは使わない（前処理等価性と形状検証だけは実物部品を使う）。
"""
import os
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import numpy as np
import pytest
from PIL import Image, ImageOps
from tagger_engine import core as engine_core
from tagger_engine.core import (
    InferenceConfig,
    OnnxTagger,
    PreparedItem,
    TagCategory,
    TagPrediction,
    TagResult,
)
from tagger_engine.pipeline import _pipeline_compatible, _TaggingPipeline

import tagging_core
from batch_types import ExistingFileMode, OverwriteDecision


def _result_for(idx: int) -> TagResult:
    return TagResult(tags=[TagPrediction(name=f"tag{idx}", score=0.9, category=TagCategory.GENERAL)])


class _FakePipelineTagger:
    """パイプライン用インターフェースを全て持つフェイク。"""

    def __init__(self, *, input_size=8, fixed_dim=None, fail_load=(), fail_prep=(),
                 fail_infer_predicate=None, delays=None):
        self.session = object()
        self.inference_config = SimpleNamespace(input_size=input_size, extra_inputs=())
        self.tags = [SimpleNamespace(name=f"t{i}", category=TagCategory.GENERAL) for i in range(4)]
        self.tag_meta_lookup = {}
        self.effective_provider = "CUDAExecutionProvider"
        self.input_batch_dim = fixed_dim
        self.unsupported_reason = None
        self.fail_load = set(fail_load)
        self.fail_prep = set(fail_prep)
        self.fail_infer_predicate = fail_infer_predicate
        self.delays = delays or {}
        self.infer_calls: list[tuple[int, ...]] = []
        self.prepare_started = 0
        self.max_unconsumed = 0
        self._unconsumed = 0
        self._lock = threading.Lock()

    def prepare_one(self, image_path):
        idx = int(Path(image_path).stem.split("_")[-1])
        with self._lock:
            self.prepare_started += 1
            self._unconsumed += 1
            self.max_unconsumed = max(self.max_unconsumed, self._unconsumed)
        delay = self.delays.get(idx, 0.0)
        if delay:
            time.sleep(delay)
        item = PreparedItem()
        item.load_s = 0.001
        item.preprocess_s = 0.002
        if idx in self.fail_load:
            item.error_kind = "load"
            item.error = RuntimeError("cannot open")
            return item
        if idx in self.fail_prep:
            item.error_kind = "inference"
            item.error = RuntimeError("preprocess boom")
            return item
        item.tensor = np.full((3, 2, 2), idx, dtype=np.float32)
        item.nbytes = int(item.tensor.nbytes)
        return item

    def infer_prepared(self, prepared_list, thresholds=None, max_tags=None, stats=None):
        idxs = tuple(int(item.tensor[0, 0, 0]) for item in prepared_list)
        self.infer_calls.append(idxs)
        with self._lock:
            self._unconsumed -= len(idxs)
        if self.fail_infer_predicate is not None and self.fail_infer_predicate(idxs):
            raise RuntimeError("inference boom")
        if stats is not None:
            stats['inference_s'] = float(stats.get('inference_s', 0.0)) + 0.001
            stats['postprocess_s'] = float(stats.get('postprocess_s', 0.0)) + 0.001
        return [_result_for(i) for i in idxs]

    def infer_prepared_scores(self, prepared_list):
        return np.array([[0.5] * len(self.tags) for _ in prepared_list], dtype=np.float64)

    def infer_batch(self, images, thresholds=None, max_tags=None):
        raise AssertionError("legacy infer_batch must not be called on the pipeline path")


class _FakeLegacyTagger:
    """infer_batch しか持たないフェイク（直列経路へ落ちること）。"""

    def __init__(self):
        self.tag_meta_lookup = {}
        self.calls = 0

    def infer_batch(self, images, thresholds=None, max_tags=None):
        self.calls += 1
        return [_result_for(0)]


def _settings(tmp_path, mode=ExistingFileMode.OVERWRITE, batch=2, workers=2, extra=None):
    settings = {
        'INPUT_DIR': tmp_path,
        'EXISTING_FILE_MODE': mode,
        'TAG_THRESHOLDS': {},
        'MAX_TAGS_PER_CATEGORY': {TagCategory.GENERAL: 55},
        'ENABLE_SOLO_LIMIT': False,
        'CONVERT_UNDERSCORE': False,
        'ONNX_BATCH_SIZE': batch,
        'ONNX_PREPROCESS_WORKERS': workers,
        'ONNX_THREADS': 0,
    }
    if extra:
        settings.update(extra)
    return settings


def _images(tmp_path: Path, count: int) -> list[Path]:
    paths = []
    for i in range(count):
        p = tmp_path / f"img_{i}.png"
        p.write_bytes(b"fake")
        paths.append(p)
    return paths


def _real_images(tmp_path: Path, count: int) -> list[Path]:
    paths = []
    for i in range(count):
        path = tmp_path / f"img_{i}.png"
        Image.new("RGB", (8, 8), (120, 80, 40)).save(path)
        paths.append(path)
    return paths


def _run(tagger, settings, paths, **kw):
    logs: list[tuple[str, str]] = []
    progress: list[tuple[int, int]] = []
    changes_out: list = []
    failed: list[Path] = []
    stats: dict = {}
    result_changes = tagging_core.process_image_loop(
        tagger, settings, paths,
        decision_resolver=kw.get("resolver"),
        log_gui=lambda m, c="black": logs.append((m, c)),
        stop_checker=kw.get("stop_checker"),
        get_string=None,
        progress_cb=lambda d, t: progress.append((d, t)),
        failed_paths=failed,
        changes_out=changes_out,
        stats=stats,
        force_legacy=kw.get("force_legacy", False),
    )
    return SimpleNamespace(
        changes=result_changes, logs=logs, progress=progress,
        changes_out=changes_out, failed=failed, stats=stats,
    )


def _accounting_ok(tmp_path, paths, out):
    total = len(paths)
    # サマリ相当の内訳は txt と failed から逆算するのではなく、戻り値と
    # changes_out の件数で会計の保存性を見る（詳細は各テストで個別に assert）。
    assert len(out.changes) == len(out.changes_out)
    return total


# ---------------------------------------------------------------------------
# 基本形と会計
# ---------------------------------------------------------------------------

def test_pipeline_writes_all_items_in_order(tmp_path):
    paths = _images(tmp_path, 5)
    tagger = _FakePipelineTagger()
    out = _run(tagger, _settings(tmp_path, batch=2), paths)
    txts = [Path(str(p)[:-3] + "txt").read_text(encoding="utf-8") for p in paths]
    assert txts == [f"tag{i}" for i in range(5)]
    assert [c.path for c in out.changes] == [Path(str(p)[:-3] + "txt") for p in paths]
    assert out.failed == []
    assert out.stats['final_cap'] >= 2
    assert out.stats['load_s'] > 0 and out.stats['preprocess_worker_s'] > 0
    assert out.stats['write_s'] >= 0
    assert out.progress[-1] == (5, 5)


def test_pipeline_preprocess_failures_are_accounted_by_kind(tmp_path):
    paths = _images(tmp_path, 4)
    tagger = _FakePipelineTagger(fail_load={1}, fail_prep={2})
    out = _run(tagger, _settings(tmp_path, batch=2), paths)
    assert out.failed == [paths[1], paths[2]]
    assert Path(str(paths[0])[:-3] + "txt").exists()
    assert Path(str(paths[3])[:-3] + "txt").exists()
    joined = "\n".join(m for m, _ in out.logs)
    assert "読み込みに失敗" in joined or "Image_Load_Failed" in joined or "load" in joined.lower()
    # 会計: 書けた2 + 失敗2 = 4
    assert len(out.changes) + len(out.failed) == 4


def test_pipeline_inference_failure_halves_and_isolates(tmp_path):
    paths = _images(tmp_path, 4)
    tagger = _FakePipelineTagger(
        fail_infer_predicate=lambda idxs: 2 in idxs)
    out = _run(tagger, _settings(tmp_path, batch=4), paths)
    assert out.failed == [paths[2]]
    assert len(out.changes) == 3
    assert out.stats['halved'] is True
    assert out.stats['final_cap'] < 4
    assert out.stats['inference_errors'] >= 1


def test_pipeline_single_inference_failure_is_an_item_error(tmp_path):
    paths = _images(tmp_path, 3)
    tagger = _FakePipelineTagger(fail_infer_predicate=lambda idxs: idxs == (1,))
    out = _run(tagger, _settings(tmp_path, batch=1), paths)
    assert out.failed == [paths[1]]
    assert len(out.changes) == 2
    assert out.stats['inference_errors'] == 1


def test_pipeline_completion_order_is_input_order_despite_reverse_preprocess(tmp_path):
    paths = _images(tmp_path, 4)
    # 先頭ほど遅い前処理で完了順を逆転させる。
    tagger = _FakePipelineTagger(delays={0: 0.25, 1: 0.15, 2: 0.05, 3: 0.0})
    out = _run(tagger, _settings(tmp_path, batch=2, workers=4), paths)
    assert [c.path.name for c in out.changes] == [f"img_{i}.txt" for i in range(4)]
    progress_values = [d for d, _ in out.progress]
    assert progress_values == sorted(progress_values)
    assert out.progress[-1] == (4, 4)


# ---------------------------------------------------------------------------
# 適格判定: 重複 / 既存 / APPEND / unchanged
# ---------------------------------------------------------------------------

def test_pipeline_duplicate_output_is_skipped_with_reason(tmp_path):
    a_png = tmp_path / "img_0.png"
    a_jpg = tmp_path / "img_0.jpg"
    a_png.write_bytes(b"x")
    a_jpg.write_bytes(b"x")
    # duplicate 判定は index 付きの名前ではなく出力 txt で行われるため、
    # ファイル名は img_0.* で揃える（_images の連番命名とは別に用意）。
    tagger = _FakePipelineTagger()
    out = _run(tagger, _settings(tmp_path, batch=2), [a_png, a_jpg])
    assert len(out.changes) == 1
    assert out.failed == []
    joined = "\n".join(m for m, _ in out.logs)
    assert "Tag_Skipped_Duplicate_Output" in joined


def test_pipeline_skip_mode_existing_txt(tmp_path):
    paths = _images(tmp_path, 2)
    existing = Path(str(paths[1])[:-3] + "txt")
    existing.write_text("keep me", encoding="utf-8")
    tagger = _FakePipelineTagger()
    out = _run(tagger, _settings(tmp_path, mode=ExistingFileMode.SKIP, batch=2), paths)
    assert existing.read_text(encoding="utf-8") == "keep me"
    assert len(out.changes) == 1
    assert out.failed == []


def test_pipeline_write_rechecks_file_created_during_inference_skip(tmp_path):
    # 先読み後に作られた.txtは、SKIPモードでは書込直前に再確認して残す。
    paths = _images(tmp_path, 2)
    created = Path(str(paths[1])[:-3] + "txt")
    tagger = _FakePipelineTagger()
    orig_infer = tagger.infer_prepared

    def infer_creating_txt(prepared_list, **kw):
        created.write_text("external", encoding="utf-8")
        return orig_infer(prepared_list, **kw)

    tagger.infer_prepared = infer_creating_txt
    out = _run(tagger, _settings(tmp_path, mode=ExistingFileMode.SKIP, batch=2), paths)
    assert created.read_text(encoding="utf-8") == "external"
    assert len(out.changes) == 1
    assert out.failed == []


def test_pipeline_write_rechecks_file_created_during_inference_append(tmp_path):
    # APPENDでも、先読み後に作られた.txtへは置き換えず追記する。
    paths = _images(tmp_path, 1)
    created = Path(str(paths[0])[:-3] + "txt")
    tagger = _FakePipelineTagger()
    orig_infer = tagger.infer_prepared

    def infer_creating_txt(prepared_list, **kw):
        created.write_text("external", encoding="utf-8")
        return orig_infer(prepared_list, **kw)

    tagger.infer_prepared = infer_creating_txt
    out = _run(tagger, _settings(tmp_path, mode=ExistingFileMode.APPEND, batch=2), paths)
    assert created.read_text(encoding="utf-8") == "external, tag0"
    assert out.changes[0].was_append is True
    assert out.failed == []


def test_pipeline_append_merges_and_marks_append(tmp_path):
    paths = _images(tmp_path, 1)
    txt = Path(str(paths[0])[:-3] + "txt")
    txt.write_text("oldtag", encoding="utf-8")
    tagger = _FakePipelineTagger()
    out = _run(tagger, _settings(tmp_path, mode=ExistingFileMode.APPEND, batch=2), paths)
    assert txt.read_text(encoding="utf-8") == "oldtag, tag0"
    assert out.changes[0].was_append is True
    assert out.changes[0].added_tags == ("tag0",)


def test_pipeline_overwrite_same_content_is_unchanged(tmp_path):
    paths = _images(tmp_path, 1)
    txt = Path(str(paths[0])[:-3] + "txt")
    txt.write_text("tag0", encoding="utf-8")
    tagger = _FakePipelineTagger()
    out = _run(tagger, _settings(tmp_path, batch=2), paths)
    assert out.changes == []
    assert txt.read_text(encoding="utf-8") == "tag0"


def test_pipeline_changes_out_keeps_initial_entries(tmp_path):
    paths = _images(tmp_path, 2)
    tagger = _FakePipelineTagger()
    sentinel = SimpleNamespace(path=tmp_path / "prev.txt", was_append=False)
    changes_out = [sentinel]
    tagging_core.process_image_loop(
        tagger, _settings(tmp_path, batch=2), paths,
        decision_resolver=None, log_gui=None, stop_checker=None, get_string=None,
        failed_paths=[], changes_out=changes_out,
    )
    assert changes_out[0] is sentinel
    assert len(changes_out) == 3


# ---------------------------------------------------------------------------
# ASK flush
# ---------------------------------------------------------------------------

def test_pipeline_ask_flushes_prior_items_before_dialog(tmp_path):
    paths = _images(tmp_path, 3)
    existing_txt = Path(str(paths[2])[:-3] + "txt")
    existing_txt.write_text("old", encoding="utf-8")
    tagger = _FakePipelineTagger()
    seen: dict = {}

    def resolver(path):
        seen["path"] = path
        seen["prior_written"] = Path(str(paths[0])[:-3] + "txt").exists() and \
            Path(str(paths[1])[:-3] + "txt").exists()
        return OverwriteDecision.OVERWRITE

    out = _run(tagger, _settings(tmp_path, mode=ExistingFileMode.ASK, batch=3),
               paths, resolver=resolver)
    assert seen["prior_written"] is True
    assert len(out.changes) == 3
    assert existing_txt.read_text(encoding="utf-8") == "tag2"


def test_pipeline_ask_skip_decision(tmp_path):
    paths = _images(tmp_path, 2)
    existing_txt = Path(str(paths[1])[:-3] + "txt")
    existing_txt.write_text("old", encoding="utf-8")
    tagger = _FakePipelineTagger()
    out = _run(tagger, _settings(tmp_path, mode=ExistingFileMode.ASK, batch=2),
               paths, resolver=lambda p: OverwriteDecision.SKIP)
    assert existing_txt.read_text(encoding="utf-8") == "old"
    assert len(out.changes) == 1
    assert out.failed == []


def test_pipeline_stop_before_ask_never_calls_resolver(tmp_path):
    paths = _images(tmp_path, 2)
    existing_txt = Path(str(paths[0])[:-3] + "txt")
    existing_txt.write_text("old", encoding="utf-8")
    tagger = _FakePipelineTagger()
    calls: list = []

    def resolver(path):
        calls.append(path)
        return OverwriteDecision.OVERWRITE

    out = _run(tagger, _settings(tmp_path, mode=ExistingFileMode.ASK, batch=2),
               paths, resolver=resolver, stop_checker=lambda: True)
    assert calls == []
    # ASK 対象は停止残件として error/failed に寄せられる。
    assert out.failed == paths
    assert out.changes == []


def test_pipeline_stop_midway_accounts_everything(tmp_path):
    paths = _images(tmp_path, 6)
    tagger = _FakePipelineTagger()
    state = {"stop": False}

    def progress(done, total):
        if done >= 2:
            state["stop"] = True

    logs: list = []
    failed: list[Path] = []
    changes = tagging_core.process_image_loop(
        tagger, _settings(tmp_path, batch=2), paths,
        decision_resolver=None,
        log_gui=lambda m, c="black": logs.append(m),
        stop_checker=lambda: state["stop"],
        get_string=None,
        progress_cb=progress,
        failed_paths=failed,
        changes_out=[],
        stats={},
    )
    # 書けた分 + failed 分で全件を説明できる（会計の保存性）。
    assert len(changes) + len(failed) == 6
    assert len(changes) >= 2


# ---------------------------------------------------------------------------
# 有界ウィンドウと固定バッチ
# ---------------------------------------------------------------------------

def test_pipeline_window_is_bounded(tmp_path):
    paths = _images(tmp_path, 10)
    tagger = _FakePipelineTagger(delays={i: 0.02 for i in range(10)})
    out = _run(tagger, _settings(tmp_path, batch=2, workers=2), paths)
    assert len(out.changes) == 10
    # ウィンドウ上限はバッチ×2=4（投入−推論消費の最大値で見る）。
    assert tagger.max_unconsumed <= 4


def test_pipeline_large_explicit_batch_does_not_deadlock(tmp_path):
    paths = _images(tmp_path, 70)
    tagger = _FakePipelineTagger()
    out = _run(tagger, _settings(tmp_path, batch=64, workers=2), paths)
    assert len(out.changes) == 70
    assert out.failed == []


def test_pipeline_fixed_batch_failure_errors_the_rest(tmp_path):
    paths = _images(tmp_path, 5)
    tagger = _FakePipelineTagger(
        fixed_dim=3, fail_infer_predicate=lambda idxs: True)
    out = _run(tagger, _settings(tmp_path, batch=2), paths)
    assert out.changes == []
    assert out.failed == paths
    assert out.stats['final_cap'] == 3
    assert out.stats['halved'] is False


# ---------------------------------------------------------------------------
# フェイク互換と force_legacy
# ---------------------------------------------------------------------------

def test_legacy_fallback_for_tagger_without_pipeline_interface(tmp_path):
    paths = _real_images(tmp_path, 2)
    tagger = _FakeLegacyTagger()
    settings = _settings(tmp_path, batch=2)
    del settings['ONNX_BATCH_SIZE']  # 旧形式 settings dict でも動くこと
    del settings['ONNX_PREPROCESS_WORKERS']
    del settings['ONNX_THREADS']
    out = _run(tagger, settings, paths)
    assert tagger.calls == 2
    assert len(out.changes) == 2


def test_force_legacy_uses_serial_path_even_for_pipeline_tagger(tmp_path):
    paths = _real_images(tmp_path, 2)
    tagger = _FakePipelineTagger()
    # 直列経路は infer_batch を呼ぶため、フェイクに実装を生やす。
    tagger.infer_batch = lambda images, thresholds=None, max_tags=None: [_result_for(0)]
    out = _run(tagger, _settings(tmp_path, batch=2), paths, force_legacy=True)
    assert tagger.prepare_started == 0
    assert len(out.changes) == 2
    assert out.stats['final_cap'] == 1
    assert out.stats['eligibility_s'] == 0.0


def test_unsupported_tagger_errors_without_inference_or_dialog(tmp_path):
    paths = _images(tmp_path, 3)
    existing_txt = Path(str(paths[1])[:-3] + "txt")
    existing_txt.write_text("old", encoding="utf-8")
    tagger = _FakePipelineTagger()
    tagger.unsupported_reason = "主入力の次元が4次元ではありません"

    def prepare_one_must_not_run(path):
        raise AssertionError("prepare_one must not run for unsupported tagger")

    tagger.prepare_one = prepare_one_must_not_run
    resolver_calls: list = []
    out = _run(
        tagger, _settings(tmp_path, mode=ExistingFileMode.ASK, batch=2), paths,
        resolver=lambda p: resolver_calls.append(p) or OverwriteDecision.OVERWRITE)
    assert resolver_calls == []
    assert out.stats['final_cap'] == 0
    # 既存txtのあるASK対象も含め、全件が error/failed に寄る。
    assert out.failed == paths
    assert out.changes == []


# ---------------------------------------------------------------------------
# 前処理等価性（実物部品）
# ---------------------------------------------------------------------------

def _bare_tagger(input_size=16, extra_inputs=("padding_mask",)):
    tagger = object.__new__(OnnxTagger)
    tagger.inference_config = InferenceConfig(
        input_size=input_size, extra_inputs=extra_inputs)
    tagger.get_string = engine_core._get_string
    return tagger


def _legacy_tensor(tagger, path: Path):
    with Image.open(engine_core.long_path_str(path)) as opened:
        image = ImageOps.exif_transpose(opened)
        image.load()
    cfg = tagger.inference_config
    if cfg.alpha_background_rgb is None:
        image = image.convert("RGB")
    else:
        image = engine_core.flatten_alpha_to_rgb(image, cfg.alpha_background_rgb)
    return tagger.prepare_batch_from_rgb_np([np.asarray(image, dtype=np.uint8)])


def test_prepare_one_matches_legacy_tensor(tmp_path):
    tagger = _bare_tagger()
    samples: dict[str, Image.Image] = {
        "rgb": Image.new("RGB", (20, 12), (10, 20, 30)),
        "rgba": Image.new("RGBA", (20, 12), (200, 100, 50, 0)),
        "gray": Image.new("L", (20, 12), 128),
        "palette": Image.new("P", (20, 12), 1),
    }
    samples["palette"].putpalette([0, 0, 0, 255, 0, 0] + [0, 0, 0] * 254)
    for name, image in samples.items():
        path = tmp_path / f"{name}.png"
        image.save(path)
        item = tagger.prepare_one(path)
        assert item.error_kind is None, (name, item.error)
        batch, extras = _legacy_tensor(tagger, path)
        assert np.array_equal(item.tensor, batch[0]), name
        assert np.array_equal(item.extra_inputs["padding_mask"], extras["padding_mask"][0]), name


def test_prepare_one_exif_orientation_applied(tmp_path):
    tagger = _bare_tagger()
    path = tmp_path / "exif.jpg"
    image = Image.new("RGB", (24, 8), (255, 0, 0))
    exif = ImageOps.ExifTags  # noqa: F841 (属性参照の存在確認)
    pil_exif = image.getexif()
    pil_exif[274] = 6  # Orientation: 90度回転
    image.save(path, exif=pil_exif)
    item = tagger.prepare_one(path)
    assert item.error_kind is None
    batch, _ = _legacy_tensor(tagger, path)
    assert np.array_equal(item.tensor, batch[0])


def test_prepare_one_error_classification(tmp_path):
    tagger = _bare_tagger()
    not_image = tmp_path / "broken.png"
    not_image.write_bytes(b"this is not an image")
    item = tagger.prepare_one(not_image)
    assert item.error_kind == "load"
    assert item.error is not None


# ---------------------------------------------------------------------------
# 設定・自動値・シード・非対応判定
# ---------------------------------------------------------------------------

def test_hidden_setting_normalization():
    from app_settings import normalize_hidden_onnx_value as norm
    assert norm("70", 64) == 64
    assert norm("0", 64) == 0
    assert norm("-3", 64) == 0
    assert norm("abc", 64) == 0
    assert norm("1.5", 64) == 0
    assert norm(True, 64) == 0
    assert norm(2.0, 16) == 2
    assert norm(99, 16) == 16
    assert norm(None, 64) == 0


def test_hidden_settings_parse_and_defaults():
    import configparser

    import app_settings as aps

    config = configparser.ConfigParser(interpolation=None)
    config.read_dict({
        'Paths': {'input_dir': '.', 'model_dir': 'm', 'model_filename': 'model.onnx'},
        'Thresholds': {}, 'Limits': {},
        'Behavior': {
            'enable_solo_character_limit': 'True', 'convert_underscore_to_space': 'True',
            'onnx_batch_size': '70', 'onnx_preprocess_workers': '99',
        },
        'Window': {}, 'Model': {}, 'Caption': {}, 'Vlm': {}, 'Debug': {'debug_log': 'False'},
    })
    settings = aps.load_settings(config)
    assert settings.behavior.onnx_batch_size == 64
    assert settings.behavior.onnx_preprocess_workers == 16
    assert aps.get_default_config()['Behavior']['onnx_batch_size'] == '0'
    assert aps.get_default_config()['Behavior']['onnx_preprocess_workers'] == '0'


def test_auto_value_formulas():
    assert engine_core.auto_batch_value("gpu", 448) == 16
    assert engine_core.auto_batch_value("gpu", 512) == 16
    assert engine_core.auto_batch_value("gpu", 1008) == 4
    assert engine_core.auto_batch_value("cpu", 448) == 4
    assert engine_core.auto_workers_value("gpu", logical_cores=20) == 4
    assert engine_core.auto_workers_value("gpu", logical_cores=1) == 1
    assert engine_core.auto_workers_value("cpu", logical_cores=20) == 2
    assert engine_core.auto_workers_value("cpu", logical_cores=4) == 1
    assert engine_core.auto_workers_value("cpu", logical_cores=8, onnx_threads=6) == 2
    batch, workers = engine_core.resolve_batch_workers(
        provider_class="gpu", input_size=448, batch_setting=0, workers_setting=0,
        logical_cores=20)
    assert (batch, workers) == (16, 4)
    batch, workers = engine_core.resolve_batch_workers(
        provider_class="cpu", input_size=448, batch_setting=70, workers_setting=99,
        logical_cores=20)
    assert (batch, workers) == (64, 16)


def test_seed_pure_function_matches_controller(tmp_path):
    import model_mode_controller as mmc

    ui_cfg = {
        "categories": ["general", "character", "rating"],
        "default_threshold": 0.44,
        "default_character_threshold": 0.66,
        "default_thresholds": {"rating": 0.77},
        "default_limits": {"general": 42},
    }
    thresholds, limits = engine_core.seed_thresholds_limits(ui_cfg)
    controller = object.__new__(mmc.ModelModeController)
    for category in ui_cfg["categories"]:
        assert thresholds[category] == controller._model_default_threshold(ui_cfg, category)
        assert limits[category] == controller._model_default_limit(ui_cfg, category)
    # 既定形も遮断済みで返る（未宣言カテゴリは閾値1.1・上限0）。
    assert thresholds["artist"] == 1.1 and limits["artist"] == 0
    assert thresholds["general"] == 0.44


def test_build_inference_config_unsupported_fields_fall_back():
    cfg = engine_core.build_inference_config({"inference": {
        "input_size": -5,
        "extra_inputs": "padding_mask",
        "pad_color_rgb": [0, 0, 999],
        "alpha_background_rgb": [255, 255],
        "normalize_std": [0.0, 1.0, 1.0],
        "rescale_to_unit": "yes",
        "output_name": 123,
    }})
    assert cfg.unsupported_reason is not None
    assert cfg.input_size == 448
    assert cfg.extra_inputs == ()
    assert cfg.pad_color_rgb == (0, 0, 0)
    assert cfg.alpha_background_rgb == (255, 255, 255)
    assert cfg.normalize_mean is None and cfg.normalize_std is None
    assert cfg.rescale_to_unit is True
    assert cfg.output_name_hint is None


def test_build_inference_config_length_errors_still_raise():
    with pytest.raises(ValueError):
        engine_core.build_inference_config({"inference": {"normalize_mean": [0.5, 0.5]}})


def _fake_input(name, shape, dtype="tensor(float)"):
    return SimpleNamespace(name=name, shape=shape, dtype=dtype)


def test_pipeline_shape_detection():
    tagger = _bare_tagger(input_size=16, extra_inputs=())
    # 動的バッチは対応、F は None。
    reason = tagger._detect_pipeline_shape([_fake_input("input", ["N", 3, 16, 16])])
    assert reason is None and tagger.input_batch_dim is None
    # 固定バッチ。
    reason = tagger._detect_pipeline_shape([_fake_input("input", [8, 3, 16, 16])])
    assert reason is None and tagger.input_batch_dim == 8
    # rank が違う。
    assert tagger._detect_pipeline_shape([_fake_input("input", [3, 16, 16])]) is not None
    # 入力空。
    assert tagger._detect_pipeline_shape([]) is not None
    # 空間次元不一致。
    assert tagger._detect_pipeline_shape([_fake_input("input", ["N", 3, 32, 16])]) is not None
    # dtype 不一致。
    assert tagger._detect_pipeline_shape(
        [_fake_input("input", ["N", 3, 16, 16], dtype="tensor(int32)")]) is not None
    # F が 64 超。
    assert tagger._detect_pipeline_shape([_fake_input("input", [128, 3, 16, 16])]) is not None


def test_pipeline_shape_detection_padding_mask_and_extras():
    tagger = _bare_tagger(input_size=16, extra_inputs=("padding_mask",))
    main = _fake_input("input", ["N", 3, 16, 16])
    ok_mask = _fake_input("padding_mask", ["N", 16, 16], dtype="tensor(bool)")
    assert tagger._detect_pipeline_shape([main, ok_mask]) is None
    bad_dtype = _fake_input("padding_mask", ["N", 16, 16], dtype="tensor(float)")
    assert tagger._detect_pipeline_shape([main, bad_dtype]) is not None
    # 生成する追加入力がセッションに無い。
    assert tagger._detect_pipeline_shape([main]) is not None
    # コードが生成できない追加入力名（padding_mask以外）はセッションにあっても非対応。
    tagger2 = _bare_tagger(input_size=16, extra_inputs=("some_extra",))
    some_extra = _fake_input("some_extra", ["N", 16, 16], dtype="tensor(bool)")
    assert tagger2._detect_pipeline_shape([main, some_extra]) is not None
    # 主入力名と同一の追加入力名も非対応。
    tagger3 = _bare_tagger(input_size=16, extra_inputs=("input",))
    assert tagger3._detect_pipeline_shape([main]) is not None
    # 追加入力の固定バッチが主入力の動的と合わない。
    fixed_mask = _fake_input("padding_mask", [4, 16, 16], dtype="tensor(bool)")
    assert tagger._detect_pipeline_shape([main, fixed_mask]) is not None


# ---------------------------------------------------------------------------
# infer_prepared_scores と結果形状
# ---------------------------------------------------------------------------

class _FakeSession:
    def __init__(self, scores):
        self._scores = scores
        self.calls = 0

    def run(self, names, feed):
        self.calls += 1
        return [self._scores]


def _bare_session_tagger(scores, *, fixed_dim=None, tags=3):
    tagger = object.__new__(OnnxTagger)
    tagger.inference_config = InferenceConfig(input_size=16, output_activation="none")
    tagger.session = _FakeSession(scores)
    tagger.input_name = "input"
    tagger.output_name = "prediction"
    tagger.tags = [SimpleNamespace(name=f"t{i}", category=TagCategory.GENERAL) for i in range(tags)]
    tagger.tag_meta_lookup = {}
    tagger.input_batch_dim = fixed_dim
    tagger.unsupported_reason = None
    tagger.effective_provider = "CPUExecutionProvider"
    tagger._build_tag_arrays()
    return tagger


def _prep(idx):
    item = PreparedItem()
    item.tensor = np.full((3, 16, 16), idx, dtype=np.float32)
    item.nbytes = int(item.tensor.nbytes)
    return item


def test_infer_prepared_scores_matches_infer_prepared_rows():
    scores = np.array([[0.9, 0.1, 0.2], [0.3, 0.8, 0.1]], dtype=np.float32)
    tagger = _bare_session_tagger(scores)
    prepared = [_prep(0), _prep(1)]
    raw = tagger.infer_prepared_scores(prepared)
    assert raw.shape == (2, 3)
    assert np.allclose(raw, scores.astype(np.float64))
    results = tagger.infer_prepared(prepared, thresholds={}, max_tags={})
    got = [[p.score for p in r.tags] for r in results]
    assert got[0] == [pytest.approx(0.9), pytest.approx(0.2), pytest.approx(0.1)]


def test_infer_prepared_fixed_batch_pads_and_discards_dummy_rows():
    scores = np.array([[0.9, 0.1, 0.2], [0.9, 0.1, 0.2], [0.3, 0.8, 0.1]], dtype=np.float32)
    tagger = _bare_session_tagger(scores, fixed_dim=3)
    results = tagger.infer_prepared([_prep(0), _prep(1)], thresholds={}, max_tags={})
    assert len(results) == 2


def test_infer_prepared_rejects_bad_shape():
    tagger = _bare_session_tagger(np.zeros((2, 2), dtype=np.float32), tags=3)
    with pytest.raises(ValueError):
        tagger.infer_prepared([_prep(0), _prep(1)])
    tagger2 = _bare_session_tagger(np.zeros((3,), dtype=np.float32))
    with pytest.raises(ValueError):
        tagger2.infer_prepared([_prep(0)])


# ---------------------------------------------------------------------------
# 修正指示対応: 後発非対応化 / ASK中停止 / 停止残件会計 / 致命的例外 / ログ例外
# ---------------------------------------------------------------------------

def test_late_unsupported_after_first_inference_failures(tmp_path):
    paths = _images(tmp_path, 4)
    tagger = _FakePipelineTagger(fail_infer_predicate=lambda idxs: True)
    tagger._has_unconfigured_session_inputs = True
    out = _run(tagger, _settings(tmp_path, batch=2, workers=1), paths)
    assert tagger.unsupported_reason  # 後発で設定される
    assert out.stats['final_cap'] == 0
    assert out.changes == []
    assert out.failed == paths
    # 先行失敗件は通常の推論errorとして残り、残りは推論なしでerror化される。
    assert out.stats['inference_errors'] >= 1


def test_no_late_unsupported_after_a_successful_inference(tmp_path):
    paths = _images(tmp_path, 3)
    tagger = _FakePipelineTagger(fail_infer_predicate=lambda idxs: idxs == (2,))
    tagger._has_unconfigured_session_inputs = True
    out = _run(tagger, _settings(tmp_path, batch=1, workers=1), paths)
    assert tagger.unsupported_reason is None
    assert out.failed == [paths[2]]
    assert len(out.changes) == 2


def test_ask_answer_after_stop_during_dialog_still_processes_that_item(tmp_path):
    paths = _images(tmp_path, 3)
    existing_txt = Path(str(paths[1])[:-3] + "txt")
    existing_txt.write_text("old", encoding="utf-8")
    tagger = _FakePipelineTagger()
    state = {"stop": False}

    def resolver(path):
        state["stop"] = True  # ダイアログ表示中に停止が入る
        return OverwriteDecision.OVERWRITE

    out = _run(tagger, _settings(tmp_path, mode=ExistingFileMode.ASK, batch=2),
               paths, resolver=resolver, stop_checker=lambda: state["stop"])
    # 回答した1件は処理され、後続は停止残件として failed になる。
    assert existing_txt.read_text(encoding="utf-8") == "tag1"
    assert len(out.changes) == 2
    assert out.failed == [paths[2]]


def test_stop_accounting_with_duplicate_outputs(tmp_path):
    p0 = tmp_path / "img_0.png"
    p1 = tmp_path / "img_0.jpg"  # p0 と同じ img_0.txt を共有する重複
    p2 = tmp_path / "img_2.png"
    p3 = tmp_path / "img_3.png"
    for p in (p0, p1, p2, p3):
        p.write_bytes(b"x")
    tagger = _FakePipelineTagger()
    out = _run(tagger, _settings(tmp_path, batch=2), [p0, p1, p2, p3],
               stop_checker=lambda: True)
    # 書けた0 + skipped(重複1) + errors(3) == total 4。二重計上なし。
    assert out.changes == []
    assert out.failed == [p0, p2, p3]
    assert not (tmp_path / "img_0.txt").exists()


def test_stop_before_any_submit_prepares_nothing(tmp_path):
    paths = _images(tmp_path, 3)
    tagger = _FakePipelineTagger()
    out = _run(tagger, _settings(tmp_path, batch=2), paths, stop_checker=lambda: True)
    assert tagger.prepare_started == 0
    assert tagger.infer_calls == []
    assert out.failed == paths


def test_checkpoint_before_inference_prevents_infer(tmp_path):
    paths = _images(tmp_path, 2)
    state = {"stop": False}
    tagger = _FakePipelineTagger(delays={0: 0.15, 1: 0.15})
    orig_prepare = tagger.prepare_one

    def prepare_then_stop(path):
        item = orig_prepare(path)
        if Path(path).stem.endswith("_0"):
            state["stop"] = True
        return item

    tagger.prepare_one = prepare_then_stop
    out = _run(tagger, _settings(tmp_path, batch=2, workers=2), paths,
               stop_checker=lambda: state["stop"])
    assert tagger.infer_calls == []
    assert out.failed == paths


def test_fatal_eligibility_accounts_prior_items_without_new_inference(tmp_path):
    inside = tmp_path / "in"
    inside.mkdir()
    p0 = inside / "img_0.png"
    p1 = inside / "img_1.png"
    p_out = tmp_path / "outside_2.png"  # INPUT_DIR 外で relative_to が落ちる
    p3 = inside / "img_3.png"
    for p in (p0, p1, p_out, p3):
        p.write_bytes(b"x")
    tagger = _FakePipelineTagger(delays={0: 0.2, 1: 0.2})
    failed: list[Path] = []
    changes_out: list = []
    with pytest.raises(ValueError):
        tagging_core.process_image_loop(
            tagger, _settings(inside, batch=4, workers=2), [p0, p1, p_out, p3],
            decision_resolver=None, log_gui=None, stop_checker=None, get_string=None,
            progress_cb=None, failed_paths=failed, changes_out=changes_out, stats={},
        )
    # 推論は始めない（ infer_calls は空 ）。
    assert tagger.infer_calls == []
    assert changes_out == []
    # 現在indexと先行適格件は入力順に failed。後続PENDINGは入れない。
    assert failed == [p0, p1, p_out]


def test_progress_exception_keeps_written_change_and_no_double_count(tmp_path):
    paths = _images(tmp_path, 2)
    tagger = _FakePipelineTagger()
    failed: list[Path] = []
    changes_out: list = []

    def bad_progress(done, total):
        raise RuntimeError("progress boom")

    with pytest.raises(RuntimeError):
        tagging_core.process_image_loop(
            tagger, _settings(tmp_path, batch=2), paths,
            decision_resolver=None, log_gui=None, stop_checker=None, get_string=None,
            progress_cb=bad_progress, failed_paths=failed, changes_out=changes_out, stats={},
        )
    # 書き切った分の Undo 情報は残り、書けた画像は failed に入らない。
    assert len(changes_out) >= 1
    assert paths[0] not in failed
    assert Path(str(paths[0])[:-3] + "txt").exists()


def test_partial_flush_when_window_full_with_errors(tmp_path):
    paths = _images(tmp_path, 6)
    tagger = _FakePipelineTagger(fail_prep={1, 2, 3})
    out = _run(tagger, _settings(tmp_path, batch=2, workers=1), paths)
    # ウィンドウ満杯＋エラー保持分がある中でも成功分は書き切れる。
    assert [c.path.name for c in out.changes] == ["img_0.txt", "img_4.txt", "img_5.txt"]
    assert out.failed == [paths[1], paths[2], paths[3]]


def test_all_zero_limits_empty_result_is_success(tmp_path):
    paths = _images(tmp_path, 1)
    tagger = _FakePipelineTagger()
    tagger.infer_prepared = lambda items, thresholds=None, max_tags=None, stats=None: [TagResult(tags=[])]
    settings = _settings(tmp_path, batch=2)
    settings['MAX_TAGS_PER_CATEGORY'] = {TagCategory.GENERAL: 0}
    out = _run(tagger, settings, paths)
    assert out.failed == []
    assert len(out.changes) == 1
    assert Path(str(paths[0])[:-3] + "txt").read_text(encoding="utf-8") == ""


def test_solo_rule_applied_on_pipeline_path(tmp_path):
    paths = _images(tmp_path, 1)
    tagger = _FakePipelineTagger()
    tagger.tag_meta_lookup = {
        "char_a": SimpleNamespace(ips=["series_x"]),
        "char_b": SimpleNamespace(ips=[]),
    }

    def infer(items, thresholds=None, max_tags=None, stats=None):
        return [TagResult(tags=[
            TagPrediction(name="char_b", score=0.8, category=TagCategory.CHARACTER),
            TagPrediction(name="char_a", score=0.9, category=TagCategory.CHARACTER),
            TagPrediction(name="solo", score=0.95, category=TagCategory.GENERAL),
        ])]

    tagger.infer_prepared = infer
    settings = _settings(tmp_path, batch=2)
    settings['ENABLE_SOLO_LIMIT'] = True
    out = _run(tagger, settings, paths)
    assert len(out.changes) == 1
    text = Path(str(paths[0])[:-3] + "txt").read_text(encoding="utf-8")
    parts = {p.strip() for p in text.split(",")}
    assert parts == {"solo", "char_a", "series_x"}


def test_failed_paths_initial_entries_are_deduped(tmp_path):
    paths = _images(tmp_path, 2)
    tagger = _FakePipelineTagger(fail_load={1})
    failed: list[Path] = [paths[1]]
    tagging_core.process_image_loop(
        tagger, _settings(tmp_path, batch=2), paths,
        decision_resolver=None, log_gui=None, stop_checker=None, get_string=None,
        progress_cb=None, failed_paths=failed, changes_out=[], stats={},
    )
    assert failed.count(paths[1]) == 1


# ---------------------------------------------------------------------------
# 細部修正: provider分類 / 固定バッチのデバッグログ / ONNX_THREADS正規化 /
# 非対応時base batch / 出力dtype / 互換判定の引数形状
# ---------------------------------------------------------------------------

def test_provider_classification_includes_tensorrt_real_name():
    from tagger_engine.providers import classify_provider
    assert classify_provider("TensorrtExecutionProvider") == "gpu"
    assert classify_provider("TensorRTExecutionProvider") == "gpu"
    assert classify_provider("CUDAExecutionProvider") == "gpu"
    assert classify_provider("DmlExecutionProvider") == "gpu"
    assert classify_provider("CPUExecutionProvider") == "cpu"
    assert classify_provider("") == "cpu"


def test_fixed_batch_model_also_emits_effective_debug_log(tmp_path, monkeypatch):
    lines: list[str] = []
    monkeypatch.setattr("tagger_engine.core._log_fn", lambda msg: lines.append(str(msg)))
    paths = _images(tmp_path, 1)
    tagger = _FakePipelineTagger(fixed_dim=2)
    out = _run(tagger, _settings(tmp_path, batch=16, workers=2), paths)
    assert len(out.changes) == 1
    assert any("onnx pipeline: effective provider=" in line and "batch=2" in line for line in lines)


def test_onnx_threads_normalization(monkeypatch):
    # CPU数に依存しない形で上限を検証する（実行環境の論理コア数に左右されない）。
    monkeypatch.setattr(os, "cpu_count", lambda: 2)
    norm = engine_core._normalize_onnx_threads
    assert norm("4") == 2
    assert norm(4) == 2
    assert norm("1") == 1
    assert norm("bad") == 0
    assert norm("1.5") == 0
    assert norm(2.5) == 0
    assert norm(True) == 0
    assert norm(-3) == 0
    assert norm(0) == 0
    assert norm(10 ** 9) == 2


def test_pipeline_compatible_rejects_positional_only_infer_prepared():
    # パイプラインは thresholds/max_tags/stats をキーワードで渡すため、
    # 位置専用引数の実装は束縛できず不対応（直列経路へ落ちる）。
    class _PositionalOnlyTagger(_FakePipelineTagger):
        def infer_prepared(self, prepared_list, thresholds=None, max_tags=None, stats=None, /):
            return super().infer_prepared(
                prepared_list, thresholds=thresholds, max_tags=max_tags, stats=stats)

    assert _pipeline_compatible(_FakePipelineTagger())
    assert not _pipeline_compatible(_PositionalOnlyTagger())


def test_pipeline_accepts_string_onnx_threads(tmp_path):
    paths = _images(tmp_path, 2)
    tagger = _FakePipelineTagger()
    settings = _settings(tmp_path, batch=2)
    settings['ONNX_THREADS'] = "not-a-number"
    out = _run(tagger, settings, paths)
    assert len(out.changes) == 2


def test_unsupported_pipeline_uses_base_batch_one(tmp_path):
    tagger = _FakePipelineTagger()
    from tagger_engine.pipeline import PipelineHooks
    hooks = PipelineHooks(
        output_path_for=lambda path: path.with_suffix(".txt"),
        relative_path_for=lambda path: path.name,
        exists_fn=lambda path: False,
        write_fn=lambda ctx, result, account: ("written", None),
    )
    pipeline = _TaggingPipeline(
        tagger=tagger, image_paths=[], thresholds=None, max_tags=None,
        batch_setting=16, workers_setting=4, onnx_threads_setting=0,
        hooks=hooks, progress_cb=None, stop_checker=None,
        failed_paths=[], stats={}, unsupported_reason="some reason",
    )
    assert pipeline.base_batch == 1
    assert pipeline.gap_cap == 3
    assert pipeline.window_cap == 2


def test_output_dtype_reason():
    tagger = object.__new__(OnnxTagger)

    def meta(dtype=None, type_=None):
        return SimpleNamespace(dtype=dtype, type=type_)

    assert tagger._output_dtype_reason(meta(dtype="tensor(float)")) is None
    assert tagger._output_dtype_reason(meta(dtype="tensor(float16)")) is None
    assert tagger._output_dtype_reason(meta(dtype="tensor(double)")) is None
    assert tagger._output_dtype_reason(meta(dtype="tensor(int32)")) is None
    assert tagger._output_dtype_reason(meta(dtype="tensor(uint8)")) is None
    assert tagger._output_dtype_reason(meta(dtype="tensor(bool)")) is None
    assert tagger._output_dtype_reason(meta(type_="tensor(bfloat16)")) is not None
    assert tagger._output_dtype_reason(meta(type_="tensor(string)")) is not None
    assert tagger._output_dtype_reason(meta(dtype=None, type_=None)) is None


def test_pipeline_compatible_checks_argument_shapes():
    good = _FakePipelineTagger()
    assert _pipeline_compatible(good) is True

    bad_prepare = _FakePipelineTagger()
    bad_prepare.prepare_one = lambda: PreparedItem()
    assert _pipeline_compatible(bad_prepare) is False

    bad_scores = _FakePipelineTagger()
    bad_scores.infer_prepared_scores = lambda a, b: None
    assert _pipeline_compatible(bad_scores) is False

    bad_infer = _FakePipelineTagger()
    bad_infer.infer_prepared = lambda items: []
    assert _pipeline_compatible(bad_infer) is False


def test_wrong_arity_tagger_falls_back_to_serial(tmp_path):
    paths = _real_images_for_arity(tmp_path, 1)
    tagger = _FakePipelineTagger()
    tagger.prepare_one = lambda: PreparedItem()  # 引数形状が合わない
    tagger.infer_batch = lambda images, thresholds=None, max_tags=None: [_result_for(0)]
    out = _run(tagger, _settings(tmp_path, batch=2), paths)
    assert len(out.changes) == 1


def _real_images_for_arity(tmp_path: Path, count: int) -> list[Path]:
    paths = []
    for i in range(count):
        path = tmp_path / f"img_{i}.png"
        Image.new("RGB", (8, 8), (10, 20, 30)).save(path)
        paths.append(path)
    return paths


# ---------------------------------------------------------------------------
# 修正指示対応: 停止残件の会計 / disposition計上印 / 空理由固定失敗 /
# 残件処理の致命的合流 / ASK flush再確認 / dtype typeフォールバック /
# 固定バッチ+生成対象外の後発非対応化
# ---------------------------------------------------------------------------

def test_stop_sweep_duplicate_accounting_invariant(tmp_path):
    p0 = tmp_path / "img_0.png"
    p1 = tmp_path / "img_0.jpg"
    p2 = tmp_path / "img_2.png"
    p3 = tmp_path / "img_3.png"
    for p in (p0, p1, p2, p3):
        p.write_bytes(b"x")
    tagger = _FakePipelineTagger()
    from tagger_engine.pipeline import PipelineHooks
    hooks = PipelineHooks(
        output_path_for=lambda path: Path(str(path)[:-3] + "txt"),
        relative_path_for=lambda path: Path(path.name),
        exists_fn=lambda path: False,
        write_fn=lambda ctx, result, account: ("written", None),
        mode="overwrite",
    )
    pipeline = _TaggingPipeline(
        tagger=tagger, image_paths=[p0, p1, p2, p3], thresholds=None, max_tags=None,
        batch_setting=2, workers_setting=2, onnx_threads_setting=0, hooks=hooks,
        progress_cb=None, stop_checker=lambda: True, failed_paths=[], stats={},
    )
    pipeline.run()
    result = pipeline.result
    assert result.written + result.skipped + result.unchanged + result.errors == result.total == 4
    assert result.skipped == 1
    assert result.errors == 3


def test_log_exception_in_disposition_finalize_does_not_double_count(tmp_path):
    paths = _images(tmp_path, 3)
    # img_0.png と同名の重複を2件目に置くため、3件目を実パスで差し替える。
    dup = tmp_path / "img_0.jpg"
    dup.write_bytes(b"x")
    paths = [paths[0], dup, paths[2]]
    tagger = _FakePipelineTagger()

    def bad_log(message, color="black"):
        if "Tag_Skipped_Duplicate_Output" in str(message):
            raise RuntimeError("log boom")

    failed: list[Path] = []
    changes_out: list = []
    with pytest.raises(RuntimeError):
        tagging_core.process_image_loop(
            tagger, _settings(tmp_path, batch=1, workers=1), paths,
            decision_resolver=None, log_gui=bad_log, stop_checker=None, get_string=None,
            progress_cb=None, failed_paths=failed, changes_out=changes_out, stats={},
        )
    # 重複件は skipped として計上済みで、failed には入らない（二重計上なし）。
    assert dup not in failed
    assert paths[0] not in failed  # 書き切れた分は Undo 側に残る
    assert len(changes_out) == 1


def test_fixed_batch_failure_with_empty_message_still_accounts(tmp_path):
    paths = _images(tmp_path, 4)
    tagger = _FakePipelineTagger(
        fixed_dim=2, fail_infer_predicate=lambda idxs: True)
    # 空メッセージの例外でも残件が会計から落ちないこと。
    def empty_infer(items, thresholds=None, max_tags=None, stats=None):
        tagger.infer_calls.append(tuple(int(it.tensor[0, 0, 0]) for it in items))
        raise RuntimeError()

    tagger.infer_prepared = empty_infer
    out = _run(tagger, _settings(tmp_path, batch=2), paths)
    assert out.failed == paths
    assert out.changes == []
    assert len(tagger.infer_calls) == 1  # 固定失敗後は推論を繰り返さない
    assert out.stats['final_cap'] == 2


def test_fixed_batch_with_unconfigured_inputs_becomes_unsupported(tmp_path):
    paths = _images(tmp_path, 4)
    tagger = _FakePipelineTagger(
        fixed_dim=3, fail_infer_predicate=lambda idxs: True)
    tagger._has_unconfigured_session_inputs = True
    out = _run(tagger, _settings(tmp_path, batch=2), paths)
    assert tagger.unsupported_reason
    assert out.stats['final_cap'] == 0
    assert out.failed == paths
    assert out.changes == []
    assert len(tagger.infer_calls) == 1


def test_ask_flush_rechecks_existence(tmp_path):
    paths = _images(tmp_path, 3)
    ask_txt = Path(str(paths[1])[:-3] + "txt")
    ask_txt.write_text("old", encoding="utf-8")
    tagger = _FakePipelineTagger()
    orig_prepare = tagger.prepare_one

    def prepare_and_delete(path):
        item = orig_prepare(path)
        if Path(path).stem.endswith("_0"):
            ask_txt.unlink(missing_ok=True)
        return item

    tagger.prepare_one = prepare_and_delete
    resolver_calls: list = []

    def resolver(path):
        resolver_calls.append(path)
        return OverwriteDecision.OVERWRITE

    out = _run(tagger, _settings(tmp_path, mode=ExistingFileMode.ASK, batch=2),
               paths, resolver=resolver)
    assert resolver_calls == []
    assert ask_txt.read_text(encoding="utf-8") == "tag1"
    assert len(out.changes) == 3


def test_detect_shape_uses_type_attribute_like_real_ort():
    tagger = _bare_tagger(input_size=16, extra_inputs=())

    def _input(name, shape, type_):
        return SimpleNamespace(name=name, shape=shape, type=type_)

    assert tagger._detect_pipeline_shape([_input("input", ["N", 3, 16, 16], "tensor(float)")]) is None
    assert tagger._detect_pipeline_shape([_input("input", ["N", 3, 16, 16], "tensor(int32)")]) is not None


def test_stop_cancels_queued_preprocess_futures(tmp_path):
    import threading as _threading

    paths = _images(tmp_path, 5)
    release = _threading.Event()
    state = {"prepare_started": 0}

    class BlockingTagger(_FakePipelineTagger):
        def prepare_one(self, image_path):
            idx = int(Path(image_path).stem.split("_")[-1])
            state.setdefault("started_idxs", []).append(idx)
            state["prepare_started"] += 1
            if idx == 0:
                release.wait(timeout=10)
            return super().prepare_one(image_path)

    tagger = BlockingTagger()
    timer = _threading.Timer(0.5, release.set)
    timer.start()
    try:
        _run(tagger, _settings(tmp_path, batch=1, workers=1), paths,
             stop_checker=lambda: release.is_set())
    finally:
        timer.cancel()
        release.set()
    # ウィンドウ外（2件目以降）の前処理は始まらない。開始済みは最大でも
    # ウィンドウ内（0番と、実行中に始まった1番）まで。
    assert set(state.get("started_idxs", [])) <= {0, 1}
    assert 2 not in state.get("started_idxs", [])
    assert tagger.infer_calls == []


def test_duplicate_item_never_relative_path_calculated(tmp_path):
    from pathlib import WindowsPath

    inside = tmp_path / "in"
    inside.mkdir()
    p0 = inside / "img_0.png"
    p0.write_bytes(b"x")
    dup_path = inside / "img_0.jpg"
    dup_path.write_bytes(b"x")
    p2 = inside / "img_2.png"
    p2.write_bytes(b"x")

    class _ExplodingPath(WindowsPath):
        def relative_to(self, *args, **kwargs):
            raise AssertionError("relative_path must not be calculated for duplicates")

    exploding = _ExplodingPath(str(dup_path))
    tagger = _FakePipelineTagger()
    out = _run(tagger, _settings(inside, batch=2), [p0, exploding, p2])
    assert len(out.changes) == 2
    assert out.failed == []


def test_preprocess_equivalence_combinations(tmp_path):
    configs = [
        ("nhwc+bgr", InferenceConfig(input_size=16, layout="nhwc", channel_order="bgr",
                                     extra_inputs=())),
        ("alpha-null", InferenceConfig(input_size=16, alpha_background_rgb=None,
                                       extra_inputs=())),
    ]
    for label, cfg in configs:
        tagger = _bare_tagger(input_size=16, extra_inputs=cfg.extra_inputs)
        tagger.inference_config = cfg
        path = tmp_path / f"{label}.png"
        Image.new("RGBA", (20, 12), (200, 100, 50, 0)).save(path)
        item = tagger.prepare_one(path)
        assert item.error_kind is None, (label, item.error)
        batch, _extras = _legacy_tensor(tagger, path)
        assert np.array_equal(item.tensor, batch[0]), label


def test_prepare_one_palette_transparency_and_cmyk(tmp_path):
    tagger = _bare_tagger(input_size=16, extra_inputs=())
    pal = Image.new("P", (20, 12), 1)
    pal.putpalette([0, 0, 0, 255, 0, 0] + [0, 0, 0] * 254)
    pal.save(tmp_path / "pal.png", transparency=1)
    cmyk = Image.new("CMYK", (20, 12), (0, 128, 255, 0))
    cmyk.save(tmp_path / "cmyk.jpg")
    for name in ("pal.png", "cmyk.jpg"):
        path = tmp_path / name
        item = tagger.prepare_one(path)
        assert item.error_kind is None, (name, item.error)
        batch, _ = _legacy_tensor(tagger, path)
        assert np.array_equal(item.tensor, batch[0]), name


def test_prepare_one_truncated_image_is_load_error(tmp_path):
    tagger = _bare_tagger(input_size=16, extra_inputs=())
    path = tmp_path / "trunc.png"
    Image.new("RGB", (32, 32), (1, 2, 3)).save(path)
    data = path.read_bytes()
    path.write_bytes(data[: len(data) // 3])
    item = tagger.prepare_one(path)
    assert item.error_kind == "load"


def test_prepare_one_uses_long_path_conversion(tmp_path, monkeypatch):
    seen: list = []
    import tagger_engine.core as _engine_core
    orig = _engine_core.long_path_str

    def recording(path):
        seen.append(str(path))
        return orig(path)

    monkeypatch.setattr(_engine_core, "long_path_str", recording)
    tagger = _bare_tagger(input_size=16, extra_inputs=())
    tagger.inference_config = InferenceConfig(input_size=16, extra_inputs=())
    path = tmp_path / "x.png"
    Image.new("RGB", (8, 8), (9, 9, 9)).save(path)
    item = tagger.prepare_one(path)
    assert item.error_kind is None
    assert seen and seen[0].endswith("x.png")
