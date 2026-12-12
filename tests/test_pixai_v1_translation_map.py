"""PixAI Tagger v1.0 clone translation loader（spec REQ-2〜REQ-9）。

実データ（30,877 タグ × 8 言語）は重いので、ここでは小さな合成ベース config から
delivery-manifest（ファイル全体の SHA-256）と meta（tags_split の fingerprint）を
生成し、実データと同じ検証経路を通す。base のハッシュ照合・言語単位の隔離・
index 対応・キー正規化・共有マップへのマージ・再読込スタンプを固定する。
"""
from __future__ import annotations

import configparser
import hashlib
import json
import os
from pathlib import Path
from types import SimpleNamespace

import app_settings
import constants
import main_window
import model_mode_controller
import tag_utils

ORDER = list(tag_utils._TRANSLATION_LANGUAGE_SUFFIXES)


# ---------------------------------------------------------------------------
# Fixture helpers
# ---------------------------------------------------------------------------


def _fingerprint(value) -> str:
    """LOADER_CONTRACT.md §3 と同じ式。式を変えると実データ検証も変わる。"""
    return hashlib.sha256(
        json.dumps(value, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    ).hexdigest()


def _file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_json(path: Path, data) -> None:
    path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")


def _read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def _mutate_json(path: Path, mutate) -> None:
    data = _read_json(path)
    mutate(data)
    _write_json(path, data)


def _build_delivery(
    root: Path,
    base_tags: list[str],
    translations: dict[str, list[str]],
    *,
    split=None,
    base_file_bytes: bytes | None = None,
) -> Path:
    """Write a minimal v1.0 delivery and return its directory.

    The manifest's base hash/size always describe the bytes actually written, unless
    `base_file_bytes` supplies a different file after the manifest is built.
    """
    root.mkdir(parents=True, exist_ok=True)
    split = [["general", len(base_tags)]] if split is None else split
    base = {"tags": base_tags, "tags_split": split}
    _write_json(root / "config.json", base)

    for locale, tags in translations.items():
        _write_json(root / f"config.{locale}.json", {"tags": tags, "tags_split": split})

    meta = {
        "tag_count": len(base_tags),
        "tags_split_sha256": _fingerprint(split),
        "locales": {
            locale: {
                "language": locale,
                "tag_count": len(base_tags),
                "tags_split_sha256": _fingerprint(split),
            }
            for locale in ORDER
        },
    }
    _write_json(root / "config.i18n.meta.json", meta)

    base_path = root / "config.json"
    if base_file_bytes is not None:
        base_path.write_bytes(base_file_bytes)
    base_data = base_path.read_bytes()
    files = []
    for name in [f"config.{locale}.json" for locale in translations] + ["config.i18n.meta.json"]:
        raw = (root / name).read_bytes()
        files.append({
            "name": name,
            "bytes": len(raw),
            "sha256": hashlib.sha256(raw).hexdigest(),
        })
    manifest = {
        "schema": "pixai-tagger-i18n-delivery/1",
        "base": {
            "name": "config.json",
            "bytes": len(base_data),
            "sha256": hashlib.sha256(base_data).hexdigest(),
        },
        "files": files,
    }
    _write_json(root / "config.i18n.delivery-manifest.json", manifest)
    return root


def _rewrite_with_bom(path: Path) -> None:
    """BOM 付き UTF-8 で書き直す（配信物には無いが、手元のテキストエディタでは作りうる）。"""
    path.write_bytes(b"\xef\xbb\xbf" + path.read_bytes())


def _resync_manifest(root: Path) -> None:
    """manifest の base / files を現在のディスク内容に合わせ直す（改変・BOM 付与後の再計算用）。

    manifest 自体は BOM 無しで書き戻す。manifest の BOM は別テストで固定する。
    """
    manifest_path = root / "config.i18n.delivery-manifest.json"
    manifest = _read_json(manifest_path)
    base_raw = (root / "config.json").read_bytes()
    manifest["base"]["bytes"] = len(base_raw)
    manifest["base"]["sha256"] = hashlib.sha256(base_raw).hexdigest()
    files = []
    for entry in manifest["files"]:
        raw = (root / entry["name"]).read_bytes()
        files.append({
            "name": entry["name"],
            "bytes": len(raw),
            "sha256": hashlib.sha256(raw).hexdigest(),
        })
    manifest["files"] = files
    _write_json(manifest_path, manifest)


# json の再帰上限を確実に超える深さ（Python 既定の再帰上限は 1000）。
_DEEP_JSON = '{"a":' * 3000 + "1" + "}" * 3000


def _capture_logs(monkeypatch) -> list[str]:
    logs: list[str] = []
    monkeypatch.setattr(tag_utils, "write_debug_log", lambda message, *a, **k: logs.append(str(message)))
    return logs


BASE_TAGS = ["1girl", "long_hair", "solo"]
JP_TAGS = ["1人の女の子", "長い髪", "solo"]
FR_TAGS = ["1fille", "cheveux_longs", "solo"]


# ---------------------------------------------------------------------------
# REQ-9.1: normal case
# ---------------------------------------------------------------------------


def test_translations_fallbacks_and_key_normalisation(tmp_path):
    root = _build_delivery(tmp_path / "v1", BASE_TAGS, {"jp": JP_TAGS, "fr": FR_TAGS})

    mapping = tag_utils.load_pixai_v1_translation_map(root)

    # キーは v0.9 と同じく `_` → 空白。
    assert set(mapping) == {"1girl", "long hair", "solo"}
    # 8 言語のスロットは既存定義の順序（jp, fr, ...）。
    assert len(mapping["1girl"]) == len(ORDER)
    assert mapping["1girl"][0] == "1人の女の子"
    assert mapping["1girl"][1] == "1fille"
    assert mapping["long hair"][0] == "長い髪"
    assert mapping["long hair"][1] == "cheveux_longs"
    # clone と英語が同じセルは翻訳ではなく英語フォールバック（REQ-4）。
    assert mapping["solo"] == ["solo"] * len(ORDER)


def test_canonical_directory_is_the_first_with_both_metadata_files(tmp_path):
    model_dir = tmp_path / "missing_model_dir"
    fallback = _build_delivery(tmp_path / "fallback", BASE_TAGS, {"jp": JP_TAGS})

    mapping = tag_utils.load_pixai_v1_translation_map(model_dir, fallback)

    assert mapping["1girl"][0] == "1人の女の子"


# ---------------------------------------------------------------------------
# REQ-9.2 / 9.3 / 9.4: base identity and missing metadata
# ---------------------------------------------------------------------------


def test_missing_base_config_returns_empty_without_raising(tmp_path):
    root = _build_delivery(tmp_path / "v1", BASE_TAGS, {"jp": JP_TAGS})
    (root / "config.json").unlink()          # モデル未ダウンロード

    assert tag_utils.load_pixai_v1_translation_map(root) == {}


def test_base_hash_mismatch_disables_the_whole_map_and_logs(monkeypatch, tmp_path):
    root = _build_delivery(tmp_path / "v1", BASE_TAGS, {"jp": JP_TAGS})
    # 先頭2タグを入れ替える: バイト数は同じで SHA-256 だけが変わる。
    before = (root / "config.json").read_bytes()
    data = _read_json(root / "config.json")
    data["tags"][0], data["tags"][1] = data["tags"][1], data["tags"][0]
    _write_json(root / "config.json", data)
    after = (root / "config.json").read_bytes()
    assert len(after) == len(before)
    assert hashlib.sha256(after).hexdigest() != hashlib.sha256(before).hexdigest()
    logs = _capture_logs(monkeypatch)

    assert tag_utils.load_pixai_v1_translation_map(root) == {}

    assert any("does not match the delivery manifest" in line for line in logs)
    # 言語単位の部分適用をしていない（全言語ぶん無効）。
    assert not any(tag_utils.load_pixai_v1_translation_map(root))


def test_missing_manifest_or_meta_returns_empty(tmp_path):
    no_manifest = _build_delivery(tmp_path / "no_manifest", BASE_TAGS, {"jp": JP_TAGS})
    (no_manifest / "config.i18n.delivery-manifest.json").unlink()
    assert tag_utils.load_pixai_v1_translation_map(no_manifest) == {}

    no_meta = _build_delivery(tmp_path / "no_meta", BASE_TAGS, {"jp": JP_TAGS})
    (no_meta / "config.i18n.meta.json").unlink()
    assert tag_utils.load_pixai_v1_translation_map(no_meta) == {}


# ---------------------------------------------------------------------------
# REQ-9.5〜9.8: per-locale isolation
# ---------------------------------------------------------------------------


def _assert_jp_ok_fr_falls_back(mapping: dict[str, list[str]]) -> None:
    assert mapping["1girl"][0] == "1人の女の子"
    assert mapping["1girl"][1] == "1girl"


def test_locale_tag_count_mismatch_only_disables_that_language(tmp_path):
    root = _build_delivery(
        tmp_path / "v1", BASE_TAGS,
        {"jp": JP_TAGS, "fr": FR_TAGS[:-1]},   # fr だけ件数不足
    )

    mapping = tag_utils.load_pixai_v1_translation_map(root)

    _assert_jp_ok_fr_falls_back(mapping)


def test_locale_tags_split_fingerprint_mismatch_only_disables_that_language(tmp_path):
    root = _build_delivery(tmp_path / "v1", BASE_TAGS, {"jp": JP_TAGS, "fr": FR_TAGS})
    _mutate_json(root / "config.fr.json", lambda data: data.update({"tags_split": [["general", 99]]}))

    mapping = tag_utils.load_pixai_v1_translation_map(root)

    _assert_jp_ok_fr_falls_back(mapping)


def test_meta_language_mismatch_only_disables_that_language(tmp_path):
    root = _build_delivery(tmp_path / "v1", BASE_TAGS, {"jp": JP_TAGS, "fr": FR_TAGS})
    _mutate_json(
        root / "config.i18n.meta.json",
        lambda data: data["locales"]["fr"].update({"language": "de"}),
    )

    mapping = tag_utils.load_pixai_v1_translation_map(root)

    _assert_jp_ok_fr_falls_back(mapping)


def test_broken_locale_json_only_disables_that_language(tmp_path):
    root = _build_delivery(tmp_path / "v1", BASE_TAGS, {"jp": JP_TAGS, "fr": FR_TAGS})
    (root / "config.fr.json").write_text("{not json", encoding="utf-8")

    mapping = tag_utils.load_pixai_v1_translation_map(root)

    _assert_jp_ok_fr_falls_back(mapping)


def test_unfingerprintable_tags_split_only_disables_that_language(tmp_path):
    """孤立サロゲートは json.load は通るが UTF-8 エンコードで失敗する。"""
    root = _build_delivery(tmp_path / "v1", BASE_TAGS, {"jp": JP_TAGS, "fr": FR_TAGS})
    raw = json.dumps({"tags": FR_TAGS, "tags_split": [["general", 99]]}, ensure_ascii=False)
    # 生の JSON エスケープとして書き、json.load に孤立サロゲートを作らせる。
    (root / "config.fr.json").write_text(
        raw.replace('"general"', '"\\ud800"'), encoding="utf-8"
    )

    mapping = tag_utils.load_pixai_v1_translation_map(root)

    _assert_jp_ok_fr_falls_back(mapping)


def test_empty_clone_cell_falls_back_to_english(tmp_path):
    """部分破損した clone の空セルでタグ表示を消さない（v0.9 ローダと同じ扱い）。"""
    root = _build_delivery(
        tmp_path / "v1",
        BASE_TAGS,
        {"jp": ["1人の女の子", "", "solo"]},
    )

    mapping = tag_utils.load_pixai_v1_translation_map(root)

    assert mapping["long hair"][0] == "long hair"


def test_reordered_clone_fails_the_manifest_hash_and_only_disables_itself(monkeypatch, tmp_path):
    """件数と tags_split が同じまま行だけ入れ替えた clone を採用しない。"""
    root = _build_delivery(tmp_path / "v1", BASE_TAGS, {"jp": JP_TAGS, "fr": FR_TAGS})
    _mutate_json(root / "config.fr.json", lambda data: data.update({
        "tags": [data["tags"][1], data["tags"][0], data["tags"][2]],
    }))
    logs = _capture_logs(monkeypatch)

    mapping = tag_utils.load_pixai_v1_translation_map(root)

    _assert_jp_ok_fr_falls_back(mapping)
    assert any("does not match the delivery manifest" in line for line in logs)


# ---------------------------------------------------------------------------
# clone セルは格納前に strip する
# ---------------------------------------------------------------------------


def test_padded_clone_cell_is_stored_stripped(tmp_path):
    """前後空白付きのセルが空白込みでマップに入らない（v0.9 ローダと同じ扱い）。"""
    root = _build_delivery(
        tmp_path / "v1",
        BASE_TAGS,
        {"jp": ["  1人の女の子  ", "\t長い髪\n", "   "]},
    )

    mapping = tag_utils.load_pixai_v1_translation_map(root)

    assert mapping["1girl"][0] == "1人の女の子"
    assert mapping["long hair"][0] == "長い髪"
    # 空白だけのセルは翻訳ではなく英語フォールバックのまま。
    assert mapping["solo"][0] == "solo"


# ---------------------------------------------------------------------------
# manifest にエントリが無い clone は採用しない
# ---------------------------------------------------------------------------


def test_clone_without_a_manifest_entry_falls_back_and_logs(monkeypatch, tmp_path):
    """件数・tags_split が同じまま行を入れ替えた clone を、エントリ欠落でも採用しない。"""
    root = _build_delivery(tmp_path / "v1", BASE_TAGS, {"jp": JP_TAGS, "fr": FR_TAGS})
    _mutate_json(root / "config.fr.json", lambda data: data.update({
        "tags": [data["tags"][1], data["tags"][0], data["tags"][2]],
    }))
    _resync_manifest(root)  # ハッシュ自体は現物に合うので (a)〜(c) は通ってしまう
    _mutate_json(root / "config.i18n.delivery-manifest.json", lambda data: data.update({
        "files": [entry for entry in data["files"] if entry["name"] != "config.fr.json"],
    }))
    logs = _capture_logs(monkeypatch)

    mapping = tag_utils.load_pixai_v1_translation_map(root)

    _assert_jp_ok_fr_falls_back(mapping)
    assert any("has no entry for config.fr.json" in line for line in logs)


# ---------------------------------------------------------------------------
# meta の tag_count が int でない場合は理由を残す
# ---------------------------------------------------------------------------


def test_non_integer_meta_tag_count_is_logged_and_keeps_the_map(monkeypatch, tmp_path):
    root = _build_delivery(tmp_path / "v1", BASE_TAGS, {"jp": JP_TAGS})
    _mutate_json(root / "config.i18n.meta.json", lambda data: data.update({"tag_count": "3"}))
    logs = _capture_logs(monkeypatch)

    mapping = tag_utils.load_pixai_v1_translation_map(root)

    assert mapping["1girl"][0] == "1人の女の子"
    assert any("is not an integer" in line for line in logs)


# ---------------------------------------------------------------------------
# 深いネストの RecursionError を各境界で隔離する
# ---------------------------------------------------------------------------


def test_recursion_error_while_reading_meta_is_logged(monkeypatch, tmp_path):
    """RecursionError は ValueError ではないので、明示的に拾わないと伝播する。"""
    meta_path = tmp_path / "meta.json"
    meta_path.write_text(_DEEP_JSON, encoding="utf-8")
    logs = _capture_logs(monkeypatch)

    assert tag_utils._read_json_object(meta_path, "i18n meta") is None
    assert any("could not read i18n meta" in line for line in logs)


def test_recursion_error_while_parsing_a_clone_only_disables_that_language(tmp_path):
    root = _build_delivery(tmp_path / "v1", BASE_TAGS, {"jp": JP_TAGS, "fr": FR_TAGS})
    (root / "config.fr.json").write_text(_DEEP_JSON, encoding="utf-8")
    _resync_manifest(root)

    mapping = tag_utils.load_pixai_v1_translation_map(root)

    _assert_jp_ok_fr_falls_back(mapping)


def test_recursion_error_while_parsing_the_base_disables_the_whole_map(tmp_path):
    root = _build_delivery(tmp_path / "v1", BASE_TAGS, {"jp": JP_TAGS})
    (root / "config.json").write_text(_DEEP_JSON, encoding="utf-8")
    _resync_manifest(root)  # base の照合は通るので、パース境界だけが残る

    assert tag_utils.load_pixai_v1_translation_map(root) == {}


def test_recursion_error_from_the_fingerprint_only_disables_that_language(monkeypatch, tmp_path):
    root = _build_delivery(tmp_path / "v1", BASE_TAGS, {"jp": JP_TAGS, "fr": FR_TAGS})

    # 全言語の tags_split は同じ値なので、2 回目（ORDER の 2 番目＝fr）だけ落とす。
    original = tag_utils._json_fingerprint
    calls = {"count": 0}

    def too_deep(value):
        calls["count"] += 1
        if calls["count"] == 2:
            raise RecursionError("maximum recursion depth exceeded")
        return original(value)

    monkeypatch.setattr(tag_utils, "_json_fingerprint", too_deep)

    mapping = tag_utils.load_pixai_v1_translation_map(root)

    _assert_jp_ok_fr_falls_back(mapping)


# ---------------------------------------------------------------------------
# JSON 読み取りは BOM を許容する（utf-8-sig）
# ---------------------------------------------------------------------------


def test_bom_prefixed_delivery_files_are_read(tmp_path):
    root = _build_delivery(tmp_path / "v1", BASE_TAGS, {"jp": JP_TAGS, "fr": FR_TAGS})
    for name in ("config.json", "config.fr.json", "config.i18n.meta.json"):
        _rewrite_with_bom(root / name)
    _resync_manifest(root)  # manifest のハッシュは BOM 込みの実バイトに合わせる

    mapping = tag_utils.load_pixai_v1_translation_map(root)

    assert mapping["1girl"][0] == "1人の女の子"
    assert mapping["1girl"][1] == "1fille"


def test_bom_prefixed_manifest_is_read(tmp_path):
    root = _build_delivery(tmp_path / "v1", BASE_TAGS, {"jp": JP_TAGS})
    _rewrite_with_bom(root / "config.i18n.delivery-manifest.json")

    mapping = tag_utils.load_pixai_v1_translation_map(root)

    assert mapping["1girl"][0] == "1人の女の子"


# ---------------------------------------------------------------------------
# REQ-9.9: merge into the shared map
# ---------------------------------------------------------------------------


def test_v1_overrides_only_real_translations_on_top_of_v09(monkeypatch):
    v09 = {"1girl": ["v09-jp", "v09-fr"] + ["v09"] * 6, "only-v09": ["x"] * 8,
           "krita (medium)": ["v09-jp", "v09-fr"] + ["v09"] * 6}
    v1 = {
        # slot 0 is a real translation, slot 1 is the English fallback.
        "1girl": ["v1-jp", "1girl"] + ["1girl"] * 6,
        "only-v1": ["v1"] * 8,
        # clone に英語のまま残ったセル（大文字・アンダースコア違い）。
        "krita (medium)": ["Krita_(medium)"] * 8,
    }
    monkeypatch.setattr(main_window, "load_tag_translation_map", lambda *args: dict(v09))
    monkeypatch.setattr(main_window, "load_pixai_v1_translation_map", lambda *args: dict(v1))

    mapping = main_window.MainWindow._load_shared_tag_translation_map(SimpleNamespace(
        _is_v1_english_fallback=main_window.MainWindow._is_v1_english_fallback,
    ))

    assert mapping["1girl"][0] == "v1-jp"      # v1.0 の実訳が勝つ
    assert mapping["1girl"][1] == "v09-fr"     # v1.0 が英語フォールバックなら v0.9 を残す
    assert mapping["only-v09"] == ["x"] * 8    # v0.9 にしかないキーは残る
    assert mapping["only-v1"] == ["v1"] * 8    # v1.0 にしかないキーは追加される
    # 大文字/アンダースコアだけ違う英語表記はフォールバック扱いで v0.9 を消さない。
    assert mapping["krita (medium)"][0] == "v09-jp"
    # 空白連続・全角空白も同じに扱う（正規化の単体確認）。
    assert main_window.MainWindow._is_v1_english_fallback("Krita  (medium)", "krita (medium)")
    assert main_window.MainWindow._is_v1_english_fallback("Krita　(medium)", "krita (medium)")


# ---------------------------------------------------------------------------
# REQ-9.10: normalisation collision keeps the later row
# ---------------------------------------------------------------------------


def test_normalised_key_collision_keeps_the_later_row(tmp_path):
    root = _build_delivery(
        tmp_path / "v1",
        ["a_b", "a b"],
        {"jp": ["first", "second"]},
    )

    mapping = tag_utils.load_pixai_v1_translation_map(root)

    assert list(mapping) == ["a b"]
    assert mapping["a b"][0] == "second"


# ---------------------------------------------------------------------------
# REQ-9.11: reload stamp includes the v1.0 files
# ---------------------------------------------------------------------------


def _patch_translation_constants(monkeypatch, tmp_path) -> Path:
    """翻訳ファイルの探索先を空のテンポラリへ向け、v1.0 ディレクトリを返す。"""
    user_models = tmp_path / "models"
    resource_models = tmp_path / "resource_models"
    monkeypatch.setattr(constants, "MODELS_DIR", user_models)
    monkeypatch.setattr(constants, "MODELS_RESOURCE_DIR", resource_models)
    monkeypatch.setattr(
        constants, "MODEL_PATH", user_models / constants.MODEL_DIR_NAME / "model.onnx"
    )
    return user_models / constants.PIXAI_V1_DIR_NAME


def _stamp_window(monkeypatch, tmp_path):
    v1_dir = _patch_translation_constants(monkeypatch, tmp_path)

    load_calls: list[int] = []

    def fake_load():
        load_calls.append(1)
        return {"1girl": ["1人の女の子"] + ["1girl"] * 7}

    window = SimpleNamespace(
        _path_stamp=main_window.MainWindow._path_stamp,
        _tag_map_stamp=None,
        _tag_map_retry_stamp=None,
        _tag_map_abandoned_stamp=None,
        _tag_map_abandoned_at=None,
        tag_translation_map={},
        _tag_panel=SimpleNamespace(_tag_display_language="English"),
        display_current_tag_page=lambda: None,
        _display_image_tag_page=lambda: None,
        grid_view_widget=SimpleNamespace(set_tag_display_language=lambda *a: None),
        _load_shared_tag_translation_map=fake_load,
    )
    window._shared_tag_csv_stamp = lambda: main_window.MainWindow._shared_tag_csv_stamp(window)
    window._load_shared_tag_translation_map_with_retry = (
        lambda stamp: main_window.MainWindow._load_shared_tag_translation_map_with_retry(window, stamp)
    )
    window._tag_map_needs_reload = (
        lambda stamp, **kwargs: main_window.MainWindow._tag_map_needs_reload(window, stamp, **kwargs)
    )
    window._tag_map_retry_due = lambda: main_window.MainWindow._tag_map_retry_due(window)
    window._refresh_shared_tag_translation_map = (
        lambda **kwargs: main_window.MainWindow._refresh_shared_tag_translation_map(window, **kwargs)
    )
    return window, v1_dir, load_calls


def test_v1_file_appearance_and_update_change_the_reload_stamp(monkeypatch, tmp_path):
    window, v1_dir, load_calls = _stamp_window(monkeypatch, tmp_path)

    # 正本を一度読み込んでおく（以降は変化が無ければ読み直さない）。
    assert main_window.MainWindow._refresh_shared_tag_translation_map(window) is True
    assert len(load_calls) == 1
    assert main_window.MainWindow._refresh_shared_tag_translation_map(window) is False

    # v1.0 ディレクトリに3ファイルが現れる → 同一セッションでも再読込する。
    v1_dir.mkdir(parents=True)
    for name in ("config.json", "config.i18n.meta.json", "config.i18n.delivery-manifest.json"):
        (v1_dir / name).write_text("{}", encoding="utf-8")
    assert main_window.MainWindow._refresh_shared_tag_translation_map(window) is True

    # mtime の更新だけでも再読込する（ダウンロード完了時の置き換えを拾う）。
    target = v1_dir / "config.json"
    os.utime(target, (target.stat().st_atime, target.stat().st_mtime + 60))
    assert main_window.MainWindow._refresh_shared_tag_translation_map(window) is True
    assert len(load_calls) == 3


# ---------------------------------------------------------------------------
# モデル切替は翻訳ファイルが変わったときだけ読み直す
# ---------------------------------------------------------------------------


def test_model_switch_reloads_only_when_the_translation_files_change(monkeypatch, tmp_path):
    window, v1_dir, load_calls = _stamp_window(monkeypatch, tmp_path)
    controller = model_mode_controller.ModelModeController(window)

    # 初回（スタンプ未記録・マップ空）は読む。
    controller._reload_translation_map()
    assert len(load_calls) == 1

    # ファイルが変わっていないモデル切替（VLM トグル等）では読み直さない。
    controller._reload_translation_map()
    assert len(load_calls) == 1

    # 正本が現れた／更新されたら読み直す。
    v1_dir.mkdir(parents=True)
    (v1_dir / "config.json").write_text("{}", encoding="utf-8")
    controller._reload_translation_map()
    assert len(load_calls) == 2


def test_model_switch_retries_while_the_map_is_empty(monkeypatch, tmp_path):
    window, _v1_dir, load_calls = _stamp_window(monkeypatch, tmp_path)

    def empty_load():
        load_calls.append(1)
        return {}

    window._load_shared_tag_translation_map = empty_load
    controller = model_mode_controller.ModelModeController(window)

    controller._reload_translation_map()
    controller._reload_translation_map()

    # 空マップは「適用済み」ではないので、スタンプが同じでも再試行する。
    assert len(load_calls) == 2


# ---------------------------------------------------------------------------
# 空振りのロードは 1 回だけ再試行し、その後はファイル変化を待つ
# ---------------------------------------------------------------------------


def test_empty_load_retries_once_and_then_waits_for_a_file_change(monkeypatch, tmp_path):
    window, v1_dir, load_calls = _stamp_window(monkeypatch, tmp_path)
    window._tag_map_stamp = window._shared_tag_csv_stamp()

    # 一過性の失敗（例: DL 書き込み中のファイルロック）で空マップが返る。
    window._load_shared_tag_translation_map = lambda: load_calls.append(1) or {}
    v1_dir.mkdir(parents=True)
    target = v1_dir / "config.json"
    target.write_text("{}", encoding="utf-8")

    # 1 回目はスタンプを消費しないので、同じスタンプでもう一度だけ試す。
    assert main_window.MainWindow._refresh_shared_tag_translation_map(window) is False
    # 2 回目も空なら恒久的に壊れた delivery とみなし、以降は読まない（コスト抑制）。
    assert main_window.MainWindow._refresh_shared_tag_translation_map(window) is False
    assert main_window.MainWindow._refresh_shared_tag_translation_map(window) is False
    assert len(load_calls) == 2

    # ファイルが変われば再試行し、復旧すればそのまま採用される。
    os.utime(target, (target.stat().st_atime, target.stat().st_mtime + 60))
    window._load_shared_tag_translation_map = lambda: {"1girl": ["1人の女の子"] + ["1girl"] * 7}
    assert main_window.MainWindow._refresh_shared_tag_translation_map(window) is True
    assert main_window.MainWindow._refresh_shared_tag_translation_map(window) is False


# ---------------------------------------------------------------------------
# 失敗時は既存のマップとスタンプを保持し、全経路で同じ意味論にする
# ---------------------------------------------------------------------------


def test_forced_refresh_keeps_the_current_map_when_the_load_fails(monkeypatch, tmp_path):
    """ダウンロード完了経路: 空振りで既存の訳を空マップに置き換えない。"""
    window, _v1_dir, load_calls = _stamp_window(monkeypatch, tmp_path)
    working = {"1girl": ["1人の女の子"] + ["1girl"] * 7}
    window.tag_translation_map = dict(working)
    window._tag_map_stamp = window._shared_tag_csv_stamp()
    window._load_shared_tag_translation_map = lambda: load_calls.append(1) or {}

    assert main_window.MainWindow._refresh_shared_tag_translation_map(window, force=True) is False
    assert window.tag_translation_map == working
    assert len(load_calls) == 1


def test_forced_failure_is_retried_once_by_the_next_periodic_refresh(monkeypatch, tmp_path):
    """強制読込の初回失敗を、非空マップがあっても次の定期 refresh が拾う。"""
    window, _v1_dir, load_calls = _stamp_window(monkeypatch, tmp_path)
    working = {"1girl": ["1人の女の子"] + ["1girl"] * 7}
    window.tag_translation_map = dict(working)
    window._tag_map_stamp = window._shared_tag_csv_stamp()
    window._load_shared_tag_translation_map = lambda: load_calls.append(1) or {}

    assert main_window.MainWindow._refresh_shared_tag_translation_map(window, force=True) is False
    # 同じスタンプでも、強制読込が残した再試行記録を通常 refresh が消費する。
    assert main_window.MainWindow._refresh_shared_tag_translation_map(window) is False
    assert len(load_calls) == 2
    # 2 回目の空振りで打ち切り、以降は同じ状態を読み直さない。
    assert main_window.MainWindow._refresh_shared_tag_translation_map(window) is False
    assert len(load_calls) == 2


def test_model_switch_keeps_the_map_and_the_stamp_when_the_load_fails(monkeypatch, tmp_path):
    window, v1_dir, load_calls = _stamp_window(monkeypatch, tmp_path)
    working = {"1girl": ["1人の女の子"] + ["1girl"] * 7}
    window.tag_translation_map = dict(working)
    window._tag_map_stamp = window._shared_tag_csv_stamp()
    window._load_shared_tag_translation_map = lambda: load_calls.append(1) or {}
    controller = model_mode_controller.ModelModeController(window)

    v1_dir.mkdir(parents=True)
    (v1_dir / "config.json").write_text("{}", encoding="utf-8")
    stamp_before = window._tag_map_stamp
    controller._reload_translation_map()

    # 空マップで既存の訳を潰さず、スタンプも消費しない。
    assert window.tag_translation_map == working
    assert window._tag_map_stamp == stamp_before
    # スタンプがずれたままなので、次の _refresh が同じ状態でもう一度試す。
    assert main_window.MainWindow._refresh_shared_tag_translation_map(window) is False
    assert len(load_calls) == 2


# ---------------------------------------------------------------------------
# 再試行の予算は refresh / モデル切替で共有する
# ---------------------------------------------------------------------------


def test_reload_budget_is_shared_between_the_refresh_and_model_switch(monkeypatch, tmp_path):
    """同じ壊れたスタンプを 2 つの入口から交互に叩いても、全量読込は 2 回で止まる。"""
    window, v1_dir, load_calls = _stamp_window(monkeypatch, tmp_path)
    window._tag_map_stamp = window._shared_tag_csv_stamp()
    window._load_shared_tag_translation_map = lambda: load_calls.append(1) or {}
    controller = model_mode_controller.ModelModeController(window)

    v1_dir.mkdir(parents=True)
    (v1_dir / "config.json").write_text("{}", encoding="utf-8")

    # 1 回目: 定期再読込の空振り（スタンプは消費しない）。
    assert main_window.MainWindow._refresh_shared_tag_translation_map(window) is False
    # 2 回目: モデル切替の空振り。ここで予算を使い切る。
    controller._reload_translation_map()
    # 3 回目: スタンプが消費済みなので、どちらの入口でも読み直さない。
    assert main_window.MainWindow._refresh_shared_tag_translation_map(window) is False
    controller._reload_translation_map()

    assert len(load_calls) == 2


# ---------------------------------------------------------------------------
# 打ち切り後もクールダウン経過なら 1 回だけ再試行する（mtime が変わらない復旧）
# ---------------------------------------------------------------------------


def test_abandoned_state_is_retried_after_the_cooldown(monkeypatch, tmp_path):
    window, v1_dir, load_calls = _stamp_window(monkeypatch, tmp_path)
    window._tag_map_stamp = window._shared_tag_csv_stamp()
    window._load_shared_tag_translation_map = lambda: load_calls.append(1) or {}
    logs: list[str] = []
    monkeypatch.setattr(main_window, "write_debug_log", lambda message, *a, **k: logs.append(str(message)))
    v1_dir.mkdir(parents=True)
    (v1_dir / "config.json").write_text("{}", encoding="utf-8")

    # 2 回空 → 打ち切り。mtime が変わらない間は読まない。
    assert main_window.MainWindow._refresh_shared_tag_translation_map(window) is False
    assert main_window.MainWindow._refresh_shared_tag_translation_map(window) is False
    assert main_window.MainWindow._refresh_shared_tag_translation_map(window) is False
    assert len(load_calls) == 2
    # 打ち切りは診断できるよう log に残す。
    assert any("pausing reload attempts" in line for line in logs)

    # クールダウン経過後は、ファイルが変わらなくても 1 回だけ再試行する。
    monkeypatch.setattr(main_window, "_TAG_MAP_RETRY_COOLDOWN_SECONDS", 0.0)
    window._load_shared_tag_translation_map = lambda: {"1girl": ["1人の女の子"] + ["1girl"] * 7}
    assert main_window.MainWindow._refresh_shared_tag_translation_map(window) is True
    assert window.tag_translation_map["1girl"][0] == "1人の女の子"
    # 成功したら通常のスタンプ一致で止まる。
    assert main_window.MainWindow._refresh_shared_tag_translation_map(window) is False


def test_failed_cooldown_retry_is_reabandoned_and_costs_one_read_per_window(monkeypatch, tmp_path):
    """クールタイム後の再試行も空振りする場合、期間あたり全量読込は 1 回で止まる。"""
    window, v1_dir, load_calls = _stamp_window(monkeypatch, tmp_path)
    clock = {"now": 1000.0}
    monkeypatch.setattr(main_window, "time", SimpleNamespace(monotonic=lambda: clock["now"]))
    window._tag_map_stamp = window._shared_tag_csv_stamp()
    window._load_shared_tag_translation_map = lambda: load_calls.append(1) or {}
    refresh = main_window.MainWindow._refresh_shared_tag_translation_map
    v1_dir.mkdir(parents=True)
    (v1_dir / "config.json").write_text("{}", encoding="utf-8")

    # 2 回空で打ち切り（T0 = 1000）。
    assert refresh(window) is False
    assert refresh(window) is False
    assert len(load_calls) == 2

    # クールタイム中の再読込は走らない。
    clock["now"] = 1000.0 + 59.0
    assert refresh(window) is False
    assert len(load_calls) == 2

    # 経過後の 1 回だけ読み、空なら直ちに再打ち切りされる。
    clock["now"] = 1000.0 + 61.0
    assert refresh(window) is False
    assert len(load_calls) == 3

    # 直後のリフレッシュも、新しいクールタイム中は読まない（連続 2 回にしない）。
    clock["now"] = 1000.0 + 61.0 + 1.0
    assert refresh(window) is False
    clock["now"] = 1000.0 + 61.0 + 59.0
    assert refresh(window) is False
    assert len(load_calls) == 3

    # 次の期間も 1 回だけ。
    clock["now"] = 1000.0 + 61.0 + 61.0
    assert refresh(window) is False
    assert len(load_calls) == 4


def test_forced_reload_waits_for_the_cooldown_while_abandoned(monkeypatch, tmp_path):
    """強制再読込（DL 完了）でも、打ち切り済みの状態ではクールタイムを守る。"""
    window, v1_dir, load_calls = _stamp_window(monkeypatch, tmp_path)
    clock = {"now": 1000.0}
    monkeypatch.setattr(main_window, "time", SimpleNamespace(monotonic=lambda: clock["now"]))
    window._tag_map_stamp = window._shared_tag_csv_stamp()
    window._load_shared_tag_translation_map = lambda: load_calls.append(1) or {}
    refresh = main_window.MainWindow._refresh_shared_tag_translation_map
    v1_dir.mkdir(parents=True)
    (v1_dir / "config.json").write_text("{}", encoding="utf-8")

    # 2 回空で打ち切り（T0 = 1000）。
    assert refresh(window) is False
    assert refresh(window) is False
    assert len(load_calls) == 2
    abandoned_at = window._tag_map_abandoned_at

    # クールタイム中の強制再読込は見送り、期限も延ばさない。
    clock["now"] = 1000.0 + 30.0
    assert refresh(window, force=True) is False
    assert len(load_calls) == 2
    assert window._tag_map_abandoned_at == abandoned_at

    # 元の期限が来たら 1 回だけ読む（見送った強制再読込で延びていない）。
    clock["now"] = 1000.0 + 61.0
    assert refresh(window) is False
    assert len(load_calls) == 3

    # 復旧すれば強制再読込でも採用される（force 本来の役目）。
    clock["now"] = 1000.0 + 122.0
    window._load_shared_tag_translation_map = lambda: {"1girl": ["1人の女の子"] + ["1girl"] * 7}
    assert refresh(window, force=True) is True
    assert window.tag_translation_map["1girl"][0] == "1人の女の子"


# ---------------------------------------------------------------------------
# v0.9 の言語別 CSV の置き換えもスタンプで検知する
# ---------------------------------------------------------------------------


def test_replacing_a_language_csv_triggers_a_reload(monkeypatch, tmp_path):
    window, _v1_dir, load_calls = _stamp_window(monkeypatch, tmp_path)
    controller = model_mode_controller.ModelModeController(window)

    controller._reload_translation_map()
    assert len(load_calls) == 1
    # 何も変わっていなければ（VLM トグル等）読み直さない。
    controller._reload_translation_map()
    assert len(load_calls) == 1

    v09_dir = tmp_path / "models" / constants.MODEL_DIR_NAME
    v09_dir.mkdir(parents=True)
    csv_path = v09_dir / "selected_tags_jp.csv"
    csv_path.write_text("1人の女の子\n", encoding="utf-8")
    controller._reload_translation_map()
    assert len(load_calls) == 2

    # 同一ファイルの差し替え（mtime 更新）も拾う。
    os.utime(csv_path, (csv_path.stat().st_atime, csv_path.stat().st_mtime + 60))
    controller._reload_translation_map()
    assert len(load_calls) == 3


# ---------------------------------------------------------------------------
# REQ-12: default model and fallback
# ---------------------------------------------------------------------------


def test_default_model_id_is_pixai_v1():
    """REQ-12.1: 設定が無い状態の設定読み込みで model_id は v1.0。"""
    settings = app_settings.load_settings(app_settings.get_default_config())
    assert settings.model.model_id == "pixai-tagger-v1.0"

    sparse = configparser.ConfigParser(interpolation=None)
    sparse.read_dict({"Model": {"verified_models": ""}})
    assert app_settings.load_settings(sparse).model.model_id == "pixai-tagger-v1.0"

    assert app_settings.Model().model_id == "pixai-tagger-v1.0"


def test_existing_config_model_id_is_not_migrated():
    """REQ-12.2: 既存ユーザーの選択（config.ini の model_id）は書き換えない。"""
    existing = configparser.ConfigParser(interpolation=None)
    existing.read_dict({"Model": {"model_id": "pixai-tagger-v0.9", "verified_models": ""}})

    settings = app_settings.load_settings(existing)

    assert settings.model.model_id == "pixai-tagger-v0.9"


def test_legacy_verified_config_without_model_id_keeps_v09(isolated_app_config):
    """マルチモデル以前の設定は暗黙の v0.9。新既定 v1.0 に切り替えない。"""
    isolated_app_config.write_text("[Model]\nverified = True\n", encoding="utf-8")

    settings = app_settings.load_settings(app_settings.load_config())

    assert settings.model.model_id == "pixai-tagger-v0.9"
    assert settings.model.verified_models == {"pixai-tagger-v0.9": True}


def test_legacy_verified_config_with_explicit_model_id_keeps_that_choice(isolated_app_config):
    """旧 verified が残っていても、ファイルに model_id があればそれを優先する。"""
    isolated_app_config.write_text(
        "[Model]\nmodel_id = pixai-tagger-v1.0\nverified = True\n", encoding="utf-8"
    )

    settings = app_settings.load_settings(app_settings.load_config())

    assert settings.model.model_id == "pixai-tagger-v1.0"
