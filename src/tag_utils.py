import csv
import hashlib
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from tagger_engine.text_io import atomic_write_text, read_text

import constants
from utils import write_debug_log


def get_txt_path(image_path: Path) -> Path:
    """Return the path to the txt file corresponding to the image path."""
    return image_path.with_suffix('.txt')

def normalize_tag_whitespace(value: str) -> str:
    """Collapse every whitespace run (including the full-width space) to one space.

    REQ-H2: the single-tag add used to normalize whitespace while the grid and bulk
    add did not, so "long  hair" and "long hair" were stored as different tags and
    one of them was invisible to search. Every add entry point now uses this helper.
    """
    return ' '.join(value.split())

def parse_tag_input(raw: str) -> list[str]:
    """Split comma-separated user input into whitespace-normalized, non-empty tags.

    REQ-H2: shared by the single add, the grid add and the bulk add so the same
    typed text becomes the same tag no matter which entry point is used.
    """
    tags: list[str] = []
    for part in normalize_tag_whitespace(raw).split(','):
        tag = normalize_tag_whitespace(part)
        if tag:
            tags.append(tag)
    return tags

def filter_new_tags(existing_tags: Sequence[str], tags_to_add: Sequence[str]) -> list[str]:
    """Return the tags that are not already present, comparing case-insensitively.

    REQ-H1: tag merging (tagging_core.merge_tags) already treats `solo` and `Solo` as
    the same tag; the manual entry points compared them exactly and could therefore
    create a duplicate that no later aggregation/deletion operation could remove
    (CUT-1 leaves those comparison rules alone). This is the shared entry-side gate.
    """
    seen = {tag.lower() for tag in existing_tags}
    new_tags: list[str] = []
    for tag in tags_to_add:
        key = tag.lower()
        if key in seen:
            continue
        seen.add(key)          # duplicate spellings inside the input collapse to one
        new_tags.append(tag)
    return new_tags

def get_tag_translations(mapping: dict[str, list[str]], tag: str) -> list[str] | None:
    """Look up a tag's translations, retrying with the map's normalized key form.

    REQ-H5: the map keys are normalized (`_` -> ' ') by load_tag_translation_map(),
    but the display side looked tags up verbatim. With underscore conversion off the
    three tag views silently lost translations. The map normalization itself is
    intentionally unchanged; this is only the read-side fallback.
    """
    translations = mapping.get(tag)
    if translations is None:
        translations = mapping.get(tag.replace('_', ' '))
    return translations

def is_image_sidecar(txt_path: Path) -> bool:
    """Return True when `txt_path` is the .txt sidecar of an existing image.

    REQ-H3: bulk add/delete and TagLoader used to edit/aggregate every *.txt in the
    folder, including unrelated text files. This matches the app's existing target
    definition (constants.IMAGE_EXTENSIONS + same-stem sidecar).
    """
    if txt_path.suffix.lower() != '.txt':
        return False
    return any(txt_path.with_suffix(ext).is_file() for ext in constants.IMAGE_EXTENSIONS)

def get_sidecar_txt_paths(base_dir: Path) -> list[Path]:
    """Return the sorted .txt sidecars of images under `base_dir`.

    REQ-H3/REQ-H4: the bulk workers and TagLoader share this target set, and the
    sorted order makes aggregation independent of the OS directory enumeration order.
    """
    return sorted(path for path in base_dir.rglob('*.txt') if is_image_sidecar(path))

def read_tags(txt_path: Path) -> list[str]:
    """Read tags from a txt file and return them as a list."""
    if not txt_path.is_file():
        return []
    try:
        # REQ-B4: BOM 付きの .txt でも先頭タグが "\ufefffoo" にならないよう
        # utf-8-sig で読む（BOM 無しはそのまま）。REQ-B2: 長パス変換も通す。
        content = read_text(txt_path, encoding='utf-8-sig').strip()
        if not content:
            return []
        # Remove leading/trailing whitespace from tags and exclude empty tags
        return [tag.strip() for tag in content.split(',') if tag.strip()]
    except Exception as e:
        # REQ-2.10: print は windowed ビルドで sys.stdout が無いとそれ自体が例外になり、
        # フォールバックの return [] まで到達しない。本体側と同じ debug log へ残す
        # （write_debug_log は [Debug] debug_log 有効時のみ記録する既存方針のまま）。
        write_debug_log(f"tag_utils.read_tags failed for {txt_path}: {type(e).__name__}: {e}")
        return []

def read_tags_strict(txt_path: Path) -> tuple[bool, list[str]]:
    """タグを読む。**読めなかった場合と「空」を区別する**（NFR-11 / REQ-4.1）。

    戻り値は `(ok, tags)`。ファイルが無い場合は `(True, [])`（空と同義）。
    存在するのに読めない（権限・ロック・復号失敗）場合は `(False, [])` を返し、
    呼び出し側は書き込まずに中止する。読めない既存タグを「空だった」として
    上書きしないための入口。
    """
    if not txt_path.is_file():
        return True, []
    try:
        content = read_text(txt_path, encoding='utf-8-sig').strip()
    except (OSError, UnicodeError, ValueError) as e:
        write_debug_log(
            f"tag_utils.read_tags_strict failed for {txt_path}: {type(e).__name__}: {e}")
        return False, []
    if not content:
        return True, []
    return True, [tag.strip() for tag in content.split(',') if tag.strip()]


def write_tags(txt_path: Path, tags: list[str]) -> bool:
    """Write a list of tags to a txt file (overwriting existing content).

    REQ-2.10: 書き込みは一時ファイル + os.replace で原子的に行い、成否を戻り値で返す。
    失敗しても例外は上げない（呼び出し側の現行契約を維持しつつ、成功扱いだけを防ぐ）。
    """
    # Join tags with ", " as separator
    content = ', '.join(tags)
    try:
        atomic_write_text(txt_path, content, fsync=False, verify=False)
        return True
    except Exception as e:
        write_debug_log(f"tag_utils.write_tags failed for {txt_path}: {type(e).__name__}: {e}")
        return False

def add_tags_to_file(txt_path: Path, tags_to_add: list[str]) -> bool:
    """Add new tags to an existing tag file (avoiding duplicates).

    戻り値は「新規タグがあって、かつ書き込みに成功した」ときだけ True（REQ-2.10）。
    """
    existing_tags = read_tags(txt_path)
    added = False
    for tag in tags_to_add:
        if tag not in existing_tags:
            existing_tags.append(tag)
            added = True

    if not added:
        return False
    return write_tags(txt_path, existing_tags)

def remove_tag_from_file(txt_path: Path, tag_to_remove: str) -> bool:
    """Remove the specified tag from the tag file。

    戻り値は「削除対象が存在し、かつ書き込みに成功した」ときだけ True（REQ-2.10）。
    """
    existing_tags = read_tags(txt_path)
    if tag_to_remove not in existing_tags:
        return False
    existing_tags.remove(tag_to_remove)
    return write_tags(txt_path, existing_tags)

# Must match the shipped filenames exactly (selected_tags_zh_CN.csv / _zh_TW.csv) -
# on a case-sensitive filesystem the lowercase forms silently fail to load.
_TRANSLATION_LANGUAGE_SUFFIXES = ["jp", "fr", "de", "es", "ru", "zh_CN", "zh_TW", "ko"]

# PixAI Tagger v1.0 translation delivery (spec REQ-2/REQ-3). The locale clones are
# `config.<locale>.json`; the two i18n files are validation-only metadata and are
# never treated as locales (D-2 / LOADER_CONTRACT.md §3).
_PIXAI_V1_BASE_FILE = "config.json"
_PIXAI_V1_META_FILE = "config.i18n.meta.json"
_PIXAI_V1_MANIFEST_FILE = "config.i18n.delivery-manifest.json"

def load_tag_translation_map(model_dir: Path, *fallback_dirs: Path | None) -> dict[str, list[str]]:
    """
    指定されたディレクトリの `selected_tags.csv`（英語, PixAI形式）を基準に、
    `selected_tags_<lang>.csv` が存在する言語だけ翻訳を持たせた辞書を作る。
    戻り値の形式: { 'english_tag': ['Japanese', 'French', 'German', 'Spanish', 'Russian', 'Zh_CN', 'Zh_TW', 'Korean'] }

    キーはタグ名文字列そのものなので、この辞書はPixAI以外のモデルのタグにも
    そのままlookupできる（2026-08-31、design.md 6.7節改訂）。呼び出し側
    （main_window.py / model_mode_controller.py）は常にPixAI自身のディレクトリ
    （`constants.MODEL_PATH.parent`）を渡す運用にし、モデルごとに翻訳CSVを
    個別管理することはしない。danbooru系タグ語彙はモデル間でかなり重複するため
    大半のタグは翻訳が効き、PixAI側に無いタグ（他モデル固有の語彙）は英語表示に
    フォールバックする。

    以前は9ファイル全部が揃っていないと（1つでも欠けると）全言語分を空で返す
    「全部か無か」のゲートだったが、言語ごとに独立して存在チェックする方式に
    変更した。存在しない言語の翻訳は英語タグ名でフォールバックする。

    CSVファイルの構造:
    - English (selected_tags.csv): id,tag_id,name,category,count,ips (nameが3列目、インデックス2)
    - 各言語 (selected_tags_<lang>.csv): 1列目（インデックス0）に翻訳が格納されている
    """
    mapping: dict[str, list[str]] = {}

    # 探索先は「渡されたディレクトリ → fallback_dirs」の順。frozen ビルドでは同梱CSVが
    # models/pixai-tagger-v0.9 に配置される一方、旧レイアウトのインストールでは
    # MODEL_PATH.parent が pixai-tagger-v0.9-onnx/ を指すことがあり、両者が食い違う。
    # ファイル単位でフォールバックすることで、配置がどちらでも翻訳が効く。
    search_dirs: list[Path] = [model_dir]
    for extra in fallback_dirs:
        if extra is not None and extra not in search_dirs:
            search_dirs.append(extra)

    def _find(file_name: str) -> Path | None:
        for directory in search_dirs:
            candidate = directory / file_name
            if candidate.is_file():
                return candidate
        return None

    english_csv_path = _find("selected_tags.csv")
    if english_csv_path is None:
        return mapping

    # REQ-H6: resolve translations per generation (directory), not per file. The
    # English CSV defines the generation; each language is taken from the same
    # directory when present. Only a language missing there falls back to the old
    # file-level search, and that mixing is recorded because the row counts can
    # coincidentally match while the translations belong to another generation.
    english_dir = english_csv_path.parent

    def _find_language(file_name: str) -> Path | None:
        same_generation = english_dir / file_name
        if same_generation.is_file():
            return same_generation
        fallback = _find(file_name)
        if fallback is not None:
            write_debug_log(
                f"tag translations: {file_name} was not found in {english_dir}; using "
                f"{fallback.parent} instead (generations may be mixed)"
            )
        return fallback

    language_paths = [_find_language(f"selected_tags_{suffix}.csv") for suffix in _TRANSLATION_LANGUAGE_SUFFIXES]
    if not any(p is not None for p in language_paths):
        # このモデルには翻訳ファイルが一切無い（PixAI以外の全モデルはこちらに該当する）。
        # 呼び出し側は空辞書に対して英語タグへフォールバックするので、これ以上何もしなくてよい。
        return mapping

    def _read_data_records(path: Path) -> list[list[str]]:
        """ヘッダーを読み飛ばし、`csv.reader` の論理レコード単位で全行を返す。

        クォート内の改行を含むフィールドも 1 レコードとして数える（物理行で数えない）。
        """
        with open(path, 'r', encoding='utf-8') as handle:
            reader = csv.reader(handle)
            next(reader, None)  # ヘッダー
            return list(reader)

    try:
        # 英語版CSVを読み込む（ベースとなる）。REQ-5.13: 短い行・空行を「詰めて落とす」と
        # 以降の翻訳が全部 1 行ずつズレるため、空文字のプレースホルダで位置を保つ。
        english_tags: list[str] = []
        for row in _read_data_records(english_csv_path):
            if len(row) >= 3:
                # 3列目（インデックス2）がタグ名、アンダースコアをスペースに変換
                english_tags.append(row[2].strip().replace('_', ' '))
            else:
                english_tags.append('')

        # 各翻訳ファイルを読み込む（存在しないファイルは空リストのまま＝英語でフォールバック）
        all_translations: list[list[str]] = []
        for suffix, lang_path in zip(_TRANSLATION_LANGUAGE_SUFFIXES, language_paths):
            translations: list[str] = []
            if lang_path is not None:
                translations = [
                    (row[0].strip().rstrip(',') if row else '')
                    for row in _read_data_records(lang_path)
                ]
                # REQ-5.14: レコード数が英語と食い違う翻訳は位置合わせ自体が不可能。
                # ズレた翻訳を黙って出さず、その言語だけ英語へフォールバックする
                # （存在しないファイルと同じ扱い。他の言語は巻き込まない）。
                if len(translations) != len(english_tags):
                    write_debug_log(
                        f"tag translations: {lang_path.name} has {len(translations)} data "
                        f"records but selected_tags.csv has {len(english_tags)}; dropping "
                        f"{suffix} and falling back to English"
                    )
                    translations = []
            all_translations.append(translations)

        # 英語タグと翻訳を対応付ける（同じレコード位置どうし）
        for i, en_tag in enumerate(english_tags):
            if en_tag:
                trans_list = []
                for trans_data in all_translations:
                    if i < len(trans_data) and trans_data[i]:
                        trans_list.append(trans_data[i])
                    else:
                        # データがない場合は英語タグをそのまま使用
                        trans_list.append(en_tag)
                mapping[en_tag] = trans_list

    except Exception as e:
        # REQ-5.14: print / traceback.print_exc() は windowed ビルドで stdout/stderr が
        # 無いとそれ自体が落ちるうえ利用者の手元に残らない。例外情報ごと debug log へ。
        # 影響範囲は現行どおり全体（mapping は空のまま＝全言語が英語表示にフォールバック）。
        write_debug_log(
            f"tag translations: failed to load {english_csv_path}: "
            f"{type(e).__name__}: {e}"
        )

    return mapping


def _bytes_sha256(data: bytes) -> str:
    """Return the SHA-256 of in-memory bytes (the delivery-manifest's base check, D-1)."""
    return hashlib.sha256(data).hexdigest()


def _json_fingerprint(value: Any) -> str:
    """Fingerprint a JSON value exactly as LOADER_CONTRACT.md §3 / main.py does.

    The separators and `ensure_ascii=False` are part of the contract: a different
    serialisation produces a different digest for identical data.
    """
    return hashlib.sha256(
        json.dumps(value, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    ).hexdigest()


# json raises RecursionError (not a ValueError) for deeply nested input, and every
# caller of these loaders runs on the UI thread with no surrounding try, so a single
# hand-crafted file would take the whole window down. Handle it like any other parse
# failure. MemoryError is deliberately NOT caught: a real out-of-memory condition is
# not recoverable by falling back to English, and swallowing it would leave the
# process in an unknown state.
_JSON_READ_ERRORS = (OSError, ValueError, RecursionError)
_JSON_PARSE_ERRORS = (ValueError, UnicodeDecodeError, RecursionError)


def _read_json_object(path: Path, label: str) -> dict[str, Any] | None:
    """Read a JSON object, logging (not raising) on missing/broken/non-object files."""
    try:
        # utf-8-sig tolerates a BOM (read_tags() already does); a plain utf-8 read would
        # choke on the first byte and disable every language for a cosmetic difference.
        with path.open("r", encoding="utf-8-sig") as handle:
            data: Any = json.load(handle)
    except _JSON_READ_ERRORS as e:
        # json.JSONDecodeError and UnicodeDecodeError are both ValueErrors, so a
        # truncated download / wrong encoding is isolated here.
        write_debug_log(f"pixai v1 translations: could not read {label} {path}: {type(e).__name__}: {e}")
        return None
    if not isinstance(data, dict):
        write_debug_log(f"pixai v1 translations: {label} {path} is not a JSON object")
        return None
    return data


def _find_pixai_v1_canonical_dir(model_dir: Path, fallback_dirs: Sequence[Path | None]) -> Path | None:
    """Return the first directory holding BOTH i18n metadata files (REQ-2).

    Generation consistency matters more than per-file fallback: the base config.json
    and every clone must come from the same directory, otherwise indices can line up
    while the translations belong to another generation (cf. REQ-H6 for v0.9).
    """
    seen: set[Path] = set()
    candidates: list[Path | None] = [model_dir, *fallback_dirs]
    for directory in candidates:
        if directory is None or directory in seen:
            continue
        seen.add(directory)
        if (directory / _PIXAI_V1_META_FILE).is_file() and (directory / _PIXAI_V1_MANIFEST_FILE).is_file():
            return directory
    return None


def _manifest_file_entries(manifest: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Map manifest `files` entries by file name (validation-only, D-2)."""
    entries = manifest.get("files")
    if not isinstance(entries, list):
        return {}
    result: dict[str, dict[str, Any]] = {}
    for entry in entries:
        if isinstance(entry, dict) and isinstance(entry.get("name"), str):
            result[entry["name"]] = entry
    return result


def _load_validated_pixai_v1_locale(
    canonical_dir: Path,
    locale: str,
    locale_entry: Any,
    meta: dict[str, Any],
    base_tag_count: int,
    manifest_files: dict[str, dict[str, Any]],
) -> list[str] | None:
    """Return one locale's `tags` array, or None when that language must fall back.

    REQ-3.2 validates each language independently so a broken clone only disables
    itself: (a) readable JSON, (b) `tags` is a string list of the expected count,
    (c) the clone's `tags_split` fingerprint matches meta, (d) meta's language
    matches the filename. The delivery manifest's per-file SHA-256 is checked last
    so a clone whose rows were reordered (same count/split) cannot silently pair
    every index with the wrong base tag; a clone the manifest does not describe is
    unverifiable and falls back as well.
    """
    if not isinstance(locale_entry, dict):
        write_debug_log(
            f"pixai v1 translations: {locale} has no meta entry; falling back to English for {locale}"
        )
        return None

    if locale_entry.get("language") != locale:
        write_debug_log(
            f"pixai v1 translations: meta language {locale_entry.get('language')!r} "
            f"does not match locale {locale!r}; falling back to English for {locale}"
        )
        return None

    expected_count: Any = locale_entry.get("tag_count", meta.get("tag_count"))
    if not isinstance(expected_count, int) or isinstance(expected_count, bool):
        write_debug_log(
            f"pixai v1 translations: {locale} has no valid tag_count in meta; "
            f"falling back to English for {locale}"
        )
        return None

    expected_split_sha: Any = locale_entry.get("tags_split_sha256", meta.get("tags_split_sha256"))
    if not isinstance(expected_split_sha, str) or not expected_split_sha:
        write_debug_log(
            f"pixai v1 translations: {locale} has no tags_split_sha256 in meta; "
            f"falling back to English for {locale}"
        )
        return None

    clone_path = canonical_dir / f"config.{locale}.json"
    if not clone_path.is_file():
        write_debug_log(
            f"pixai v1 translations: {clone_path.name} is missing; falling back to English for {locale}"
        )
        return None

    try:
        clone_raw = clone_path.read_bytes()
    except OSError as e:
        write_debug_log(
            f"pixai v1 translations: could not read {clone_path.name}: "
            f"{type(e).__name__}: {e}; falling back to English for {locale}"
        )
        return None

    try:
        clone: Any = json.loads(clone_raw.decode("utf-8-sig"))
    except _JSON_PARSE_ERRORS as e:
        write_debug_log(
            f"pixai v1 translations: could not parse {clone_path.name}: "
            f"{type(e).__name__}: {e}; falling back to English for {locale}"
        )
        return None
    if not isinstance(clone, dict):
        write_debug_log(
            f"pixai v1 translations: {clone_path.name} is not a JSON object; "
            f"falling back to English for {locale}"
        )
        return None

    tags = clone.get("tags")
    if not isinstance(tags, list) or not all(isinstance(tag, str) for tag in tags):
        write_debug_log(
            f"pixai v1 translations: {clone_path.name} has no string `tags` list; "
            f"falling back to English for {locale}"
        )
        return None

    if len(tags) != expected_count or len(tags) != base_tag_count:
        # A count mismatch makes index pairing impossible. Never zip a shorter list: the
        # rest would silently shift by the missing rows (Index Alignment rule).
        write_debug_log(
            f"pixai v1 translations: {clone_path.name} has {len(tags)} tags but meta has "
            f"{expected_count} and the base config has {base_tag_count}; "
            f"falling back to English for {locale}"
        )
        return None

    actual_split_sha = ""
    try:
        actual_split_sha = _json_fingerprint(clone.get("tags_split"))
    except (TypeError, ValueError, RecursionError) as e:
        # json.loads accepts lone surrogates, but UTF-8 encoding them for the digest
        # raises. Isolate the failure to this language instead of aborting the map.
        write_debug_log(
            f"pixai v1 translations: could not fingerprint {clone_path.name} tags_split "
            f"({type(e).__name__}: {e}); falling back to English for {locale}"
        )
        return None
    if actual_split_sha != expected_split_sha:
        write_debug_log(
            f"pixai v1 translations: {clone_path.name} tags_split fingerprint {actual_split_sha} "
            f"does not match meta {expected_split_sha}; falling back to English for {locale}"
        )
        return None

    # Manifest validation last: a reordered clone keeps the same tag count and
    # tags_split fingerprint, so only the whole-file hash can catch the misalignment.
    manifest_entry = manifest_files.get(clone_path.name)
    if manifest_entry is None:
        # Without an entry the whole-file hash cannot be checked, and that hash is the
        # only check that catches a clone whose rows were reordered. Treat a delivery
        # that does not describe this file as unverified instead of trusting it.
        write_debug_log(
            f"pixai v1 translations: the delivery manifest has no entry for "
            f"{clone_path.name}; falling back to English for {locale}"
        )
        return None
    expected_file_bytes = manifest_entry.get("bytes")
    expected_file_sha = manifest_entry.get("sha256")
    if (
        not isinstance(expected_file_bytes, int)
        or isinstance(expected_file_bytes, bool)
        or not isinstance(expected_file_sha, str)
        or not expected_file_sha
    ):
        write_debug_log(
            f"pixai v1 translations: manifest entry for {clone_path.name} is invalid; "
            f"falling back to English for {locale}"
        )
        return None
    actual_file_sha = _bytes_sha256(clone_raw)
    if len(clone_raw) != expected_file_bytes or actual_file_sha != expected_file_sha:
        write_debug_log(
            f"pixai v1 translations: {clone_path.name} does not match the delivery "
            f"manifest (bytes {len(clone_raw)} vs {expected_file_bytes}, sha256 "
            f"{actual_file_sha} vs {expected_file_sha}); falling back to English for {locale}"
        )
        return None

    return tags


def load_pixai_v1_translation_map(
    model_dir: Path, *fallback_dirs: Path | None
) -> dict[str, list[str]]:
    """Load the PixAI Tagger v1.0 clone translations as `{english_tag: [8 langs]}`.

    The return shape matches `load_tag_translation_map()` so the display side needs no
    changes (REQ-5). Differences from the v0.9 CSV loader:

    - Everything (base `config.json`, clones, meta, manifest) is resolved from a single
      canonical directory (REQ-2), never file-by-file across directories.
    - The downloaded base `config.json` must match the delivery-manifest's whole-file
      SHA-256 and byte size (D-1). A mismatch disables the entire v1.0 map because the
      index correspondence can no longer be trusted.
    - Each locale is validated independently (REQ-3); failures fall back to English for
      that language only.
    - Only cells that differ from the base English tag are used as translations
      (REQ-4). Every other slot keeps the English tag.

    Returns an empty dict when no canonical directory exists or the base config has not
    been downloaded yet (REQ-3.1); reload after the download is REQ-8's job.
    """
    canonical_dir = _find_pixai_v1_canonical_dir(model_dir, fallback_dirs)
    if canonical_dir is None:
        write_debug_log(
            "pixai v1 translations: no directory has both "
            f"{_PIXAI_V1_META_FILE} and {_PIXAI_V1_MANIFEST_FILE}; v1.0 map is empty"
        )
        return {}

    manifest = _read_json_object(canonical_dir / _PIXAI_V1_MANIFEST_FILE, "delivery manifest")
    meta = _read_json_object(canonical_dir / _PIXAI_V1_META_FILE, "i18n meta")
    if manifest is None or meta is None:
        return {}

    base_info = manifest.get("base")
    if not isinstance(base_info, dict):
        write_debug_log("pixai v1 translations: delivery manifest has no `base` object; v1.0 map is empty")
        return {}
    expected_sha = base_info.get("sha256")
    expected_bytes = base_info.get("bytes")
    if (
        not isinstance(expected_sha, str)
        or not expected_sha
        or not isinstance(expected_bytes, int)
        or isinstance(expected_bytes, bool)
    ):
        write_debug_log("pixai v1 translations: delivery manifest base has no valid sha256/bytes; v1.0 map is empty")
        return {}

    base_path = canonical_dir / _PIXAI_V1_BASE_FILE
    if not base_path.is_file():
        # Expected before the model download completes; not an error (REQ-3.1).
        write_debug_log(
            f"pixai v1 translations: {base_path} is not downloaded yet; v1.0 map is empty"
        )
        return {}

    try:
        # Read once: hashing one open and parsing another would let the file change
        # between validation and use, pairing clones with unverified tags.
        base_raw = base_path.read_bytes()
    except OSError as e:
        write_debug_log(
            f"pixai v1 translations: could not read {base_path}: {type(e).__name__}: {e}"
        )
        return {}
    actual_bytes = len(base_raw)
    actual_sha = _bytes_sha256(base_raw)

    if actual_bytes != expected_bytes or actual_sha != expected_sha:
        # The clone rows are index-aligned to this exact base file. A different config
        # means the index correspondence is void, so no language is partially applied.
        write_debug_log(
            f"pixai v1 translations: {base_path} does not match the delivery manifest "
            f"(bytes {actual_bytes} vs {expected_bytes}, sha256 {actual_sha} vs "
            f"{expected_sha}); disabling the whole v1.0 map"
        )
        return {}

    try:
        base = json.loads(base_raw.decode("utf-8-sig"))
    except _JSON_PARSE_ERRORS as e:
        write_debug_log(
            f"pixai v1 translations: could not parse {base_path}: {type(e).__name__}: {e}"
        )
        return {}
    if not isinstance(base, dict):
        write_debug_log(f"pixai v1 translations: {base_path} is not a JSON object")
        return {}
    base_tags = base.get("tags")
    if not isinstance(base_tags, list) or not all(isinstance(tag, str) for tag in base_tags):
        write_debug_log(
            f"pixai v1 translations: {base_path} has no string `tags` list; v1.0 map is empty"
        )
        return {}

    top_level_count = meta.get("tag_count")
    if not isinstance(top_level_count, int) or isinstance(top_level_count, bool):
        # The per-language counts below still guard index alignment; only this global
        # cross-check is lost, so log it instead of failing silently.
        write_debug_log(
            f"pixai v1 translations: meta tag_count {top_level_count!r} is not an integer; "
            f"skipping the base tag_count check"
        )
    elif len(base_tags) != top_level_count:
        write_debug_log(
            f"pixai v1 translations: {base_path} has {len(base_tags)} tags but meta says "
            f"{top_level_count}; disabling the whole v1.0 map"
        )
        return {}

    locale_entries = meta.get("locales")
    if not isinstance(locale_entries, dict):
        write_debug_log("pixai v1 translations: meta has no `locales` object; v1.0 map is empty")
        return {}

    manifest_files = _manifest_file_entries(manifest)
    locale_tags: list[list[str] | None] = []
    for locale in _TRANSLATION_LANGUAGE_SUFFIXES:
        locale_tags.append(
            _load_validated_pixai_v1_locale(
                canonical_dir,
                locale,
                locale_entries.get(locale),
                meta,
                len(base_tags),
                manifest_files,
            )
        )

    mapping: dict[str, list[str]] = {}
    for index, raw_english in enumerate(base_tags):
        if not raw_english.strip():
            continue
        # Same display-side key normalisation as the v0.9 loader; key collisions keep
        # the later row (dict assignment), which REQ-5 asks to freeze in a test.
        english_tag = raw_english.strip().replace("_", " ")
        values: list[str] = []
        for tags in locale_tags:
            # A blank cell is not a usable translation (a partially broken clone could
            # otherwise erase the label). Treat it like the English fallback, as the
            # v0.9 loader does. The cell is stored stripped: the v0.9 loader strips its
            # cells too, and a padded v1.0-only key would reach the UI with whitespace
            # no normalisation step removes.
            cell = tags[index].strip() if tags is not None else ""
            if cell and cell != raw_english.strip():
                values.append(cell)
            else:
                values.append(english_tag)
        mapping[english_tag] = values

    return mapping
