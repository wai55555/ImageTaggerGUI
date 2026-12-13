from __future__ import annotations

import configparser
import csv
import inspect
import json
import math
import os
import sys
import traceback
from collections import deque
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor
from concurrent.futures import wait as _futures_wait
from dataclasses import dataclass, field
from enum import Enum, IntEnum, auto
from pathlib import Path
from time import perf_counter
from typing import TYPE_CHECKING, Any, Callable, Mapping, Sequence

import constants
from constants import BASE_DIR

if TYPE_CHECKING:
    import numpy as np
    import onnxruntime as ort  # type: ignore
    from numpy.typing import NDArray
    from PIL import Image, ImageOps
else:
    try:
        import numpy as np
        import onnxruntime as ort  # type: ignore
        from numpy.typing import NDArray
        from PIL import Image, ImageOps
    except ImportError:
        np = None
        NDArray = None
        Image = None
        ImageOps = None
        ort = None

LOG_FILE_PATH = BASE_DIR / "debug_log.txt"
CONFIG_PATH = BASE_DIR / "config.ini"

from app_settings import (
    DEFAULT_CHARACTER_THRESHOLD,
    AppSettings,
    load_settings,
    normalize_hidden_onnx_value,
)
from onnx_providers import classify_provider, make_session
from text_io import atomic_write_text, long_path_str, read_text
from text_io import is_file as text_is_file
from utils import GetString, config_mapping, log_dbg

# カテゴリ別の最大タグ数が1つも指定されていない場合に適用する出力上限。
# 呼び出し側（GUI）は必ず設定値を渡すので、これが効くのは max_tags を省略して
# predict() を直接呼んだとき（単体テスト・スクリプト利用）だけ。出力仕様に影響
# するため、無名の 100 ではなく根拠付きの定数として置く。
DEFAULT_TAG_OUTPUT_CAP = 100

# 透過画像を推論へ渡すときの合成背景（REQ-A9）。マニフェストで
# inference.alpha_background_rgb を指定していないモデルにも同じ既定を適用する。
# 値は唯一の既存定義（pixai-tagger-v1.0 の [255, 255, 255]）と VLM 経路の
# 平坦化色に合わせた白。モデルごとに透明の扱いが変わるのを防ぐ。
DEFAULT_ALPHA_BACKGROUND_RGB = (255, 255, 255)


_get_string: GetString = lambda section, key, **kwargs: str(key)

if not TYPE_CHECKING:
    if np is None or Image is None or ort is None:
        log_dbg(_get_string("TaggerCore", "Info_Required_Libraries_Missing"))
        if __name__ != "__main__":
            raise ImportError(_get_string("TaggerCore", "Error_Required_Libraries_NotFound"))
        sys.exit(1)

# REQ-3.3: バッチ処理の骨格（batch_runner）と共有する型は batch_types へ移した。
# 既存の `from tagging_core import FileChange` 等が壊れないよう、ここで再エクスポートする。
from batch_runner import (
    ERROR as _OUTCOME_ERROR,
)
from batch_runner import (
    UNCHANGED as _OUTCOME_UNCHANGED,
)
from batch_runner import (
    WRITTEN as _OUTCOME_WRITTEN,
)
from batch_runner import (
    BatchResult,
    ItemContext,
    ItemOutcome,
    duplicate_output_indices,
    is_ask_target,
    run_batch,
)
from batch_types import ExistingFileMode, FileChange, OverwriteDecision

EXISTING_FILE_MODE_MAP: dict[str, ExistingFileMode] = {
    "ASK": ExistingFileMode.ASK,
    "OVERWRITE": ExistingFileMode.OVERWRITE,
    "SKIP": ExistingFileMode.SKIP,
    "APPEND": ExistingFileMode.APPEND,
}


def parse_existing_file_mode(raw: str, get_string: GetString | None = None) -> ExistingFileMode:
    """config.ini の文字列を ExistingFileMode に変換する。不正値は ASK にフォールバック
    し、警告をデバッグログに残す（spec.md 5.2節）。"""
    mode = EXISTING_FILE_MODE_MAP.get(str(raw).strip().upper())
    if mode is None:
        _get_string_internal = get_string if get_string else _get_string
        log_dbg(_get_string_internal("TaggerCore", "Invalid_Existing_Mode_Debug", raw=raw))
        return ExistingFileMode.ASK
    return mode


def merge_tags(existing_tags: list[str], generated_tags: list[str]) -> list[str]:
    """既存タグを先頭に保持し、含まれていない生成タグだけを末尾に追加する（spec.md 3.1節）。

    - 重複判定は大文字小文字を無視した完全一致
    - 既存タグ同士の重複や表記ゆれ（`long hair` vs `long_hair`）は正規化しない
    - 純粋関数。呼び出し側は戻り値が existing_tags と等しいかで書き込み要否を判断する
    """
    seen = {tag.lower() for tag in existing_tags}
    appended: list[str] = []
    for tag in generated_tags:
        key = tag.lower()
        if key in seen:
            continue
        seen.add(key)          # 生成タグ側の重複も1回だけ採用する
        appended.append(tag)
    return existing_tags + appended


class TagCategory(IntEnum):
    GENERAL = 0
    ARTIST = 1
    RATING = 2
    COPYRIGHT = 3
    CHARACTER = 4
    META = 5
    # cl_tagger exposes "Model" and "Quality" as first-class categories (its defining
    # feature); camie-tagger-v2 exposes "Year". Kept separate from META so each can carry
    # its own threshold / max-count in the per-category dialog.
    MODEL = 6
    QUALITY = 7
    YEAR = 8
    STYLE = 9

# Settings-side category name -> TagCategory. Mirrors app_settings.TAG_CATEGORY_NAMES;
# kept here as a plain dict so tagging_core stays free of an app_settings import.
CATEGORY_NAME_TO_ENUM: dict[str, "TagCategory"] = {
    "general": TagCategory.GENERAL,
    "character": TagCategory.CHARACTER,
    "rating": TagCategory.RATING,
    "copyright": TagCategory.COPYRIGHT,
    "artist": TagCategory.ARTIST,
    "meta": TagCategory.META,
    "model": TagCategory.MODEL,
    "quality": TagCategory.QUALITY,
    "year": TagCategory.YEAR,
    "style": TagCategory.STYLE,
}

@dataclass(frozen=True)
class TagPrediction:
    name: str
    score: float
    category: TagCategory

@dataclass
class TagResult:
    tags: list[TagPrediction] = field(default_factory=list)
    series_tags: tuple[str, ...] = field(default_factory=tuple)

@dataclass(frozen=True)
class TagMeta:
    name: str
    category: int
    count: int | None = None
    ips: tuple[str, ...] = ()

_CATEGORY_LOOKUP: dict[str, int] = {
    "0": 0, "general": 0,
    "1": 1, "artist": 1,
    "2": 2, "rating": 2,
    "3": 3, "copyright": 3,
    "4": 4, "character": 4,
    "5": 5, "meta": 5,
    "9": 2,           # wd-14 / wd-eva02-large-v3 / wd-eva02-2026-canary use "9" for rating
    "6": 6, "model": 6,     # cl_tagger (Model tags - 25-26 of them)
    "7": 7, "quality": 7,   # cl_tagger / cl_tagger v2 (best/normal/bad/worst quality)
    "8": 8, "year": 8,      # camie-tagger-v2
    "style": 9,
}

TagsCsvFormat = str  # "pixai6col" | "simple3col" | "wd4col" | "idx_json" | "pixai_v1_config" | "camie_metadata_json"

def _resolve_category(category_str: str) -> int | None:
    try:
        return _CATEGORY_LOOKUP[category_str.strip().lower()]
    except KeyError:
        return None


def _resolve_category_keep_row(category_str: str, *, context: str) -> int:
    """Like _resolve_category, but never drops the row: an unrecognized category is
    treated as GENERAL. Every tag loader MUST use this - infer_batch_prepared pairs
    labels with model scores by index (zip(self.tags, scores)), so a single skipped
    row shifts every later tag onto the wrong score."""
    resolved = _resolve_category(category_str)
    if resolved is None:
        log_dbg(f"load_selected_tags[{context}]: unknown category {category_str!r}; "
                f"mapping to GENERAL to keep index alignment")
        return int(TagCategory.GENERAL)
    return resolved

def _category_slot(category_key: Any) -> int | None:
    """閾値／上限の Mapping のキーをカテゴリ ID（int）へ落とす。

    `TagCategory` は IntEnum なので int キーでも同じスロットを指す。解釈できない
    キーは呼び出し側で「使われないキー」として無視する（改修前の辞書引きと同じ挙動）。
    """
    try:
        return int(category_key)
    except (TypeError, ValueError):
        return None


def _cell(cells: list[str], index: int) -> str:
    """CSV 行から列を取り出す。短い行は空文字で位置を保持する（REQ-A1）。

    infer_batch_prepared はラベルとスコアを index で zip するため、短い行を
    `continue` で飛ばすと以降のタグがすべて別のスコアに結び付く。
    """
    return cells[index] if index < len(cells) else ""


def _is_blank_csv_row(cells: list[str]) -> bool:
    """物理的な空行だけをデータ行でないとみなす（REQ-A1 / PR#38 レビュー指摘）。

    区切り文字だけの行（`,,` や `,,,,,`）は「列を持つ空レコード」であり、落とすと
    以降の行が 1 行ずつずれてスコア対応が壊れる。プレースホルダ（空文字）として
    位置を保つ。空白だけの行も同様に保持する: 末尾に余分な行が増えても `zip(tags,
    scores)` が短い方で切るため、後続の対応はずれない（落とす方が危険）。
    """
    return not cells


def _load_selected_tags_pixai6col(tags_path: Path) -> list[TagMeta]:
    labels: list[TagMeta] = []
    with tags_path.open(encoding="utf-8", newline="") as fp:
        reader = csv.reader(fp)
        try:
            next(reader)
        except StopIteration:
            return []
        for cells in reader:
            if _is_blank_csv_row(cells):
                continue
            tag_name = _cell(cells, 2)
            category = _resolve_category_keep_row(_cell(cells, 3), context="pixai6col")
            count_str = _cell(cells, 4)
            ips_json = _cell(cells, 5)
            try:
                count = int(count_str) if count_str else None
            except ValueError:
                count = None
            ips: tuple[str, ...] = ()
            if ips_json:
                try:
                    parsed = json.loads(ips_json)
                    if isinstance(parsed, list):
                        ips = tuple(str(item) for item in parsed)
                except json.JSONDecodeError:
                    pass
            labels.append(TagMeta(name=tag_name, category=category, count=count, ips=ips))
    return labels

def _load_selected_tags_simple3col(tags_path: Path) -> list[TagMeta]:
    """OppaiOracle: tag_id,name,category (3 columns, no count/ips)."""
    labels: list[TagMeta] = []
    with tags_path.open(encoding="utf-8", newline="") as fp:
        reader = csv.reader(fp)
        try:
            next(reader)
        except StopIteration:
            return []
        for cells in reader:
            if _is_blank_csv_row(cells):
                continue
            category = _resolve_category_keep_row(_cell(cells, 2), context="simple3col")
            labels.append(TagMeta(name=_cell(cells, 1), category=category, count=None, ips=()))
    return labels

def _load_selected_tags_wd4col(tags_path: Path) -> list[TagMeta]:
    """wd-14 / wd-eva02-large-v3 / wd-eva02-2026-canary: tag_id,name,category,count."""
    labels: list[TagMeta] = []
    with tags_path.open(encoding="utf-8", newline="") as fp:
        reader = csv.reader(fp)
        try:
            next(reader)
        except StopIteration:
            return []
        for cells in reader:
            if _is_blank_csv_row(cells):
                continue
            category = _resolve_category_keep_row(_cell(cells, 2), context="wd4col")
            count_str = _cell(cells, 3)
            try:
                count = int(count_str) if count_str else None
            except ValueError:
                count = None
            labels.append(TagMeta(name=_cell(cells, 1), category=category, count=count, ips=()))
    return labels

class _IndexPairsDict(dict):
    """`json.load(object_pairs_hook=...)` の結果。重複キーを記録しておく。

    json は重複キーを後勝ちで潰すため、parse 後の dict からは「重複していた」ことを
    検出できない。インデックスの重複はタグとスコアの対応ずれに直結するので、
    parse 時点で記録して REQ-A2 の検証へ渡す。
    """

    duplicate_keys: tuple[str, ...] = ()


def _index_pairs_hook(pairs: list[tuple[str, Any]]) -> _IndexPairsDict:
    result = _IndexPairsDict()
    duplicates: list[str] = []
    for key, value in pairs:
        if key in result:
            duplicates.append(key)
        result[key] = value
    result.duplicate_keys = tuple(duplicates)
    return result


def _load_index_json(tags_path: Path) -> Any:
    """重複キーを記録しつつ JSON を読む（REQ-A2）。"""
    with tags_path.open(encoding="utf-8") as fp:
        return json.load(fp, object_pairs_hook=_index_pairs_hook)


def _as_index_key(key: Any) -> int | None:
    try:
        return int(key)
    except (TypeError, ValueError):
        return None


def _first_missing_indices(indices: list[int], limit: int = 5) -> list[int]:
    """昇順インデックスの欠番を先頭から最大 `limit` 個返す。

    `set(range(indices[-1] + 1))` を作ると、キーが `"0"` と `"1000000000"` の
    2 件だけでも 10 億要素を確保してメモリ不足で落ちる（PR#38 レビュー指摘）。
    診断目的なので、最初の数個が分かれば十分。
    """
    missing: list[int] = []
    previous: int | None = None
    for value in indices:
        if previous is not None and value > previous + 1:
            for candidate in range(previous + 1, min(value, previous + 1 + (limit - len(missing)))):
                missing.append(candidate)
            if len(missing) >= limit:
                break
        previous = value
    return missing


def _validated_numeric_keys(mapping: Any, *, context: str, tags_path: Path) -> list[str]:
    """インデックス写像の連続性を検証し、数値キーを昇順で返す（REQ-A2）。

    欠け・重複・非連続は「タグとスコアの対応が黙ってずれる」ため、詰めて読まずに
    例外へ倒す（PixAI v1 のローダと同じ振る舞い）。
    """
    if not isinstance(mapping, dict):
        raise ValueError(
            f"load_selected_tags[{context}]: expected an object, got "
            f"{type(mapping).__name__} in {tags_path}"
        )
    numeric = _numeric_keys_sorted(mapping)
    duplicates = sorted({
        index for key in getattr(mapping, "duplicate_keys", ())
        if (index := _as_index_key(key)) is not None
    })
    indices = [int(key) for key in numeric]
    if duplicates or indices != list(range(len(indices))):
        problems: list[str] = []
        if duplicates:
            problems.append(f"duplicate indices {duplicates}")
        if indices:
            missing = _first_missing_indices(indices)
            if missing:
                problems.append(f"missing indices {missing}")
        detail = "; ".join(problems) or f"non-contiguous indices {indices}"
        raise ValueError(f"load_selected_tags[{context}]: {detail} in {tags_path}")
    return numeric


def _numeric_keys_sorted(raw: dict[str, Any]) -> list[str]:
    """Keys that are integer strings, in numeric order. Non-numeric keys (a stray
    version/comment field in the JSON) are logged and skipped instead of raising."""
    numeric: list[str] = []
    for k in raw:
        try:
            int(k)
        except (TypeError, ValueError):
            log_dbg(f"load_selected_tags: ignoring non-numeric mapping key {k!r}")
            continue
        numeric.append(k)
    return sorted(numeric, key=int)


def _load_selected_tags_idx_json(tags_path: Path) -> list[TagMeta]:
    """Index -> tag/category mapping JSON. Handles the shapes seen across cl_tagger:

    * v1 tag_mapping.json:  {"<idx>": {"tag": "...", "category": "General"}}
    * v2 model_vocabulary.json (provisional - gated, not yet verified):
        {"idx_to_tag": {"<idx>": "tag"}, "tag_to_category": {"tag": "General"},
         [optional] "idx_to_category": {"<idx>": "General"}}
    * flat list:  [{"tag"/"name": "...", "category": "..."}, ...]  (order == index)
    """
    raw: Any = _load_index_json(tags_path)
    labels: list[TagMeta] = []

    if isinstance(raw, dict) and "idx_to_tag" in raw:
        idx_to_tag: dict[str, Any] = raw.get("idx_to_tag", {}) or {}
        tag_to_category: dict[str, Any] = raw.get("tag_to_category", {}) or {}
        idx_to_category: dict[str, Any] = raw.get("idx_to_category", {}) or {}
        for idx in _validated_numeric_keys(idx_to_tag, context="idx_json/v2", tags_path=tags_path):
            tag_name = str(idx_to_tag[idx])
            cat_str = str(idx_to_category.get(idx, tag_to_category.get(tag_name, "")))
            category = _resolve_category_keep_row(cat_str, context="idx_json/v2")
            labels.append(TagMeta(name=tag_name, category=category, count=None, ips=()))
        return labels

    if isinstance(raw, dict) and "tags" in raw and isinstance(raw["tags"], list):
        raw = raw["tags"]

    if isinstance(raw, list):
        for entry in raw:
            entry = entry if isinstance(entry, dict) else {}
            name = str(entry.get("tag", entry.get("name", "")))
            category = _resolve_category_keep_row(str(entry.get("category", "")), context="idx_json/list")
            labels.append(TagMeta(name=name, category=category, count=None, ips=()))
        return labels

    # v1 shape: {"<idx>": {"tag": ..., "category": ...}}
    for idx in _validated_numeric_keys(raw, context="idx_json", tags_path=tags_path):
        entry = raw[idx] if isinstance(raw[idx], dict) else {}
        category = _resolve_category_keep_row(str(entry.get("category", "")), context="idx_json")
        labels.append(TagMeta(name=str(entry.get("tag", "")), category=category, count=None, ips=()))
    return labels


def _load_pixai_v1_tags_json(tags_path: Path) -> list[TagMeta]:
    """PixAI Tagger v1.0 config.json: ordered `tags` plus category/count pairs in
    `tags_split`. Keeping this as a dedicated format avoids interpreting the model's
    architecture config as a generic index map.
    """
    with tags_path.open(encoding="utf-8") as fp:
        raw: Any = json.load(fp)

    if not isinstance(raw, dict) or not isinstance(raw.get("tags"), list) or not isinstance(raw.get("tags_split"), list):
        raise ValueError(f"Invalid PixAI v1.0 tag metadata: {tags_path}")

    tags: list[Any] = raw["tags"]
    splits: list[Any] = raw["tags_split"]
    labels: list[TagMeta] = []
    offset = 0
    for split in splits:
        if (not isinstance(split, list) or len(split) != 2 or
                not isinstance(split[0], str) or isinstance(split[1], bool) or
                not isinstance(split[1], int) or split[1] < 0):
            raise ValueError(f"Invalid PixAI v1.0 category split in {tags_path}: {split!r}")
        category_name, count = split
        end = offset + count
        if end > len(tags):
            raise ValueError(f"PixAI v1.0 tag split exceeds tag list in {tags_path}")
        category = _resolve_category_keep_row(category_name, context="pixai_v1_config")
        labels.extend(TagMeta(name=str(name), category=category) for name in tags[offset:end])
        offset = end

    if offset != len(tags):
        raise ValueError(f"PixAI v1.0 tag split covers {offset} of {len(tags)} tags in {tags_path}")
    return labels

def _load_selected_tags_camie_metadata_json(tags_path: Path) -> list[TagMeta]:
    """camie-tagger-v2: camie-tagger-v2-metadata.json -> dataset_info.tag_mapping.{idx_to_tag,tag_to_category}."""
    raw: dict[str, Any] = _load_index_json(tags_path)
    tag_mapping = config_mapping(raw, "dataset_info", "tag_mapping")
    idx_to_tag: dict[str, str] = tag_mapping.get("idx_to_tag", {})
    tag_to_category: dict[str, str] = tag_mapping.get("tag_to_category", {})
    labels: list[TagMeta] = []
    for idx in _validated_numeric_keys(idx_to_tag, context="camie_metadata_json", tags_path=tags_path):
        tag_name = idx_to_tag[idx]
        category = _resolve_category_keep_row(str(tag_to_category.get(tag_name, "")), context="camie_metadata_json")
        labels.append(TagMeta(name=tag_name, category=category, count=None, ips=()))
    return labels

_TAGS_CSV_LOADERS: dict[str, Callable[[Path], list[TagMeta]]] = {
    "pixai6col": _load_selected_tags_pixai6col,
    "simple3col": _load_selected_tags_simple3col,
    "wd4col": _load_selected_tags_wd4col,
    "idx_json": _load_selected_tags_idx_json,
    "pixai_v1_config": _load_pixai_v1_tags_json,
    "camie_metadata_json": _load_selected_tags_camie_metadata_json,
}

# CSV 形式のタグファイルが持つ列数。DL 側（workers）の「取得済みファイルが完全か」の
# 判定に使う（REQ-E3）。ローダーと同じ表をここに置き、列数を二重管理しない。
# 列数が変わるとタグとスコアの対応も変わるので、形式を足すときは両方を確認すること。
TAGS_CSV_COLUMN_COUNTS: dict[str, int] = {
    "pixai6col": 6,
    "simple3col": 3,
    "wd4col": 4,
}

def load_selected_tags(tags_csv: str | Path, csv_format: TagsCsvFormat = "pixai6col") -> list[TagMeta]:
    tags_path = Path(tags_csv)
    if not tags_path.is_file():
        log_dbg(_get_string("TaggerCore", "Tag_CSV_File_Not_Found", tags_csv=str(tags_csv)))
        raise FileNotFoundError(_get_string("TaggerCore", "Tag_CSV_File_Not_Found", tags_csv=str(tags_csv)))
    loader = _TAGS_CSV_LOADERS.get(csv_format)
    if loader is None:
        # REQ-A3(a): 未知の csv_format を PixAI 6列として黙って読むと、別形式の
        # ファイルでタグとスコアの対応がずれる。fallback せず失敗させる。
        log_dbg(f"load_selected_tags: unknown csv_format {csv_format!r} for {tags_path}")
        raise ValueError(f"Unsupported tags csv_format: {csv_format!r}")
    return loader(tags_path)

def discover_labels_csv(model_dir: Path, tags_csv: str | Path | None) -> Path | None:
    if tags_csv:
        candidate = Path(tags_csv)
        return candidate if candidate.exists() else None
    search_dir = model_dir
    candidates: list[Path] = []
    default_names = ("selected_tags.csv", "selected_tags_v3.csv", "selected_tags_v3c.csv")
    for name in default_names:
        candidate = search_dir / name
        if candidate.is_file() and candidate not in candidates:
             candidates.append(candidate)
    for extra in sorted(search_dir.glob("selected_tags*.csv")):
        if extra not in candidates:
            candidates.append(extra)
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    return None

def _sigmoid(x: NDArray[np.float_]) -> NDArray[np.float_]:
    return 1 / (1 + np.exp(-x))

def _normalize_np_chw(x: NDArray[np.float32], mean: NDArray[np.float_], std: NDArray[np.float_]) -> NDArray[np.float32]:
    x = x.astype(np.float32, copy=False)
    for c in range(3):
        x[c] = (x[c] - mean[c]) / std[c]
    return x


def resampling_filter(name: str, default: str = "lanczos") -> "Image.Resampling":
    """設定値のリサンプリング方式名を PIL のフィルタへ変換する。

    未知の名前は `default` に倒す（従来どおり黙って LANCZOS / BILINEAR で動く）。
    タガーの `inference.resampling` と Florence の preprocessor_config.json の
    `resample` が同じ表を使うように、変換をここへ一本化する。
    """
    filters = {
        "nearest": Image.Resampling.NEAREST,
        "bilinear": Image.Resampling.BILINEAR,
        "bicubic": Image.Resampling.BICUBIC,
        "lanczos": Image.Resampling.LANCZOS,
        "box": Image.Resampling.BOX,
        "hamming": Image.Resampling.HAMMING,
    }
    key = str(name).strip().lower()
    if key in filters:
        return filters[key]
    return filters.get(str(default).strip().lower(), Image.Resampling.LANCZOS)


def flatten_alpha_to_rgb(image: "Image.Image", background_rgb: tuple[int, int, int]) -> "Image.Image":
    """透過を指定色で平坦化して RGB 画像を返す（REQ-A9）。

    EXIF Orientation の適用は呼び出し側の責務（読み込み時 or 前処理時）。
    alpha を持たない画像は従来どおり `convert("RGB")` だけを行う。
    """
    has_alpha = "A" in image.getbands() or "transparency" in image.info
    if not has_alpha:
        return image.convert("RGB")
    rgba = image.convert("RGBA")
    background = Image.new("RGBA", rgba.size, (*background_rgb, 255))
    background.alpha_composite(rgba)
    return background.convert("RGB")

def make_cpu_session_options(intra_op_num_threads: int):
    """Return an ort.SessionOptions that caps intra-op parallelism, or None.

    Driven by config.ini [Behavior] onnx_threads: 0 (the default) returns None, i.e.
    ONNX Runtime keeps its own default of one thread per physical core - byte-for-byte
    the same as before this option existed. A positive N caps intra_op_num_threads at
    N so a large batch does not pin every core (issue: "20k tagging makes the machine
    unusable"). Shared by the tagger and the Florence-2 captioner sessions.
    """
    try:
        n = int(intra_op_num_threads)
    except (TypeError, ValueError):
        return None
    if n <= 0 or ort is None:
        return None
    so = ort.SessionOptions()
    so.intra_op_num_threads = n
    return so


@dataclass(frozen=True)
class InferenceConfig:
    """
    Per-model preprocessing/postprocessing description (design.md 6.1〜6.5節, 7章).
    Defaults match the original hardcoded PixAI OnnxTagger behavior exactly so that
    OnnxTagger(model_path, tags_csv) with no inference_config is byte-for-byte
    unchanged from before this class existed (NFR-3 regression guarantee).
    """
    input_size: int = 448
    layout: str = "nchw"                 # "nchw" | "nhwc"
    channel_order: str = "rgb"           # "rgb" | "bgr"
    rescale_to_unit: bool = True         # divide by 255 before normalizing
    pad_color_rgb: tuple[int, int, int] = (0, 0, 0)
    normalize_mean: tuple[float, float, float] | None = (0.485, 0.456, 0.406)
    normalize_std: tuple[float, float, float] | None = (0.229, 0.224, 0.225)
    extra_inputs: tuple[str, ...] = ()   # e.g. ("padding_mask",)
    output_name_hint: str | None = None
    output_activation: str = "sigmoid"   # "sigmoid" | "none" (already applied in-graph)
    tags_csv_format: TagsCsvFormat = "pixai6col"
    resampling: str = "lanczos"       # "nearest" | "bilinear" | "bicubic" | "lanczos"
    alpha_background_rgb: tuple[int, int, int] | None = DEFAULT_ALPHA_BACKGROUND_RGB
    # 設定構築時に検出した非対応理由（None は対応）。理由がある設定値は安全な既定値へ
    # 置き換えて保持する。タガー構築時にタガー属性へ複写され、正本はタガー属性。
    unsupported_reason: str | None = None

# --- ONNX パイプラインの自動値表と算出式 -----------------------------------
# バッチ表は provider 分類×入力サイズ帯（512px以下／513px以上）。
# ワーカー表は provider 分類ごと。初期値は計測で確定するまでの値であり、
# 未計測セルは初期値のまま使う（計測スクリプトが確定値をここへ書き戻す）。
AUTO_BATCH_TABLE: dict[str, dict[str, int]] = {
    "gpu": {"small": 16, "large": 4},
    "cpu": {"small": 4, "large": 4},
}
AUTO_WORKER_TABLE: dict[str, int] = {"gpu": 4, "cpu": 2}
AUTO_BATCH_GRID = (1, 2, 4, 8, 16)
AUTO_WORKER_GRID = (1, 2, 4)
_AUTO_BATCH_MAX = 64
_AUTO_WORKER_MAX = 16
_BYTES_PER_BATCH_BUDGET = 48 * 1024 * 1024


def _snap_down_to_grid(value: int, grid: Sequence[int]) -> int:
    candidates = [g for g in grid if g <= value]
    return max(candidates) if candidates else int(grid[0])


def _tensor_bytes_estimate(input_size: int) -> int:
    """入力テンソル1枚のバイト数（float32、nhwc でも同じ）。"""
    return 3 * int(input_size) * int(input_size) * 4


def _formula_batch(provider_class: str, input_size: int) -> int:
    per_item = _tensor_bytes_estimate(input_size)
    cuda_batch = min(16, max(1, _BYTES_PER_BATCH_BUDGET // per_item)) if per_item > 0 else 16
    if provider_class == "gpu":
        return cuda_batch
    return min(4, cuda_batch)


def auto_batch_value(provider_class: str, input_size: int) -> int:
    """表の値と式の値の小さい方を、計測格子 {1,2,4,8,16} へ切り下げる。"""
    band = "small" if int(input_size) <= 512 else "large"
    table_value = AUTO_BATCH_TABLE[provider_class][band]
    return _snap_down_to_grid(min(table_value, _formula_batch(provider_class, int(input_size))), AUTO_BATCH_GRID)


def _formula_workers(provider_class: str, logical_cores: int, onnx_threads: int) -> int:
    cores = max(1, int(logical_cores or 1))
    if provider_class == "gpu":
        return min(4, max(1, cores - 1))
    if onnx_threads and int(onnx_threads) > 0:
        return min(2, max(1, cores - int(onnx_threads)))
    return 2 if cores >= 8 else 1


def auto_workers_value(provider_class: str, logical_cores: int | None = None, onnx_threads: int = 0) -> int:
    """表の値と式の値の小さい方を、計測格子 {1,2,4} へ切り下げる。"""
    cores = logical_cores if logical_cores is not None else (os.cpu_count() or 1)
    return _snap_down_to_grid(
        min(AUTO_WORKER_TABLE[provider_class], _formula_workers(provider_class, cores, onnx_threads)),
        AUTO_WORKER_GRID,
    )


def _normalize_onnx_threads(value) -> int:
    """ONNX_THREADS を共通正規化関数に通す（文字列・小数・bool・負値は自動=0）。"""
    return normalize_hidden_onnx_value(value, os.cpu_count() or 32)


def resolve_batch_workers(
    *,
    provider_class: str,
    input_size: int,
    batch_setting,
    workers_setting,
    onnx_threads: int = 0,
    logical_cores: int | None = None,
) -> tuple[int, int]:
    """隠し設定（0=自動）と自動値から実効バッチ／実効ワーカー数を決める。"""
    batch = normalize_hidden_onnx_value(batch_setting, _AUTO_BATCH_MAX) or auto_batch_value(provider_class, input_size)
    workers = normalize_hidden_onnx_value(workers_setting, _AUTO_WORKER_MAX) or auto_workers_value(provider_class, logical_cores, onnx_threads)
    return batch, workers


@dataclass
class PreparedItem:
    """前処理ワーカーが1枚分について返す結果（エラー時は種別付きで返す）。"""
    tensor: Any = None
    extra_inputs: dict[str, Any] = field(default_factory=dict)
    nbytes: int = 0
    error_kind: str | None = None  # "load"（読込失敗）/ "inference"（推論失敗）
    error: BaseException | None = None
    load_s: float = 0.0
    preprocess_s: float = 0.0


class OnnxTagger:
    # Kept as class constants (matching InferenceConfig's own defaults) purely so any
    # external code that still references OnnxTagger.INPUT_SIZE etc. keeps working.
    INPUT_SIZE = 448
    MODEL_MEAN: NDArray[np.float_] = np.array([0.485, 0.456, 0.406])
    MODEL_STD: NDArray[np.float_] = np.array([0.229, 0.224, 0.225])
    input_name: str
    output_name: str
    tags: list[TagMeta]
    tag_meta_lookup: dict[str, TagMeta]
    # REQ-1.2: 後処理をベクトル化するためのカテゴリ ID 列（TagMeta.category の int 配列）。
    # self.tags は tag_meta_lookup 等の既存参照のために残す。タグ名の配列は作らない
    # （並べ替えで同点が出た行だけタグ名を引けば足りるため。NFR-4）。
    _tag_category_ids: NDArray[np.intp]
    _category_slots: int
    session: ort.InferenceSession
    # パイプライン用の保持属性。effective_provider は実効 provider の先頭値、
    # input_batch_dim は主入力の固定バッチ次元（動的なら None）、
    # unsupported_reason は非対応理由（対応時は None）。
    effective_provider: str
    session_providers: list[str]
    input_batch_dim: int | None
    unsupported_reason: str | None
    get_string: GetString
    inference_config: InferenceConfig

    def __init__(
        self,
        model_path: Path,
        tags_csv: Path | None = None,
        get_string: GetString | None = None,
        inference_config: InferenceConfig | None = None,
        intra_op_num_threads: int = 0,
        onnx_device: str = "cpu",
    ):
        self.get_string = get_string if get_string else _get_string
        self.inference_config = inference_config if inference_config is not None else InferenceConfig()
        self.unsupported_reason: str | None = self.inference_config.unsupported_reason
        self.input_batch_dim: int | None = None
        self.effective_provider: str = ""
        self.session_providers: list[str] = []
        self._has_unconfigured_session_inputs: bool = False

        if not model_path.is_file():
            log_dbg(self.get_string("TaggerCore", "Model_File_Not_Found", model_path=str(model_path)))
            raise FileNotFoundError(self.get_string("TaggerCore", "Model_File_Not_Found", model_path=str(model_path)))
        if ort is None:
            log_dbg(self.get_string("TaggerCore", "Onnxruntime_Not_Installed"))
            raise ImportError(self.get_string("TaggerCore", "Onnxruntime_Not_Installed"))
        log_dbg(self.get_string("TaggerCore", "Info_ONNX_Session_Creation_Start", model_path=model_path.name))
        sess_options = make_cpu_session_options(intra_op_num_threads)
        if sess_options is not None:
            log_dbg(f"OnnxTagger: intra_op_num_threads capped at {sess_options.intra_op_num_threads} ([Behavior] onnx_threads)")
        self.session = make_session(model_path, sess_options=sess_options,
                                    prefer=onnx_device, label="OnnxTagger")
        log_dbg(self.get_string("TaggerCore", "Info_ONNX_Session_Created"))
        try:
            self.session_providers = list(self.session.get_providers() or [])
        except Exception:
            self.session_providers = []
        self.effective_provider = self.session_providers[0] if self.session_providers else ""
        # セッション形状等の非対応判定（例外にせず理由だけ保持する）。
        _session_reason = self._detect_pipeline_shape(list(self.session.get_inputs() or []))
        if self.unsupported_reason is None:
            self.unsupported_reason = _session_reason
        model_dir = model_path.parent
        tags_path = discover_labels_csv(model_dir, tags_csv)
        if not tags_path or not tags_path.is_file():
            log_dbg(self.get_string("TaggerCore", "Tag_CSV_File_Not_Found_Check_Dir", model_dir=str(model_dir)))
            raise FileNotFoundError(self.get_string("TaggerCore", "Tag_CSV_File_Not_Found_Check_Dir", model_dir=str(model_dir)))
        self.tags = load_selected_tags(tags_path, self.inference_config.tags_csv_format)
        self.tag_meta_lookup = {tag.name: tag for tag in self.tags}
        # REQ-1.2: 後処理のフィルタ・上限判定を NumPy で回すための事前構築。
        self._build_tag_arrays()
        log_dbg(self.get_string("TaggerCore", "Loaded_Tags_Count", count=len(self.tags), tags_path=tags_path.name))

        inputs: list[Any] = list(self.session.get_inputs()) # type: ignore
        self.input_name = inputs[0].name if inputs else ""

        outputs: list[Any] = list(self.session.get_outputs()) # type: ignore
        output_names: list[str] = [output.name for output in outputs]

        if self.inference_config.output_name_hint and self.inference_config.output_name_hint in output_names:
            self.output_name = self.inference_config.output_name_hint
        elif len(output_names) == 1:
            # A single-output classifier is unambiguous: use it even when the config's
            # output_name hint is absent or stale (e.g. a community re-export that renamed
            # the tensor). Models with several outputs still require an accurate hint.
            self.output_name = output_names[0]
        else:
            preferred_order = ("prediction", "logits")
            for name in preferred_order:
                if name in output_names:
                    self.output_name = name
                    break
            else:
                # 出力を特定できないモデルは例外にせずパイプライン非対応として保持する
                # （理由の優先順位は設定構築＞セッション形状＞出力列数の順）。
                log_dbg(self.get_string("TaggerCore", "ONNX_Prediction_Tensor_NotFound", output_names=str(output_names)))
                self.output_name = ""
                if self.unsupported_reason is None:
                    self.unsupported_reason = "出力テンソルを特定できません"
        if self.output_name and self.unsupported_reason is None:
            _out_meta = next((o for o in outputs if o.name == self.output_name), None)
            _oshape = list(getattr(_out_meta, "shape", []) or []) if _out_meta is not None else []
            if _oshape and len(_oshape) != 2:
                self.unsupported_reason = "出力テンソルの次元が2次元ではありません"
            elif (
                len(_oshape) == 2
                and isinstance(_oshape[1], int) and not isinstance(_oshape[1], bool)
                and 0 < _oshape[1] < len(self.tags)
            ):
                self.unsupported_reason = "出力列数がタグ数より少ないです"
            elif self._output_dtype_reason(_out_meta):
                self.unsupported_reason = self._output_dtype_reason(_out_meta)

    def prepare_batch_from_rgb_np(self, images: Sequence[NDArray[np.uint8]]) -> tuple[NDArray[np.float32], dict[str, NDArray[Any]]]:
        cfg = self.inference_config
        target_size = cfg.input_size
        preprocessed_images: list[NDArray[np.float32]] = []
        padding_masks: list[NDArray[np.bool_]] = []
        needs_padding_mask = "padding_mask" in cfg.extra_inputs
        resampling = resampling_filter(cfg.resampling)

        for img_array in images:
            image_pil = Image.fromarray(img_array)
            w, h = image_pil.size
            ratio = min(target_size / w, target_size / h)
            # REQ-A6: int() 切り捨てだと極端なアスペクト比（長辺の 1/448 未満）で
            # 短辺が 0 になり PIL が例外を出す。VLM 側と同じ round()＋最小1で揃える。
            new_w = max(1, round(w * ratio))
            new_h = max(1, round(h * ratio))
            resized_image = image_pil.resize((new_w, new_h), resampling)
            canvas = Image.new("RGB", (target_size, target_size), cfg.pad_color_rgb)
            x_offset = (target_size - new_w) // 2
            y_offset = (target_size - new_h) // 2
            canvas.paste(resized_image, (x_offset, y_offset))

            if needs_padding_mask:
                mask = np.ones((target_size, target_size), dtype=np.bool_)
                mask[y_offset:y_offset + new_h, x_offset:x_offset + new_w] = False
                padding_masks.append(mask)

            img_np = np.asarray(canvas, dtype=np.float32)
            if cfg.channel_order == "bgr":
                img_np = img_np[:, :, ::-1]
            if cfg.rescale_to_unit:
                img_np = img_np / 255.0

            if cfg.layout == "nhwc":
                normalized = img_np
                if cfg.normalize_mean is not None and cfg.normalize_std is not None:
                    mean = np.asarray(cfg.normalize_mean, dtype=np.float32)
                    std = np.asarray(cfg.normalize_std, dtype=np.float32)
                    normalized = (normalized - mean) / std
                normalized = normalized.astype(np.float32, copy=False)
            else:
                img_chw = img_np.transpose((2, 0, 1))
                if cfg.normalize_mean is not None and cfg.normalize_std is not None:
                    mean = np.asarray(cfg.normalize_mean, dtype=np.float32)
                    std = np.asarray(cfg.normalize_std, dtype=np.float32)
                    normalized = _normalize_np_chw(img_chw, mean, std)
                else:
                    normalized = img_chw.astype(np.float32, copy=False)
            preprocessed_images.append(normalized)

        extra_input_batches: dict[str, NDArray[Any]] = {}
        if not preprocessed_images:
            empty_shape = (0, target_size, target_size, 3) if cfg.layout == "nhwc" else (0, 3, target_size, target_size)
            batch = np.empty(empty_shape, dtype=np.float32)
        else:
            batch = np.stack(preprocessed_images, axis=0)
        if needs_padding_mask:
            extra_input_batches["padding_mask"] = (
                np.stack(padding_masks, axis=0) if padding_masks else np.empty((0, target_size, target_size), dtype=np.bool_)
            )
        return batch, extra_input_batches

    def infer_batch_prepared(
        self,
        batch: NDArray[np.float32],
        extra_inputs: Mapping[str, NDArray[Any]] | None = None,
        *,
        thresholds: Mapping[TagCategory, float] | None = None,
        max_tags: Mapping[TagCategory, int] | None = None,
    ) -> list[TagResult]:
        if batch.size == 0:
            return []
        input_feed: dict[str, Any] = {self.input_name: batch}
        if extra_inputs:
            input_feed.update(extra_inputs)
        outputs = self.session.run([self.output_name], input_feed) # type: ignore
        output_array = np.asarray(outputs[0], dtype=np.float_)
        if self.inference_config.output_activation == "none":
            scores_batch = output_array
        else:
            scores_batch = _sigmoid(output_array)
        return self._postprocess_scores(scores_batch, thresholds, max_tags)

    def _postprocess_scores(
        self,
        scores_batch,
        thresholds: Mapping[TagCategory, float] | None = None,
        max_tags: Mapping[TagCategory, int] | None = None,
    ) -> list[TagResult]:
        """活性化済みスコア行配列から TagResult 列を作る（後処理の共有部）。"""
        cat_thresholds: Mapping[TagCategory, float] = thresholds if thresholds is not None else {}
        cat_limits: Mapping[TagCategory, int] = max_tags if max_tags is not None else {}

        if not self.tags:
            return [TagResult() for _ in scores_batch]
        hard_cap = (sum(cat_limits.values()) if cat_limits
                    else DEFAULT_TAG_OUTPUT_CAP)
        score_floor = 1e-4
        # REQ-1.3: 閾値は呼び出しごとに変わる引数なので、行ループの外で 1 回だけ
        # カテゴリ ID → 実効閾値のベクトルに落とす。
        threshold_by_category = self._threshold_vector(cat_thresholds)
        limit_by_category = self._limit_vector(cat_limits)
        return [
            TagResult(tags=self._predictions_for_row(
                scores,
                threshold_by_category,
                limit_by_category,
                hard_cap,
                score_floor,
            ))
            for scores in scores_batch
        ]

    def _build_tag_arrays(self) -> None:
        """タグメタデータから後処理用の NumPy 配列を構築する（REQ-1.2）。

        `self.tags` を読み終えた直後に 1 回だけ呼ぶ。13k〜31k 要素の int 配列 1 本だけで、
        タグ数に比例する追加コストは最小限に留める（NFR-4。タグ名の配列は作らない）。
        テストなどで `__init__` を通さずにタグを組み立てる場合も、これを呼べば揃う。
        """
        self._tag_category_ids = np.fromiter(
            (int(tag.category) for tag in self.tags), dtype=np.intp, count=len(self.tags)
        )
        # カテゴリ ID → 閾値／上限の配列長。全メンバーぶんを確保し、未知の ID が
        # 混ざっていても（あり得ないが）インデックスがずれないよう最大値まで広げる。
        max_category_id = int(self._tag_category_ids.max()) + 1 if self.tags else 0
        self._category_slots = max(len(TagCategory), max_category_id)

    def _threshold_vector(self, thresholds: Mapping[TagCategory, float]) -> NDArray[np.float64]:
        """カテゴリ ID → その呼び出しでの実効閾値（float64）を作る。

        フォールバック規則は改修前の `cat_thresholds.get(category,
        cat_thresholds.get(GENERAL, 0.0))` と同一: 指定の無いカテゴリは GENERAL の
        閾値、GENERAL も無ければ 0.0。dtype を float64 にするのは比較の等価性のためで、
        float32 に落とすと Python float の閾値と約 1e-8 ずれ、閾値近傍で採否が反転し得る。
        """
        general = float(thresholds.get(TagCategory.GENERAL, 0.0))
        vector = np.full(self._category_slots, general, dtype=np.float64)
        for category_key, value in thresholds.items():
            slot = _category_slot(category_key)
            if slot is not None and 0 <= slot < vector.size:
                # 改修前は辞書引きで「使われないキー」を無視していたので、範囲外・
                # 解釈できないキーも無視して同じ結果にする。
                vector[slot] = float(value)
        return vector

    def _limit_vector(self, limits: Mapping[TagCategory, int]) -> NDArray[np.float64]:
        """カテゴリ ID → カテゴリ別上限を作る（NaN = 上限なし）。

        改修前は `cat_limits.get(category)` が None のカテゴリを無制限として扱っていた。
        判定を `current >= limit` の 1 比較に統一できるよう、無制限は NaN で表す
        （NaN との比較は常に False になるので「上限に達していない」＝無制限になる）。
        """
        vector = np.full(self._category_slots, np.nan, dtype=np.float64)
        for category_key, value in limits.items():
            slot = _category_slot(category_key)
            if slot is not None and 0 <= slot < vector.size:
                vector[slot] = float(value)
        return vector

    def _predictions_for_row(
        self,
        scores: NDArray[np.float_],
        threshold_by_category: NDArray[np.float64],
        limit_by_category: NDArray[np.float64],
        hard_cap: int,
        score_floor: float,
    ) -> list[TagPrediction]:
        """1 画像ぶんのスコア行から採用タグを選ぶ（REQ-1.3〜1.5, REQ-1.9）。

        改修前（9e21884 の `infer_batch_prepared` 後段）と同一のセマンティクスを保つ:

        - スコア床・カテゴリ別閾値とも「未満が棄却」（ちょうどは残る）。
        - 並びはスコア降順 → タグ名昇順 → 元のタグ順（安定）。
        - カテゴリ別上限に達したものは飛ばしつつ全体上限 hard_cap で打ち切る。
        - zip と同じく min(len(tags), len(scores)) で打ち切る。

        走査と棄却だけを NumPy で行い、TagPrediction の生成は採用された分に限る。
        """
        count = min(self._tag_category_ids.size, int(scores.size))
        if count == 0 or hard_cap <= 0:
            return []
        row = scores[:count]
        category_ids = self._tag_category_ids[:count]

        # NaN は「床未満」「閾値未満」のどちらも False になるため改修前は通過していた。
        # 通過させる点までは再現できるが、NaN を含むキーの並びは Python の sorted() と
        # NumPy で一致しない（§6 U-1 / REQ-1.10 の判断対象）。勝手にどちらかへ倒さず、
        # NaN を含む行だけ改修前の実装そのものへ委譲して挙動を固定する。
        if np.isnan(row).any():
            return self._predictions_for_row_reference(
                row, threshold_by_category, limit_by_category, hard_cap, score_floor
            )

        keep = ~((row < score_floor) | (row < threshold_by_category[category_ids]))
        candidate_index = np.flatnonzero(keep)
        if candidate_index.size == 0:
            return []
        candidate_scores = row[candidate_index]
        full_index, full_scores = candidate_index, candidate_scores

        # 全体上限まで届く見込みがあるときは、先頭部分（真の並びの接頭辞）だけを確定
        # させる。同点が多いモデルでは候補が数千件になるが、必要なのは先頭 hard_cap 件
        # だけなので、これで並べ替えの対象を減らせる（§1.3 の計測に基づく）。
        # 接頭辞が埋め切れなかった場合は全候補でやり直すので、結果は常に同じになる。
        truncated = candidate_index.size > max(hard_cap * 4, 256)
        if truncated:
            top = np.argpartition(-candidate_scores, hard_cap - 1)[:hard_cap]
            # 境界と同点の候補はどちらが先か決まらないので全部含める。こうすると
            # 選んだ集合は必ず「真の並びの接頭辞」になる（外側はすべてスコアが低い）。
            boundary = float(candidate_scores[top].min())
            prefix_mask = candidate_scores >= boundary
            candidate_index, candidate_scores = self._sort_candidates(
                candidate_index[prefix_mask], candidate_scores[prefix_mask]
            )
        else:
            candidate_index, candidate_scores = self._sort_candidates(candidate_index, candidate_scores)

        taken = self._take_within_caps(
            candidate_index, candidate_scores, category_ids, limit_by_category, hard_cap
        )
        if not truncated or len(taken) >= hard_cap:
            return taken

        # 上限を埋め切れなかった（上限に達していないカテゴリの候補が接頭辞の外にあった）
        # → 全候補でやり直す。ここに来るのはカテゴリ別上限が厳しく効いている行だけ。
        full_index, full_scores = self._sort_candidates(full_index, full_scores)
        return self._take_within_caps(
            full_index, full_scores, category_ids, limit_by_category, hard_cap
        )

    def _sort_candidates(
        self,
        candidate_index: NDArray[np.intp],
        candidate_scores: NDArray[np.float_],
    ) -> tuple[NDArray[np.intp], NDArray[np.float_]]:
        """候補を「スコア降順 → タグ名昇順 → 元のタグ順」に並べる（REQ-1.4）。"""
        # スコア降順。同点は kind="stable" で元のタグ順が保たれる。
        order = np.argsort(-candidate_scores, kind="stable")
        candidate_index = candidate_index[order]
        candidate_scores = candidate_scores[order]
        if candidate_scores.size > 1 and np.any(candidate_scores[1:] == candidate_scores[:-1]):
            # 同点があるときだけタグ名昇順を足す（同点が無ければ argsort で確定）。
            # 第 3 キーの candidate_index が一意なので並びは完全に決まる。
            names = np.array([self.tags[int(tag_index)].name for tag_index in candidate_index])
            tie_order = np.lexsort((candidate_index, names, -candidate_scores))
            candidate_index = candidate_index[tie_order]
            candidate_scores = candidate_scores[tie_order]
        return candidate_index, candidate_scores

    def _take_within_caps(
        self,
        candidate_index: NDArray[np.intp],
        candidate_scores: NDArray[np.float_],
        category_ids: NDArray[np.intp],
        limit_by_category: NDArray[np.float64],
        hard_cap: int,
    ) -> list[TagPrediction]:
        """並び順に走査し、カテゴリ別上限を飛ばしつつ全体上限で打ち切る（§1.1-6）。"""
        taken: list[TagPrediction] = []
        per_category: dict[int, int] = {}
        for position in range(candidate_index.size):
            if len(taken) >= hard_cap:
                break
            tag_index = int(candidate_index[position])
            category_id = int(category_ids[tag_index])
            used = per_category.get(category_id, 0)
            # 無制限は NaN なので比較は False になり、上限判定が効かない。
            if used >= limit_by_category[category_id]:
                continue
            per_category[category_id] = used + 1
            taken.append(TagPrediction(
                name=self.tags[tag_index].name,
                score=float(candidate_scores[position]),
                category=TagCategory(category_id),
            ))
        return taken

    def _predictions_for_row_reference(
        self,
        scores: NDArray[np.float_],
        threshold_by_category: NDArray[np.float64],
        limit_by_category: NDArray[np.float64],
        hard_cap: int,
        score_floor: float,
    ) -> list[TagPrediction]:
        """改修前（9e21884）の後処理そのもの。NaN を含む行のためだけに残す。

        `sorted()` は NaN キーに対して「比較が常に False」という定義外の並びを作る。
        その並びは NumPy のソートと一致しないため、NaN を含む行ではこの実装へ委譲し、
        改修前後で観測可能な出力が変わる余地を残さない（REQ-1.10）。
        """
        raw_predictions: list[TagPrediction] = []
        for tag_meta, score in zip(self.tags, scores):
            if score < score_floor:
                continue
            category = TagCategory(tag_meta.category)
            if float(score) < threshold_by_category[int(category)]:
                continue
            raw_predictions.append(TagPrediction(
                name=tag_meta.name,
                score=float(score),
                category=category
            ))
        ordered = sorted(raw_predictions, key=lambda pred: (-pred.score, pred.name))
        taken: list[TagPrediction] = []
        per_category: dict[TagCategory, int] = {}
        for prediction in ordered:
            if len(taken) >= hard_cap:
                break
            category = prediction.category
            current = per_category.get(category, 0)
            if current >= limit_by_category[int(category)]:
                continue
            per_category[category] = current + 1
            taken.append(prediction)
        return taken

    def infer_batch(self, images: Sequence[Image.Image], *, thresholds: Mapping[TagCategory, float] | None = None, max_tags: Mapping[TagCategory, int] | None = None) -> list[TagResult]:
        rgb_arrays: list[NDArray[np.uint8]] = []
        background_rgb = self.inference_config.alpha_background_rgb
        for image in images:
            # REQ-A9: 既定は白背景。マニフェストが明示的に null を書いた場合だけ
            # 従来の「alpha を捨てる」変換に倒す。
            if background_rgb is None:
                image = image.convert("RGB")
            else:
                image = flatten_alpha_to_rgb(image, background_rgb)
            rgb_arrays.append(np.asarray(image, dtype=np.uint8))
        batch, extra_inputs = self.prepare_batch_from_rgb_np(rgb_arrays)
        return self.infer_batch_prepared(batch, extra_inputs, thresholds=thresholds, max_tags=max_tags)

    def _output_dtype_reason(self, out_meta) -> str | None:
        """選択出力の dtype が確定していて許容集合外の場合に理由を返す。

        許容するのは float32（tensor(float)）・float16・double・整数・bool。
        メタデータで確定しない場合（属性なし・空文字）は判定しない。
        """
        dtype = getattr(out_meta, "dtype", None) or getattr(out_meta, "type", None)
        if not dtype or not isinstance(dtype, str):
            return None
        name = dtype.strip()
        if name.startswith("tensor(") and name.endswith(")"):
            name = name[len("tensor("):-1]
        allowed = {"float", "float16", "double", "bool"}
        if name in allowed or name.startswith("int") or name.startswith("uint"):
            return None
        return "選択出力の型が推論結果として許容できません"

    def _detect_pipeline_shape(self, inputs) -> str | None:
        """セッション形状等からパイプライン非対応の理由と固定バッチ次元を決める。

        例外は出さない。理由の優先順位は設定構築＞この判定＞出力列数であり、
        呼び出し側は既に理由がある場合に上書きしない。F は主入力の第0次元の
        固定値（正の int）で、複数あって一致しない場合は非対応とする。
        """
        self.input_batch_dim = None
        self._has_unconfigured_session_inputs = False
        cfg = self.inference_config

        def _fixed(value) -> int | None:
            return value if isinstance(value, int) and not isinstance(value, bool) and value > 0 else None

        if not inputs:
            return "セッション入力がありません"
        main = inputs[0]
        names = [str(getattr(i, "name", "")) for i in inputs]
        generated = list(cfg.extra_inputs) if isinstance(cfg.extra_inputs, (list, tuple)) else []
        # セッション側にだけある生成対象外の入力があるか（後追い非対応化の前提）。
        self._has_unconfigured_session_inputs = any(n not in generated for n in names[1:])

        if str(getattr(main, "name", "")) == "padding_mask":
            return "主入力名が padding_mask です"
        shape = list(getattr(main, "shape", []) or [])
        if len(shape) != 4:
            return "主入力の次元が4次元ではありません"
        if isinstance(cfg.input_size, bool) or not isinstance(cfg.input_size, int) or cfg.input_size <= 0:
            return "inference.input_size が正の整数ではありません"
        if cfg.layout == "nhwc":
            channel_dim, spatial_dims = shape[3], (shape[1], shape[2])
        else:
            channel_dim, spatial_dims = shape[1], (shape[2], shape[3])
        fixed_channel = _fixed(channel_dim)
        if fixed_channel is not None and fixed_channel != 3:
            return "主入力のチャネル次元が固定値で3ではありません"
        for dim in spatial_dims:
            fixed_dim = _fixed(dim)
            if fixed_dim is not None and fixed_dim != cfg.input_size:
                return "主入力の空間次元が固定値で input_size と一致しません"
        dtype = getattr(main, "dtype", None) or getattr(main, "type", None)
        if dtype is not None and dtype != "tensor(float)":
            return "主入力の型が tensor(float) ではありません"

        fixed_batch = _fixed(shape[0])
        if fixed_batch is not None and fixed_batch > 64:
            return "主入力の固定バッチ次元が64を超えています"

        main_name = str(getattr(main, "name", ""))
        for name in generated:
            if name == main_name:
                return "追加入力名が主入力名と一致します"
            if name != "padding_mask":
                return "コードが生成できない追加入力が指定されています"
            if name not in names:
                return "生成する追加入力がセッション入力にありません"
            extra = inputs[names.index(name)]
            eshape = list(getattr(extra, "shape", []) or [])
            extra_fixed = _fixed(eshape[0]) if eshape else None
            if extra_fixed is not None and extra_fixed != fixed_batch:
                return "追加入力のバッチ次元が固定バッチと一致しません"
            if name == "padding_mask":
                edtype = getattr(extra, "dtype", None) or getattr(extra, "type", None)
                if edtype is not None and edtype != "tensor(bool)":
                    return "padding_mask の型が tensor(bool) ではありません"
                if len(eshape) != 3:
                    return "padding_mask の次元が3次元ではありません"
                for dim in eshape[1:]:
                    fixed_dim = _fixed(dim)
                    if fixed_dim is not None and fixed_dim != cfg.input_size:
                        return "padding_mask の形状が input_size と一致しません"

        self.input_batch_dim = fixed_batch
        return None

    def prepare_one(self, image_path) -> PreparedItem:
        """1枚分の読込〜正規化済みテンソルを返す（前処理ワーカー用の純粋な入口）。

        処理順序は現行の直列経路と同一（長パス変換して open → EXIF transpose →
        alpha 合成 → resize → 正規化）で、テンソル本体も現行のバッチ前処理を
        1枚分だけ通すため、直列経路の対応行と一致する。エラーは種別付きで
        値として返し、ログ・会計はコーディネータが行う。
        """
        item = PreparedItem()
        load_start = perf_counter()
        try:
            with Image.open(long_path_str(image_path)) as opened_image:
                image = ImageOps.exif_transpose(opened_image)
                image.load()
                image = image.copy()
        except Exception as e:  # 読込・EXIF の失敗は「画像読込失敗」
            item.load_s = perf_counter() - load_start
            item.error_kind = "load"
            item.error = e
            return item
        item.load_s = perf_counter() - load_start

        preprocess_start = perf_counter()
        try:
            background_rgb = self.inference_config.alpha_background_rgb
            if background_rgb is None:
                rgb_image = image.convert("RGB")
            else:
                rgb_image = flatten_alpha_to_rgb(image, background_rgb)
            rgb_array = np.asarray(rgb_image, dtype=np.uint8)
            batch, extra_inputs = self.prepare_batch_from_rgb_np([rgb_array])
            item.tensor = batch[0]
            item.extra_inputs = {name: values[0] for name, values in extra_inputs.items()}
            item.nbytes = int(item.tensor.nbytes + sum(v.nbytes for v in item.extra_inputs.values()))
        except Exception as e:  # alpha 合成・resize・正規化の失敗は「推論失敗」
            item.error_kind = "inference"
            item.error = e
        item.preprocess_s = perf_counter() - preprocess_start
        return item

    def _stack_prepared(self, prepared_list):
        """準備済みアイテム列をバッチ配列へ束ねる（固定バッチ時は先頭の複製で詰める）。"""
        items = list(prepared_list)
        if not items:
            raise ValueError("prepared list is empty")
        fixed = getattr(self, "input_batch_dim", None)
        if isinstance(fixed, int) and fixed > 0:
            if len(items) > fixed:
                raise ValueError("prepared batch exceeds the fixed batch dimension")
            while len(items) < fixed:
                items.append(items[0])
        batch = np.stack([item.tensor for item in items], axis=0)
        extras: dict[str, Any] = {}
        for name in items[0].extra_inputs:
            extras[name] = np.stack([item.extra_inputs[name] for item in items], axis=0)
        return batch, extras

    def _run_scores(self, batch, extra_inputs: Mapping[str, Any]):
        """stack 済みバッチを1回実行し、活性化前のスコア行配列を返す。"""
        input_feed: dict[str, Any] = {self.input_name: batch}
        if extra_inputs:
            input_feed.update(extra_inputs)
        outputs = self.session.run([self.output_name], input_feed)  # type: ignore
        return np.asarray(outputs[0], dtype=np.float_)

    def _activate_scores(self, output_array):
        if self.inference_config.output_activation == "none":
            return output_array
        return _sigmoid(output_array)

    def _validate_score_shape(self, scores, expected_rows: int) -> None:
        if scores.ndim != 2:
            raise ValueError(f"expected 2D scores, got shape {scores.shape}")
        if scores.shape[0] != expected_rows:
            raise ValueError(f"score rows {scores.shape[0]} != batch rows {expected_rows}")
        if scores.shape[1] < len(self.tags):
            raise ValueError(f"score columns {scores.shape[1]} < tag count {len(self.tags)}")

    def infer_prepared_scores(self, prepared_list) -> Any:
        """準備済み列の生スコア行（活性化後・閾値前）を float64 配列で返す。

        `infer_prepared` と同じ stack・feed・活性化経路を使い、ダミー詰め行は
        破棄する。余分な列はタグ数まで切り捨てる。形状検証失敗は例外。
        """
        items = list(prepared_list)
        if not items:
            return np.empty((0, len(self.tags)), dtype=np.float64)
        batch, extras = self._stack_prepared(items)
        scores = self._activate_scores(self._run_scores(batch, extras))
        self._validate_score_shape(scores, batch.shape[0])
        scores = np.asarray(scores[:, :len(self.tags)], dtype=np.float64)
        return scores[:len(items)]

    def infer_prepared(self, prepared_list, thresholds=None, max_tags=None, stats=None) -> list[TagResult]:
        """準備済み列を1バッチで推論し、後処理まで終えた結果を返す。

        stats が渡された場合は成功した呼出しに限って、推論時間
        （stack・feed構築・session.run）と後処理時間（活性化・行整形）を
        累積する。失敗した呼出しの時間は呼び出し側が測って加える。
        ダミー詰め行の結果は破棄し、返却件数は入力件数と一致させる。
        """
        items = list(prepared_list)
        if not items:
            return []
        infer_start = perf_counter()
        batch, extras = self._stack_prepared(items)
        raw_scores = self._run_scores(batch, extras)
        infer_s = perf_counter() - infer_start
        self._validate_score_shape(raw_scores, batch.shape[0])
        scores = raw_scores[:, :len(self.tags)] if raw_scores.shape[1] > len(self.tags) else raw_scores

        post_start = perf_counter()
        results = self._postprocess_scores(self._activate_scores(scores), thresholds, max_tags)
        post_s = perf_counter() - post_start
        if stats is not None:
            stats['inference_s'] = float(stats.get('inference_s', 0.0)) + infer_s
            stats['postprocess_s'] = float(stats.get('postprocess_s', 0.0)) + post_s
        return results[:len(items)]


def get_image_paths_recursive(base_dir: Path) -> list[Path]:
    # 拡張子の定義は constants.IMAGE_EXTENSIONS が唯一。ここでローカルに
    # 再定義すると、対応拡張子を増やしたときに走査側だけ取り残される。
    image_paths: list[Path] = []
    for ext in constants.IMAGE_EXTENSIONS:
        image_paths.extend(base_dir.rglob(f"*{ext}"))
    return sorted(image_paths)

def format_tags(tag_results: TagResult, convert_underscore: bool) -> str:
    # Output order: artist, copyright, character, <series tags>, general, style, meta, rating.
    # "character, <series>, general" is kept exactly as before, so models that only
    # emit general + character tags (which was every model until per-category limits
    # were added) produce byte-identical output. The other categories only appear
    # when the user raises their max-count above 0 in the per-category dialog.
    by_category: dict[TagCategory, list[TagPrediction]] = {}
    for pred in tag_results.tags:
        by_category.setdefault(TagCategory(pred.category), []).append(pred)

    def _emit(preds: list[TagPrediction]) -> list[str]:
        names: list[str] = []
        for pred in sorted(preds, key=lambda p: p.score, reverse=True):
            name = pred.name.replace("_", " ") if convert_underscore else pred.name
            names.append(name)
        return names

    output_tags: list[str] = []
    output_tags += _emit(by_category.get(TagCategory.ARTIST, []))
    output_tags += _emit(by_category.get(TagCategory.COPYRIGHT, []))
    output_tags += _emit(by_category.get(TagCategory.CHARACTER, []))
    for series_tag in tag_results.series_tags:
        output_tags.append(series_tag.replace("_", " ") if convert_underscore else series_tag)
    output_tags += _emit(by_category.get(TagCategory.GENERAL, []))
    output_tags += _emit(by_category.get(TagCategory.STYLE, []))
    output_tags += _emit(by_category.get(TagCategory.META, []))
    output_tags += _emit(by_category.get(TagCategory.MODEL, []))
    output_tags += _emit(by_category.get(TagCategory.QUALITY, []))
    output_tags += _emit(by_category.get(TagCategory.YEAR, []))
    output_tags += _emit(by_category.get(TagCategory.RATING, []))
    return ", ".join(output_tags)

_INFERENCE_ACTIVATIONS = ("sigmoid", "none")
_INFERENCE_LAYOUTS = ("nchw", "nhwc")
_INFERENCE_CHANNEL_ORDERS = ("rgb", "bgr")
_NORMALIZE_VECTOR_LENGTH = 3


def _validated_choice(value: Any, allowed: tuple[str, ...], *, key: str) -> str:
    """model_config.json の列挙値を検証する（REQ-A3(b)）。

    activation のタイプミスで二重 sigmoid、未知 layout が nchw 扱い、未知 channel が
    rgb 扱いになるのを防ぐ。`build_captioner_config` の検証と同じ方針。
    """
    if not isinstance(value, str) or value not in allowed:
        raise ValueError(f"inference.{key} must be one of {list(allowed)}, got {value!r}")
    return value


def _validated_normalize_vector(value: Any, *, key: str) -> tuple[float, float, float] | None:
    """正規化用の3要素ベクトルであることを検証する（REQ-A3(b)）。

    None は「このモデルは正規化しない」という明示指定として従来どおり許す。
    """
    if value is None:
        return None
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        raise ValueError(f"inference.{key} must be a list of 3 numbers, got {value!r}")
    if len(value) != _NORMALIZE_VECTOR_LENGTH:
        raise ValueError(
            f"inference.{key} must have exactly {_NORMALIZE_VECTOR_LENGTH} elements, got {len(value)}"
        )
    if not all(isinstance(item, (int, float)) and not isinstance(item, bool) for item in value):
        raise ValueError(f"inference.{key} must contain only numbers, got {value!r}")
    return tuple(value)  # type: ignore[return-value]


def build_inference_config(model_config: dict[str, Any]) -> InferenceConfig:
    """
    Builds an InferenceConfig from a model_config.json dict's "inference"/"tags_csv"
    blocks. Any key missing from the dict falls back to InferenceConfig's own
    (PixAI-matching) default, so a partially-specified model_config.json is safe.

    パイプライン対応の検証は tuple() 変換前に行う。対象項目
    （input_size / extra_inputs / pad_color_rgb / alpha_background_rgb /
    normalize_mean / normalize_std / rescale_to_unit / output_name_hint）が
    不正な場合は例外にせず、安全な既定値へ置き換えて unsupported_reason へ
    最初の理由だけを保持する（非対応モデルとして扱う）。要素数不正や
    型・bool 不正など現行どおり例外にする項目は従来の検証をそのまま通す。
    """
    inference = config_mapping(model_config, "inference")
    tags_csv = config_mapping(model_config, "tags_csv")
    defaults = InferenceConfig()
    reasons: list[str] = []

    def _color_or_none(value, valid_default):
        """None はそのまま（呼び出し側で意味を決める）、不正な色は既定値＋理由。"""
        if value is None:
            return None
        if (
            isinstance(value, (list, tuple))
            and len(value) == 3
            and all(isinstance(c, int) and not isinstance(c, bool) and 0 <= c <= 255 for c in value)
        ):
            return tuple(value)
        reasons.append("inference の色指定が不正です")
        return valid_default

    raw_input_size = inference.get("input_size", defaults.input_size)
    if isinstance(raw_input_size, bool) or not isinstance(raw_input_size, int) or raw_input_size <= 0:
        input_size = defaults.input_size
        reasons.append("inference.input_size が正の整数ではありません")
    else:
        input_size = raw_input_size

    raw_extra = inference.get("extra_inputs", list(defaults.extra_inputs))
    if not isinstance(raw_extra, (list, tuple)) or not all(isinstance(x, str) for x in raw_extra):
        extra_inputs = defaults.extra_inputs
        reasons.append("inference.extra_inputs が文字列の一覧ではありません")
    else:
        extra_inputs = tuple(raw_extra)

    pad_color = _color_or_none(inference.get("pad_color_rgb"), (0, 0, 0))
    if pad_color is None:
        pad_color = defaults.pad_color_rgb

    alpha_background = _color_or_none(
        inference.get("alpha_background_rgb", defaults.alpha_background_rgb), (255, 255, 255)
    )

    # 正規化ベクトルの型・要素数の不正は現行どおり例外。非有限・std 非正だけを
    # 非対応として保持し、正規化なし（両方 None）へ倒す。片方だけ None は許容する。
    normalize_mean = _validated_normalize_vector(
        inference.get("normalize_mean", defaults.normalize_mean), key="normalize_mean")
    normalize_std = _validated_normalize_vector(
        inference.get("normalize_std", defaults.normalize_std), key="normalize_std")
    if (
        (normalize_mean is not None and not all(math.isfinite(float(x)) for x in normalize_mean))
        or (normalize_std is not None
            and (not all(math.isfinite(float(x)) for x in normalize_std) or any(float(x) <= 0 for x in normalize_std)))
    ):
        reasons.append("inference.normalize_mean/normalize_std が不正です")
        normalize_mean = None
        normalize_std = None

    raw_rescale = inference.get("rescale_to_unit", defaults.rescale_to_unit)
    if not isinstance(raw_rescale, bool):
        rescale_to_unit = True
        reasons.append("inference.rescale_to_unit が真偽値ではありません")
    else:
        rescale_to_unit = raw_rescale

    raw_hint = inference.get("output_name", defaults.output_name_hint)
    if raw_hint is not None and not isinstance(raw_hint, str):
        output_name_hint = None
        reasons.append("inference.output_name が文字列ではありません")
    else:
        output_name_hint = raw_hint

    return InferenceConfig(
        input_size=input_size,
        layout=_validated_choice(inference.get("layout", defaults.layout), _INFERENCE_LAYOUTS, key="layout"),
        channel_order=_validated_choice(
            inference.get("channel_order", defaults.channel_order),
            _INFERENCE_CHANNEL_ORDERS,
            key="channel_order",
        ),
        rescale_to_unit=rescale_to_unit,
        pad_color_rgb=pad_color,  # type: ignore[arg-type]
        resampling=inference.get("resampling", defaults.resampling),
        alpha_background_rgb=alpha_background,  # type: ignore[arg-type]
        normalize_mean=normalize_mean,
        normalize_std=normalize_std,
        extra_inputs=extra_inputs,
        output_name_hint=output_name_hint,
        output_activation=_validated_choice(
            inference.get("output_activation", defaults.output_activation),
            _INFERENCE_ACTIVATIONS,
            key="output_activation",
        ),
        tags_csv_format=tags_csv.get("format", defaults.tags_csv_format),
        unsupported_reason=reasons[0] if reasons else None,
    )

# モデル切替時のカテゴリ別シード規則（旧 ModelModeController の純粋部）。
# GUI コントローラと計測スクリプトで共有するため、Qt や設定オブジェクトに
# 依存しない純粋関数としてここに置く。計測時は全カテゴリ未 touched の前提で使う。
_FALLBACK_THRESHOLDS = {"general": 0.40,
                        "character": DEFAULT_CHARACTER_THRESHOLD,
                        "rating": 0.50,
                        "copyright": 0.50, "style": 0.50, "artist": 0.50, "meta": 0.50,
                        "model": 0.50, "quality": 0.50, "year": 0.50}
_FALLBACK_LIMITS = {"general": 55, "character": 1, "rating": 0, "copyright": 0, "style": 0,
                    "artist": 0, "meta": 0, "model": 0, "quality": 0, "year": 0}


def model_default_threshold(ui_cfg: dict, category: str) -> float:
    explicit = ui_cfg.get("default_thresholds", {}).get(category)
    if explicit is not None:
        return float(explicit)
    if category == "general":
        return float(ui_cfg.get("default_threshold", _FALLBACK_THRESHOLDS["general"]))
    if category == "character":
        return float(ui_cfg.get("default_character_threshold",
                                ui_cfg.get("default_threshold", _FALLBACK_THRESHOLDS["character"])))
    return float(ui_cfg.get("default_threshold", _FALLBACK_THRESHOLDS.get(category, 0.50)))


def model_default_limit(ui_cfg: dict, category: str) -> int:
    explicit = ui_cfg.get("default_limits", {}).get(category)
    if explicit is not None:
        return int(explicit)
    return int(_FALLBACK_LIMITS.get(category, 0))


def seed_thresholds_limits(ui_cfg: dict, categories=None) -> tuple[dict[str, float], dict[str, int]]:
    """モデルの宣言カテゴリについて、カテゴリ別 thresholds/limits のシード値を返す。

    未宣言カテゴリは返さない。categories を省略した場合は ui_cfg の
    "categories"（欠落時は general/character）を使う。値の遮断は呼び出し側
    （setup_tagger_from_settings）の責務。
    """
    cats = list(ui_cfg.get("categories", ["general", "character"])) if categories is None else list(categories)
    thresholds: dict[str, float] = {}
    limits: dict[str, int] = {}
    for category in cats:
        if not isinstance(category, str):
            continue
        thresholds[category] = model_default_threshold(ui_cfg, category)
        limits[category] = model_default_limit(ui_cfg, category)
    return thresholds, limits


def setup_tagger_from_settings(app_settings: AppSettings, get_string: GetString | None) -> tuple[OnnxTagger | None, dict[str, Any]]:
    """Initializes the tagger and extracts settings from the AppSettings object."""
    _get_string_internal = get_string if get_string else _get_string
    try:
        import model_registry  # local import to avoid a hard import-time dependency for callers that never tag

        model_id = app_settings.model.model_id
        entry = model_registry.get_model_entry(model_id)

        tags_csv_path: Path | None = None
        if entry is not None and entry.model_id == "pixai-tagger-v0.9":
            # PixAI pseudo-entry: entry.model_dir is constants.MODEL_PATH.parent, which
            # already resolves the models/pixai-tagger-v0.9/ location with a legacy-path
            # fallback. Using app_settings.paths.model_dir here would point at a third,
            # non-existent path on a fresh install.
            import constants
            model_path = constants.MODEL_PATH
            inference_config = InferenceConfig()
        elif entry is None:
            # Truly unknown model_id (e.g. stale config) -> legacy PixAI path,
            # matching pre-multi-model behavior exactly (NFR-3).
            model_path = BASE_DIR / app_settings.paths.model_dir / app_settings.paths.model_filename
            inference_config = InferenceConfig()
        else:
            # REQ-A4: ONNX ファイル名の正本はマニフェストの network.files。
            # ここで "model.onnx" を二重管理しない。
            model_path = entry.model_dir / model_registry.primary_onnx_file_name(entry)
            inference_config = build_inference_config(entry.config)
            # Models whose tag-metadata file isn't named selected_tags*.csv (camie's
            # own metadata JSON, cl_tagger's tag_mapping.json) must say so explicitly -
            # discover_labels_csv()'s glob would never find them otherwise.
            tags_file_name = config_mapping(entry.config, "tags_csv").get("file_name")
            if tags_file_name:
                tags_csv_path = entry.model_dir / tags_file_name

        # Per-category thresholds / limits.
        #
        # EVERY category is seeded as "blocked" (threshold above any possible score,
        # limit 0) and only the categories this model declares in ui.categories are then
        # given the user's settings. Leaving a category out of these dicts is NOT safe:
        # infer_batch_prepared() falls back to the general threshold for an unlisted
        # category and treats a missing limit as unbounded, and filter_tags_by_solo_rule()
        # now passes non-general/character predictions straight through - so an undeclared
        # category would silently reach the output file with no user-visible control.
        ui_cfg = config_mapping(entry.config, "ui") if entry is not None else {}
        model_categories: list[str] = list(ui_cfg.get("categories", ["general", "character"]))
        tag_thresholds: dict[TagCategory, float] = {cat: 1.1 for cat in TagCategory}
        max_tags_per_category: dict[TagCategory, int] = {cat: 0 for cat in TagCategory}
        declared: set[TagCategory] = set()
        for name in model_categories:
            cat = CATEGORY_NAME_TO_ENUM.get(name)
            if cat is None:
                log_dbg(f"setup_tagger_from_settings: model '{model_id}' declares unknown category {name!r}; ignoring.")
                continue
            declared.add(cat)
            tag_thresholds[cat] = float(getattr(app_settings.thresholds, name, app_settings.thresholds.general))
            max_tags_per_category[cat] = int(getattr(app_settings.limits, name, 0))

        settings_dict: dict[str, Any] = {
            'INPUT_DIR': Path(app_settings.paths.input_dir),
            'MODEL_PATH': model_path,
            'TAG_THRESHOLDS': tag_thresholds,
            'MAX_TAGS_PER_CATEGORY': max_tags_per_category,
            'ENABLE_SOLO_LIMIT': app_settings.behavior.enable_solo_character_limit,
            'CONVERT_UNDERSCORE': app_settings.behavior.convert_underscore_to_space,
            'EXISTING_FILE_MODE': parse_existing_file_mode(app_settings.behavior.existing_file_mode, _get_string_internal),
            # パイプライン用の隠し設定。共通の正規化関数を通し、旧形式の
            # settings_dict（キー欠落）はループ側で 0（自動）として読む。
            'ONNX_BATCH_SIZE': normalize_hidden_onnx_value(getattr(app_settings.behavior, "onnx_batch_size", 0), 64),
            'ONNX_PREPROCESS_WORKERS': normalize_hidden_onnx_value(getattr(app_settings.behavior, "onnx_preprocess_workers", 0), 16),
            'ONNX_THREADS': _normalize_onnx_threads(getattr(app_settings.behavior, "onnx_threads", 0)),
        }
        tagger = OnnxTagger(model_path=settings_dict['MODEL_PATH'], tags_csv=tags_csv_path, get_string=_get_string_internal, inference_config=inference_config, intra_op_num_threads=app_settings.behavior.onnx_threads, onnx_device=app_settings.behavior.onnx_device)

        # Surface a model_config.json whose ui.categories does not cover what its tag file
        # actually contains: those tags are blocked above (limit 0), so without this log
        # the omission would be invisible.
        undeclared = {TagCategory(t.category) for t in tagger.tags} - declared
        if undeclared:
            log_dbg(f"setup_tagger_from_settings: model '{model_id}' has tags in "
                    f"{sorted(c.name for c in undeclared)} but does not declare them in "
                    f"ui.categories - those tags will not be emitted.")

        return tagger, settings_dict
    except Exception as e:
        log_dbg(f"Error during Tagger initialization: {type(e).__name__}: {e}")
        log_dbg(f"Traceback: {traceback.format_exc()}")
        return None, {}


def _write_tag_outcome(
    *,
    results,
    tagger,
    settings,
    output_path,
    existed: bool,
    decision,
    mode: ExistingFileMode,
    current_index_str: str,
    relative_path,
    core_log_gui,
    _get_string_internal,
    on_written=None,
) -> ItemOutcome:
    """推論結果1件分の書込側処理（直列経路とパイプライン経路で共有）。

    空結果・全カテゴリ上限0の扱い、solo判定、整形、APPEND/OVERWRITE の分岐、
    既存内容の読込、原子書込、FileChange 生成までをここに集約する。
    呼び出し側は推論結果と適格判定の文脈だけを渡し、複製実装を持たない。
    """
    # 追記かどうかは「既存があり、かつモードか ASK の決定が APPEND」で決まる
    # （新規ファイルに対しては常に False。現行どおり）。
    will_append = existed and (
        mode is ExistingFileMode.APPEND
        or decision is OverwriteDecision.APPEND)

    if not results or not results[0].tags:
        # REQ-A8: 全カテゴリの上限が 0 のときは hard_cap=0 で結果が必ず空になる。
        # これを推論失敗として数えると「失敗分のみ」モードで同じ画像を無限に
        # 再試行してしまうため、上限0による空は「成功（タグ無し）」として扱う。
        # 判別はループ側が保持している設定値だけで行い、推論後処理の外部
        # シグネチャは変えない。
        limits = settings.get('MAX_TAGS_PER_CATEGORY') or {}
        limits_all_zero = bool(limits) and all(int(limit) == 0 for limit in limits.values())
        if not limits_all_zero:
            log_dbg(_get_string_internal("TaggerCore", "Tag_Acquisition_Failed", current_index_str=current_index_str, relative_path=str(relative_path)))
            core_log_gui(_get_string_internal("TaggerCore", "Tag_Acquisition_Failed_Short", current_index_str=current_index_str, relative_path_name=relative_path.name), "orange")
            return ItemOutcome.error()
        log_dbg(f"tags: all per-category limits are 0 for {relative_path}; treating the empty "
                f"result as success (no tags) rather than a failure.")
        tag_result = results[0] if results else TagResult()
    else:
        tag_result = results[0]

    final_tags, all_series_tags = filter_tags_by_solo_rule(
        tag_result, tagger, settings['ENABLE_SOLO_LIMIT']
    )
    tag_result.tags = final_tags
    tag_result.series_tags = tuple(sorted(list(all_series_tags)))

    formatted_tags = format_tags(tag_result, settings['CONVERT_UNDERSCORE'])

    previous_content: str | None = None
    added_tags: tuple[str, ...] = ()
    if will_append:
        try:
            # REQ-B2 / REQ-B4: 長パス変換を通し、BOM 付きでも先頭タグを別タグ扱いしない。
            previous_content = read_text(output_path, encoding='utf-8-sig')
        except Exception as e:
            # 既存内容が読めないファイルは触らずスキップする（spec.md 3.3節）
            log_dbg(f"append: 既存ファイルの読み込みに失敗したためスキップします {output_path.name}: {type(e).__name__}: {e}")
            core_log_gui(_get_string_internal("TaggerCore", "Save_Failed_Short", current_index_str=current_index_str, output_path_name=output_path.name), "red")
            return ItemOutcome.error()
        existing_tags = [t.strip() for t in previous_content.split(",") if t.strip()]
        generated_tags = [t.strip() for t in formatted_tags.split(",") if t.strip()]
        merged = merge_tags(existing_tags, generated_tags)
        if merged == existing_tags:
            # 追加できる新規タグが無い場合は mtime も変えない（spec.md 3.3節）
            # ルーチン結果なので GUI へは出さず debug log のみ（issue #10）。
            log_dbg(_get_string_internal("TaggerCore", "Log_No_New_Tags", current_index_str=current_index_str, file_name=output_path.name))
            return ItemOutcome.unchanged()
        added_tags = tuple(merged[len(existing_tags):])
        new_content = ", ".join(merged)
    else:
        # 新規作成（previous_content=None）または上書き
        # REQ-B2: 存在判定も長パス変換を通す。素の is_file() が 260 文字超で
        # False になると、既存ファイルを「新規」と誤認して previous_content を
        # 読まずに上書きし、undo で原本ごと削除してしまう。
        if Path(long_path_str(output_path)).is_file():
            try:
                # REQ-B2 / REQ-B4: APPEND 分岐と同じく長パス変換と BOM 除去を通す。
                previous_content = read_text(output_path, encoding='utf-8-sig')
            except Exception as e:
                # 既存だが読めないファイル（非UTF-8等）はここで previous_content=None
                # のまま書くと「元は存在しなかった」と undo に誤認され、undo で
                # ファイルごと削除して原本を復元不能に破壊する（PR#16 レビュー指摘）。
                # APPEND 分岐と同様、触らずスキップする。
                log_dbg(f"overwrite: 既存ファイルの読み込みに失敗したためスキップします {output_path.name}: {type(e).__name__}: {e}")
                core_log_gui(_get_string_internal("TaggerCore", "Save_Failed_Short", current_index_str=current_index_str, output_path_name=output_path.name), "red")
                return ItemOutcome.error()
        new_content = formatted_tags
        if previous_content is not None and new_content == previous_content:
            # REQ-C7: OVERWRITE でも内容が同じなら書かない。毎回書くと mtime が
            # 更新され、no-op の Undo エントリが履歴（最大50件）を消費する。
            # APPEND 分岐と Florence（および VLM）と同じ形に揃える。
            log_dbg(_get_string_internal("TaggerCore", "Log_No_New_Tags", current_index_str=current_index_str, file_name=output_path.name))
            return ItemOutcome.unchanged()

    try:
        # REQ-2.3: 一時ファイル + os.replace で原子的に書く（REQ-2.7 の (iii) 段）。
        # 現行の直接書きも fsync していないため耐久性は据え置き、原子性だけを得る
        # （計測: 0.10 → 0.33 ms/ファイル、fsync を足すと +7 ms/ファイル）。
        atomic_write_text(output_path, new_content, fsync=False, verify=False)
    except Exception as e:
        log_dbg(_get_string_internal("TaggerCore", "Save_Failed", current_index_str=current_index_str, relative_path=str(relative_path), type_e_name=type(e).__name__, e=str(e)))
        core_log_gui(_get_string_internal("TaggerCore", "Save_Failed_Short", current_index_str=current_index_str, output_path_name=output_path.name), "red")
        return ItemOutcome.error()

    change = FileChange(
        path=output_path, previous_content=previous_content,
        new_content=new_content, was_append=will_append, added_tags=added_tags)
    if on_written is not None:
        # ログより先に呼び出し側へ確定させる（ログ例外で Undo を失わない）。
        on_written(change)
    # 個々の追記／出力成功は debug log のみ。件数は末尾サマリで GUI へ（issue #10）。
    if will_append:
        log_dbg(_get_string_internal("TaggerCore", "Log_Appended", current_index_str=current_index_str, count=len(added_tags), file_name=output_path.name))
    else:
        log_dbg(_get_string_internal("TaggerCore", "Tag_Output_Success", current_index_str=current_index_str, output_path_name=output_path.name))
    log_dbg(_get_string_internal("TaggerCore", "Tagging_Result_Output", current_index_str=current_index_str, output_path_name=output_path.name))
    return ItemOutcome.written(change)


def _pipeline_compatible(tagger) -> bool:
    """タガーがパイプライン経路に必要なインターフェースを全て持つか。

    属性 session / inference_config / tags / tag_meta_lookup /
    effective_provider / input_batch_dim / unsupported_reason を持ち、
    prepare_one / infer_prepared_scores が callable で、
    infer_prepared が stats 引数を受ける場合だけパイプライン経路を使う。
    欠ける場合は呼び出し側が現行の直列経路へ落とす（フェイク互換）。
    """
    for attr in ("session", "inference_config", "tags", "tag_meta_lookup",
                 "effective_provider", "input_batch_dim", "unsupported_reason"):
        if not hasattr(tagger, attr):
            return False
    for method in ("prepare_one", "infer_prepared", "infer_prepared_scores"):
        if not callable(getattr(tagger, method, None)):
            return False

    def _positional_count(fn) -> int | None:
        try:
            params = list(inspect.signature(fn).parameters.values())
        except (TypeError, ValueError):
            return None
        if any(p.kind is inspect.Parameter.VAR_POSITIONAL for p in params):
            return 999
        return sum(1 for p in params
                   if p.kind in (inspect.Parameter.POSITIONAL_ONLY,
                                 inspect.Parameter.POSITIONAL_OR_KEYWORD))

    # prepare_one / infer_prepared_scores は引数1つであること。
    if _positional_count(tagger.prepare_one) != 1:
        return False
    if _positional_count(tagger.infer_prepared_scores) != 1:
        return False
    # infer_prepared はパイプラインと同じ呼び出し形式（items は位置引数、
    # thresholds/max_tags/stats はキーワード引数）で束縛できること。
    # 引数数だけでは位置専用引数の実装を弾けないため bind で検証する。
    # **kwargs を受ける実装と現行 OnnxTagger はこの形式で束縛できる。
    try:
        inspect.signature(tagger.infer_prepared).bind(
            [], thresholds=None, max_tags=None, stats=None)
    except (TypeError, ValueError):
        return False
    return True


class _PipelineStop(Exception):
    """停止チェックポイントで停止を検出した内部シグナル。"""


class _PipelineFixedFailure(Exception):
    """固定バッチ推論が失敗し、残りも推論せず error 化する内部シグナル。"""

    def __init__(self, batch_indices, cause):
        super().__init__(str(cause))
        self.batch_indices = list(batch_indices)
        self.cause = cause


class _PipelineUnsupportedNow(Exception):
    """生成対象外入力のまま初回推論も失敗し、後発で非対応化する内部シグナル。"""

    def __init__(self, batch_indices, cause, reason):
        super().__init__(reason)
        self.batch_indices = list(batch_indices)
        self.cause = cause
        self.reason = reason


class _TaggingPipeline:
    """タグ付けパイプラインのコーディネータ（単一ワーカースレッドで動く）。

    適格判定 → 前処理プールへの投入 → 入力順の回収 → バッチ推論 →
    書込・会計・進捗を全てここで行う。各 index は入力順に最終処分され、
    カウンタ加算は最終処分への遷移時に一度だけ行う。
    """

    def __init__(self, *, tagger, settings, image_paths, decision_resolver,
                 log_gui, stop_checker, get_string, progress_cb, failed_paths,
                 changes_out, stats, unsupported_reason=None):
        self.tagger = tagger
        self.settings = settings
        self.image_paths = list(image_paths)
        self.decision_resolver = decision_resolver
        self.log_gui_cb = log_gui
        self.stop_checker = stop_checker
        self.get_string_fn = get_string if get_string else _get_string
        self.progress_cb = progress_cb
        self.failed_paths = failed_paths
        self.changes_out = changes_out
        self.stats = stats
        self.mode: ExistingFileMode = settings.get('EXISTING_FILE_MODE', ExistingFileMode.ASK)
        self.total = len(self.image_paths)
        self.step = constants.progress_step_for(self.total) if self.total else 1
        self.result = BatchResult(total=self.total)
        self.duplicates = duplicate_output_indices(self.image_paths, self._output_for)
        self.seen_failed: set[Path] = set(failed_paths or ())

        self.contexts: dict[int, ItemContext] = {}
        # 保持中の最終処分（kind: duplicate / existing_skip / error）
        self.dispositions: dict[int, tuple[str, ItemContext, Any]] = {}
        self.head = 0            # 次に最終処分する index
        self.elig_ptr = 0        # 次に適格判定する index
        self.ask_pending: int | None = None
        self.answered_single: set[int] = set()
        self.pending_submit: deque[int] = deque()
        self.futures: dict[int, Any] = {}
        self.prepared: dict[int, PreparedItem] = {}
        self.reservations: dict[int, int] = {}
        self.reserved_bytes = 0
        self.executor = None
        self.first_submit_at: float | None = None
        self.last_collect_at: float | None = None
        self.stop_logged = False
        self._any_inference_success = False
        self._accounted_written: set[int] = set()
        self._accounted_finalized: set[int] = set()
        self.inference_disabled_reason = unsupported_reason
        self.inference_disabled: bool = bool(unsupported_reason)
        self.fixed_dim = getattr(tagger, "input_batch_dim", None)
        if not isinstance(self.fixed_dim, int) or isinstance(self.fixed_dim, bool) or self.fixed_dim <= 0:
            self.fixed_dim = None

        cfg = getattr(tagger, "inference_config", None)
        size = getattr(cfg, "input_size", 448)
        if isinstance(size, bool) or not isinstance(size, int) or size <= 0:
            size = 448
        self.input_size = size
        extra_names = getattr(cfg, "extra_inputs", ()) or ()
        self.item_bytes_estimate = _tensor_bytes_estimate(size)
        if "padding_mask" in extra_names:
            self.item_bytes_estimate += size * size * 4

        provider_class = classify_provider(str(getattr(tagger, "effective_provider", "") or ""))
        self.provider_class = provider_class
        onnx_threads = _normalize_onnx_threads(settings.get('ONNX_THREADS', 0))
        if unsupported_reason:
            # 非対応モデルでは自動値計算を行わず、基準バッチは1に固定する
            # （適格判定差の上限もこの基準で決まる）。
            resolved_batch, resolved_workers = 1, 1
        else:
            resolved_batch, resolved_workers = resolve_batch_workers(
                provider_class=provider_class,
                input_size=size,
                batch_setting=settings.get('ONNX_BATCH_SIZE', 0),
                workers_setting=settings.get('ONNX_PREPROCESS_WORKERS', 0),
                onnx_threads=onnx_threads,
            )
        self.base_batch = self.fixed_dim if self.fixed_dim else resolved_batch
        self.workers = resolved_workers
        self.cap = self.base_batch
        self.byte_cap = max(128 * 1024 * 1024, self.base_batch * self.item_bytes_estimate)
        self.window_cap = self.base_batch * 2
        self.gap_cap = self.base_batch * 3

        if self.stats is not None:
            if unsupported_reason:
                self.stats['final_cap'] = 0
            elif self.fixed_dim:
                self.stats['final_cap'] = self.fixed_dim
            else:
                self.stats['final_cap'] = self.cap
        if not unsupported_reason:
            # 実効値のデバッグログ（GUI には出さない。新規言語キーは追加しない）。
            log_dbg(
                f"onnx pipeline: effective provider={getattr(tagger, 'effective_provider', '')!r} "
                f"class={provider_class} batch={self.base_batch} workers={self.workers} "
                f"onnx_threads={onnx_threads}"
            )

    # --- 基本部品 ---------------------------------------------------------
    def _output_for(self, path: Path) -> Path:
        return Path(os.path.splitext(str(path))[0] + ".txt")

    def _log_gui(self, message: str, color: str = "black") -> None:
        if self.log_gui_cb:
            self.log_gui_cb(message, color)

    def _index_str(self, ctx: ItemContext) -> str:
        return f"[{ctx.index + 1}/{ctx.total}]"

    def _stopped(self) -> bool:
        return bool(self.stop_checker and self.stop_checker())

    def _emit_stop_once(self) -> None:
        if not self.stop_logged:
            self.stop_logged = True
            self._log_gui(self.get_string_fn("TaggerCore", "Tagging_Process_Aborted_By_User"), "red")
            log_dbg(self.get_string_fn("TaggerCore", "Tagging_Process_Aborted_By_User_Debug"))

    def _mark_failed(self, path: Path) -> None:
        if path in self.seen_failed:
            return
        self.seen_failed.add(path)
        self.result.failed.append(path)
        if self.failed_paths is not None:
            self.failed_paths.append(path)

    def _emit_progress(self, done: int) -> None:
        if self.progress_cb and (done % self.step == 0 or done == self.total):
            self.progress_cb(done, self.total)

    def _add_prep_stats(self, item: PreparedItem) -> None:
        if self.stats is None:
            return
        self.stats['load_s'] = float(self.stats.get('load_s', 0.0)) + item.load_s
        self.stats['preprocess_worker_s'] = float(self.stats.get('preprocess_worker_s', 0.0)) + item.preprocess_s

    def _release_reservation(self, idx: int) -> None:
        amount = self.reservations.pop(idx, 0)
        self.reserved_bytes -= amount

    # --- 最終処分 ---------------------------------------------------------
    def _finalize_disposition(self, idx: int, *, emit_progress: bool = True) -> None:
        self.answered_single.discard(idx)
        # ログ例外で中断しても再計上しないための印（計上はこの後の分岐で行う）。
        self._accounted_finalized.add(idx)
        kind, ctx, payload = self.dispositions.pop(idx)
        current_index_str = self._index_str(ctx)
        if kind == "duplicate":
            self.result.skipped += 1
            log_dbg(f"tagging: {ctx.image_path} shares {ctx.output_path.name} with an "
                    f"earlier image in this batch; skipping it.")
            self._log_gui(self.get_string_fn(
                "TaggerCore", "Tag_Skipped_Duplicate_Output",
                current_index_str=current_index_str, output_path_name=ctx.output_path.name), "orange")
        elif kind == "existing_skip":
            self.result.skipped += 1
            log_dbg(self.get_string_fn(
                "TaggerCore", "Tag_Output_Skipped_Existing_File",
                current_index_str=current_index_str, relative_path=str(ctx.relative_path)))
        else:  # error
            self.result.errors += 1
            self._mark_failed(ctx.image_path)
            prep: PreparedItem | None = payload.get("prep") if isinstance(payload, dict) else None
            if prep is not None:
                self._add_prep_stats(prep)
            cause = payload.get("cause") if isinstance(payload, dict) else None
            if cause is not None and prep is not None and prep.error_kind == "load":
                log_dbg(self.get_string_fn(
                    "TaggerCore", "Image_Load_Failed", current_index_str=current_index_str,
                    relative_path=str(ctx.relative_path), type_e_name=type(cause).__name__, e=str(cause)))
                self._log_gui(self.get_string_fn(
                    "TaggerCore", "Image_Load_Failed_Short", current_index_str=current_index_str,
                    relative_path_name=ctx.relative_path.name), "red")
            else:
                log_dbg(self.get_string_fn(
                    "TaggerCore", "Tag_Inference_Failed", current_index_str=current_index_str,
                    relative_path=str(ctx.relative_path),
                    type_e_name=type(cause).__name__ if cause else "RuntimeError",
                    e=str(cause) if cause else "inference unavailable"))
                self._log_gui(self.get_string_fn(
                    "TaggerCore", "Tag_Inference_Failed_Short", current_index_str=current_index_str,
                    relative_path_name=ctx.relative_path.name), "red")
        self._release_reservation(idx)
        self.head = idx + 1
        if emit_progress:
            self._emit_progress(self.head)

    def _finalize_write_outcome(self, idx: int, outcome: ItemOutcome, *, emit_progress: bool = True) -> None:
        # 書込直前の再確認（_write_item）で既存SKIPへ回された場合は、
        # 書込結果ではなく既存側の処分として数える。
        if idx in self.dispositions:
            self._finalize_disposition(idx, emit_progress=emit_progress)
            return
        self.answered_single.discard(idx)
        ctx = self.contexts[idx]
        if outcome.kind == _OUTCOME_WRITTEN and idx not in self._accounted_written:
            self.result.written += 1
            self.result.changes.append(outcome.change)
            if self.changes_out is not None:
                self.changes_out.append(outcome.change)
            self._accounted_written.add(idx)
        elif outcome.kind == _OUTCOME_UNCHANGED:
            self.result.unchanged += 1
        elif outcome.kind == _OUTCOME_ERROR:
            self.result.errors += 1
            self._mark_failed(ctx.image_path)
        self.head = idx + 1
        if emit_progress:
            self._emit_progress(self.head)

    def _on_written_account(self, idx: int, change) -> None:
        # 書込直後（成功ログ・進捗より先）に Undo 情報とカウンタを確定させる。
        self.result.written += 1
        self.result.changes.append(change)
        if self.changes_out is not None:
            self.changes_out.append(change)
        self._accounted_written.add(idx)

    def _write_item(self, idx: int, tag_result) -> ItemOutcome:
        ctx = self.contexts[idx]
        write_start = perf_counter()
        try:
            # 先読み時に不在だった出力先が、推論完了までに作られている場合がある。
            # 先読み時の existed/decision のまま書くと、SKIP は既存ファイルを
            # 上書きし、ASK は確認せず、APPEND は追記せず置き換えてしまう。
            # 書込直前に再確認し、現在の状態へモード規則を適用し直す。
            if not ctx.existed and text_is_file(ctx.output_path):
                if self.mode is ExistingFileMode.SKIP:
                    self.dispositions[idx] = ("existing_skip", ctx, None)
                    return ItemOutcome.unchanged()
                if self.mode is ExistingFileMode.ASK:
                    if self.decision_resolver is None:
                        self.dispositions[idx] = ("existing_skip", ctx, None)
                        return ItemOutcome.unchanged()
                    if self._stopped():
                        raise _PipelineStop()
                    decision = self.decision_resolver(ctx.output_path)
                    if decision is OverwriteDecision.SKIP:
                        self.dispositions[idx] = ("existing_skip", ctx, None)
                        return ItemOutcome.unchanged()
                    ctx.decision = decision
                elif self.mode is ExistingFileMode.APPEND:
                    ctx.decision = OverwriteDecision.APPEND
                ctx.existed = True
            return _write_tag_outcome(
                results=[tag_result], tagger=self.tagger, settings=self.settings,
                output_path=ctx.output_path, existed=ctx.existed, decision=ctx.decision,
                mode=ctx.mode, current_index_str=self._index_str(ctx),
                relative_path=ctx.relative_path, core_log_gui=self._log_gui,
                _get_string_internal=self.get_string_fn,
                on_written=lambda change: self._on_written_account(idx, change),
            )
        finally:
            if self.stats is not None:
                self.stats['write_s'] = float(self.stats.get('write_s', 0.0)) + (perf_counter() - write_start)

    # --- 適格判定 ---------------------------------------------------------
    def _eligibility(self, idx: int) -> str:
        """1件の適格判定を行う。戻り値は duplicate/existing/ask/eligible/error。"""
        started = perf_counter()
        try:
            ctx = ItemContext(
                index=idx, total=self.total, image_path=self.image_paths[idx],
                output_path=self._output_for(self.image_paths[idx]), mode=self.mode,
            )
            self.contexts[idx] = ctx
            if idx in self.duplicates:
                self.dispositions[idx] = ("duplicate", ctx, None)
                return "duplicate"
            # 相対パス計算は既存判定より前に行う（現行どおり。例外は致命的）。
            ctx.relative_path = ctx.image_path.relative_to(self.settings['INPUT_DIR'])
            ctx.existed = text_is_file(ctx.output_path)
            if ctx.existed:
                if self.mode is ExistingFileMode.SKIP:
                    self.dispositions[idx] = ("existing_skip", ctx, None)
                    return "existing"
                if self.mode is ExistingFileMode.ASK and self.decision_resolver is None:
                    self.dispositions[idx] = ("existing_skip", ctx, None)
                    return "existing"
                if self.inference_disabled:
                    self.dispositions[idx] = ("error", ctx, {"cause": RuntimeError(str(self.inference_disabled_reason)), "prep": None})
                    return "error"
                if is_ask_target(ctx.output_path, self.mode, self.decision_resolver):
                    return "ask"
            ctx.decision = (
                OverwriteDecision.OVERWRITE if self.mode is ExistingFileMode.OVERWRITE
                else OverwriteDecision.APPEND if self.mode is ExistingFileMode.APPEND
                else None
            )
            if self.inference_disabled:
                self.dispositions[idx] = ("error", ctx, {"cause": RuntimeError(str(self.inference_disabled_reason)), "prep": None})
                return "error"
            return "eligible"
        finally:
            if self.stats is not None:
                self.stats['eligibility_s'] = float(self.stats.get('eligibility_s', 0.0)) + (perf_counter() - started)

    # --- 前処理プール -----------------------------------------------------
    def _window_count(self) -> int:
        return len(self.futures) + len(self.prepared) + len(self.pending_submit)

    def _window_allows(self) -> bool:
        return (
            self._window_count() < self.window_cap
            and self.reserved_bytes + self.item_bytes_estimate <= self.byte_cap
        )

    def _ensure_executor(self):
        if self.executor is None:
            self.executor = ThreadPoolExecutor(
                max_workers=max(1, self.workers), thread_name_prefix="onnx-preprocess")
        return self.executor

    def _submit(self, idx: int) -> None:
        executor = self._ensure_executor()
        self.reservations[idx] = self.item_bytes_estimate
        self.reserved_bytes += self.item_bytes_estimate
        if self.first_submit_at is None:
            self.first_submit_at = perf_counter()
        self.futures[idx] = executor.submit(self.tagger.prepare_one, self.contexts[idx].image_path)

    def _collect_done(self) -> None:
        if not self.futures:
            return
        done = [idx for idx, fut in self.futures.items() if fut.done()]
        for idx in done:
            fut = self.futures.pop(idx)
            prepared = fut.result()  # ワーカー例外は致命的として伝播する
            self.last_collect_at = perf_counter()
            if prepared.error_kind is None and prepared.tensor is None:
                prepared.error_kind = "inference"
                prepared.error = RuntimeError("prepared item has no tensor")
            if prepared.error_kind is not None:
                # 前処理エラーは最終処分まで予約を保持し、順序を保って処分する。
                self.dispositions[idx] = ("error", self.contexts[idx], {"cause": prepared.error, "prep": prepared})
            else:
                self.prepared[idx] = prepared

    def _wait_some(self) -> None:
        if self.futures:
            _futures_wait(list(self.futures.values()), timeout=0.05, return_when=FIRST_COMPLETED)
            self._collect_done()

    def _cancel_if_stopped(self) -> None:
        """停止中なら未開始の前処理futureを取り消す（実行中は完了を待つ）。

        窓が満杯だと投入フェーズの停止チェックを通らないまま _wait_some を
        繰り返し、キュー済みの前処理が開始されてしまう。ここで止める。
        ASK回答済みの1件（answered_single）は取り消さず完了させる。
        """
        if not self._stopped():
            return
        for idx, fut in list(self.futures.items()):
            if idx not in self.answered_single:
                fut.cancel()
        if not self.answered_single:
            raise _PipelineStop()

    def _wait_some_checked(self) -> None:
        self._cancel_if_stopped()
        self._wait_some()
        self._cancel_if_stopped()

    # --- バッチ形成 -------------------------------------------------------
    def _collect_batch(self) -> list[int]:
        batch: list[int] = []
        idx = self.head
        while idx < self.total:
            if idx in self.dispositions:
                idx += 1
                continue
            if self.ask_pending is not None and idx >= self.ask_pending:
                break
            if idx >= self.elig_ptr and idx not in self.contexts:
                break
            if idx in self.answered_single:
                if idx in self.prepared:
                    return [idx]
                break
            if idx in self.prepared:
                batch.append(idx)
                if len(batch) >= self.cap:
                    break
                idx += 1
                continue
            # 未準備の適格件（投入済み・投入待ち・未判定）は先行できない。
            break
        return batch

    def _flush_allowed(self, batch: list[int]) -> bool:
        if not batch:
            return False
        if len(batch) >= self.cap:
            return True
        if self.answered_single and batch[0] in self.answered_single:
            return True
        if self.elig_ptr >= self.total and not self.futures and not self.pending_submit:
            return True
        if self.ask_pending is not None:
            return True
        if self.elig_ptr - self.head >= self.gap_cap:
            return True
        window_full = self._window_count() >= self.window_cap or self.reserved_bytes >= self.byte_cap
        return bool(window_full and not self.futures)

    # --- 推論と書込 -------------------------------------------------------
    def _discard_next_window(self, keep: set[int]) -> None:
        """MemoryError での半減時、次ウィンドウの準備済み分を破棄して再投入待ちへ戻す。

        既知の制限: 実行中の前処理 future には届かず、完了後に準備済みとして
        保持される場合がある。また部分バッチ（上限未満）の MemoryError では
        破棄を行わず、再試行側でそのまま使う。挙動ではなく記録として残す。
        """
        for idx in list(self.prepared):
            if idx in keep:
                continue
            del self.prepared[idx]
            self._release_reservation(idx)
            self.pending_submit.appendleft(idx)
        # 破棄分は適格判定結果を保持したまま QUEUED へ戻すため、投入順は元順に寄せる。
        self.pending_submit = deque(sorted(self.pending_submit))

    def _attempt_infer(self, batch: list[int], *, force: bool = False) -> None:
        """1バッチ分の推論を試み、成功時は書込・最終処分まで行う。"""
        if self._stopped() and not force:
            raise _PipelineStop()
        items = [self.prepared.pop(idx) for idx in batch]
        for idx in batch:
            self._release_reservation(idx)
        infer_start = perf_counter()
        # 分割再試行はexcept節を抜けてから行う。節の中で再帰すると例外の
        # トレースバックがこのフレーム（items配列を保持）を保持し続ける。
        retry: tuple[list[int], bool] | None = None
        retry_discard_memory = False
        try:
            results = self.tagger.infer_prepared(
                items,
                thresholds=self.settings.get('TAG_THRESHOLDS'),
                max_tags=self.settings.get('MAX_TAGS_PER_CATEGORY'),
                stats=self.stats,
            )
            if len(results) != len(items):
                raise ValueError(f"infer_prepared returned {len(results)} results for {len(items)} items")
        except Exception as e:
            infer_s = perf_counter() - infer_start
            if self.stats is not None:
                self.stats['inference_s'] = float(self.stats.get('inference_s', 0.0)) + infer_s
                self.stats['inference_errors'] = int(self.stats.get('inference_errors', 0)) + 1
            if (not self._any_inference_success
                    and getattr(self.tagger, "_has_unconfigured_session_inputs", False)
                    and (self.fixed_dim or len(batch) == 1)):
                reason = "生成対象外の必須セッション入力があり推論できません"
                if getattr(self.tagger, "unsupported_reason", None) is None:
                    try:
                        self.tagger.unsupported_reason = reason
                    except Exception:
                        pass
                if self.stats is not None:
                    self.stats['final_cap'] = 0
                raise _PipelineUnsupportedNow(batch, e, reason) from e
            if self.fixed_dim:
                for _item in items:
                    self._add_prep_stats(_item)
                raise _PipelineFixedFailure(batch, e) from e
            if len(batch) == 1:
                if (not self._any_inference_success
                        and getattr(self.tagger, "_has_unconfigured_session_inputs", False)):
                    reason = "生成対象外の必須セッション入力があり推論できません"
                    if getattr(self.tagger, "unsupported_reason", None) is None:
                        try:
                            self.tagger.unsupported_reason = reason
                        except Exception:
                            pass
                    if self.stats is not None:
                        self.stats['final_cap'] = 0
                    raise _PipelineUnsupportedNow(batch, e, reason) from e
                idx = batch[0]
                self.dispositions[idx] = ("error", self.contexts[idx], {"cause": e, "prep": items[0]})
                return
            # 分割して再試行するため、準備済みアイテムを戻す（前処理統計は
            # 成功した消費時・最終処分時にだけ数える）。再試行自体はexcept
            # 節を抜けてから行う（上記コメント参照）。
            for pos, idx in enumerate(batch):
                self.prepared[idx] = items[pos]
            if len(batch) >= self.cap:
                self.cap = max(1, (self.cap + 1) // 2)
                if self.stats is not None:
                    self.stats['halved'] = True
                    self.stats['final_cap'] = self.cap
                log_dbg("onnx pipeline: inference failed at full batch; halving the effective cap")
                retry_discard_memory = isinstance(e, MemoryError)
            retry = (batch, retry_discard_memory)
        if retry is not None:
            retry_batch, retry_memory_error = retry
            if retry_memory_error:
                self._discard_next_window(set(retry_batch))
            mid = (len(retry_batch) + 1) // 2
            self._attempt_infer(retry_batch[:mid])
            # 半減後の後半も、書き切る前に停止が入れば残りは未推論として止まる。
            self._attempt_infer(retry_batch[mid:])
            return

        # 成功: 書込と最終処分を入力順に行う。途中の保持分も順に処分する。
        self._any_inference_success = True
        for _item in items:
            self._add_prep_stats(_item)
        outcomes = {idx: results[pos] for pos, idx in enumerate(batch)}
        idx = self.head
        last = batch[-1]
        while idx <= last:
            if idx in self.dispositions:
                self._finalize_disposition(idx)
            elif idx in outcomes:
                outcome = self._write_item(idx, outcomes.pop(idx))
                self._finalize_write_outcome(idx, outcome)
            else:  # pragma: no cover - バッチ形成の不変条件で到達しない
                raise RuntimeError(f"pipeline lost track of item {idx}")
            idx = self.head

    # --- ASK --------------------------------------------------------------
    def _handle_ask(self) -> None:
        idx = self.ask_pending
        assert idx is not None
        ctx = self.contexts[idx]
        # チェックポイント1相当: resolver 呼び出し前に停止していれば呼ばない。
        if self._stopped():
            raise _PipelineStop()
        self.ask_pending = None
        if not text_is_file(ctx.output_path):
            # flush 直前に既存txtが消えていれば、ダイアログを出さず適格として扱う。
            ctx.decision = OverwriteDecision.OVERWRITE
            self.answered_single.add(idx)
            self.pending_submit.append(idx)
            return
        decision = self.decision_resolver(ctx.output_path)  # 例外は致命的として伝播
        if decision is OverwriteDecision.SKIP:
            self.dispositions[idx] = ("existing_skip", ctx, None)
            return
        ctx.decision = decision
        self.answered_single.add(idx)
        self.pending_submit.append(idx)

    # --- 停止時の残件処理 ---------------------------------------------------
    def _sweep_stop(self) -> None:
        self.result.stopped_at = self.head
        while self.head < self.total:
            idx = self.head
            if idx in self.dispositions:
                self._finalize_disposition(idx, emit_progress=False)
                continue
            if idx in self.contexts:
                # 適格判定済みだが未推論（ASK未回答・投入済み・準備済み含む）は error。
                ctx = self.contexts[idx]
                if idx in self.prepared:
                    self._add_prep_stats(self.prepared.pop(idx))
                self._release_reservation(idx)
                self.result.errors += 1
                self._mark_failed(ctx.image_path)
                self.head = idx + 1
                continue
            # 未到達分は相対パスを計算せずに分類する。
            if idx in self.duplicates:
                # skipped の計上は _finalize_disposition が行う（二重計上しない）。
                fake = ItemContext(index=idx, total=self.total, image_path=self.image_paths[idx],
                                   output_path=self._output_for(self.image_paths[idx]), mode=self.mode)
                self.contexts[idx] = fake
                self.dispositions[idx] = ("duplicate", fake, None)
                self._finalize_disposition(idx, emit_progress=False)
                continue
            output_path = self._output_for(self.image_paths[idx])
            if self.mode is ExistingFileMode.SKIP and text_is_file(output_path):
                self.result.skipped += 1
                self.head = idx + 1
                continue
            if (self.mode is ExistingFileMode.ASK and self.decision_resolver is None
                    and text_is_file(output_path)):
                self.result.skipped += 1
                self.head = idx + 1
                continue
            self.result.errors += 1
            self._mark_failed(self.image_paths[idx])
            self.head = idx + 1

    # --- 致命的例外時の後片付け ---------------------------------------------
    def _fatal_cleanup(self) -> None:
        """保持分を入力順に会計してから例外を伝播する（wrapper が使う）。

        新規の推論は始めない。推論済みで書き切る途中のバッチの残りも、
        未推論の適格件も failed へ寄せるだけに留める。現在 index の
        failed 計上は適格判定側で行い済みのため、ここでは二重に数えない。
        未到達（PENDING）分には触れない。
        """
        while self.head < self.total and (
                self.head in self.dispositions or self.head in self.contexts):
            idx = self.head
            if idx in self._accounted_written:
                # 書込直後に計上済み（ログ例外等で中断した件）。二重計上しない。
                self.head = idx + 1
                continue
            if idx in self._accounted_finalized and idx not in self.dispositions:
                self.head = idx + 1
                continue
            if idx in self.dispositions:
                self._finalize_disposition(idx, emit_progress=False)
                continue
            ctx = self.contexts[idx]
            if idx in self.prepared:
                self._add_prep_stats(self.prepared.pop(idx))
            self._release_reservation(idx)
            self.result.errors += 1
            self._mark_failed(ctx.image_path)
            self.head = idx + 1

    # --- メインループ -------------------------------------------------------
    def run(self) -> list:
        _fatal = False
        try:
            self._run_loop()
        except _PipelineStop:
            self._emit_stop_once()
            self._sweep_stop()
        except BaseException:
            _fatal = True
            raise
        finally:
            if self.executor is not None:
                # 停止・致命的例外では未実行 future を捨てる。正常終了時は全て完了済み。
                stopped = self.result.stopped_at is not None
                self.executor.shutdown(wait=True, cancel_futures=stopped or _fatal)
                self.executor = None
            if self.stats is not None and self.first_submit_at is not None and self.last_collect_at is not None:
                self.stats['preprocess_wall_s'] = max(
                    float(self.stats.get('preprocess_wall_s', 0.0)),
                    self.last_collect_at - self.first_submit_at,
                )
        return self.result.changes

    def _run_loop(self) -> None:
        while self.head < self.total:
            # --- 投入フェーズ ---
            while True:
                if self.pending_submit and self._window_allows():
                    idx = self.pending_submit[0]
                    force = idx in self.answered_single
                    if self._stopped() and not force:
                        raise _PipelineStop()
                    self.pending_submit.popleft()
                    self._submit(idx)
                    continue
                if self.ask_pending is not None:
                    break
                if self.answered_single:
                    # ASK 回答済み件は即時 flush する。後続の適格判定（停止チェックを
                    # 伴う）へ進む前に、この1件の推論・書込を終える。
                    break
                if self.elig_ptr >= self.total:
                    break
                if self.elig_ptr - self.head >= self.gap_cap:
                    break
                if not self._window_allows() and not self.inference_disabled:
                    break
                if self._stopped():
                    raise _PipelineStop()
                idx = self.elig_ptr
                try:
                    outcome = self._eligibility(idx)
                except Exception:
                    # 現在 index の failed 計上は後片付けで入力順に行う
                    # （ここで入れると先行件より前に並んで順序が壊れる）。
                    raise
                self.elig_ptr += 1
                if outcome == "ask":
                    self.ask_pending = idx
                    break
                if outcome == "eligible":
                    if self._stopped():
                        raise _PipelineStop()
                    self._submit(idx)
                # duplicate/existing/error は保持分として次周で処分する。
            # --- 最終処分フェーズ ---
            if self.head in self.dispositions:
                self._finalize_disposition(self.head)
                continue
            if self.ask_pending is not None and self.head == self.ask_pending:
                self._handle_ask()
                continue
            self._collect_done()
            if self.head in self.dispositions:
                self._finalize_disposition(self.head)
                continue
            batch = self._collect_batch()
            if batch and self._flush_allowed(batch):
                self._attempt_infer(batch, force=batch[0] in self.answered_single)
                continue
            if self.futures:
                self._wait_some_checked()
                continue
            if self.pending_submit and self._window_allows():
                continue  # 次周の投入フェーズへ（停止チェックを経由する）
            if batch:
                # flush 条件に当たらないが前進手段がない場合は部分flushで進める。
                self._attempt_infer(batch, force=batch[0] in self.answered_single)
                continue
            if self.elig_ptr < self.total and not self.futures and not self.prepared:
                # ウィンドウが塞がれて前進できない異常系。保持分を処分して先へ進める。
                if self.head in self.dispositions:
                    self._finalize_disposition(self.head)
                    continue
                raise RuntimeError("onnx pipeline made no progress")
            if self.futures:
                self._wait_some_checked()
                continue
            # 残りは保持分だけのはず。先頭から処分する。
            if self.head in self.dispositions:
                self._finalize_disposition(self.head)
                continue
            break


def _pipeline_errorize_remaining(pipeline, batch_indices, cause, disabled_reason) -> None:
    """固定バッチ失敗・後発非対応化の残り処理。

    対象バッチと残りの適格分を推論なしで error 化して会計を閉じる。
    適格判定は最後まで通常どおり行い（重複・既存SKIPは skipped）、
    ASK 対象分はダイアログを出さず error とする。
    """
    pipeline.inference_disabled = True
    pipeline.inference_disabled_reason = disabled_reason or "inference failed"
    for idx in batch_indices:
        if idx >= pipeline.head and idx not in pipeline.dispositions:
            prep = pipeline.prepared.pop(idx, None)
            pipeline.dispositions[idx] = (
                "error", pipeline.contexts[idx], {"cause": cause, "prep": prep})
    for idx in list(pipeline.futures):
        pipeline.futures.pop(idx)
    for idx in list(pipeline.pending_submit):
        pipeline.pending_submit.remove(idx)
    for idx in list(pipeline.prepared):
        prep = pipeline.prepared.pop(idx)
        pipeline.dispositions[idx] = (
            "error", pipeline.contexts[idx], {"cause": cause, "prep": prep})
    for idx in list(pipeline.contexts):
        if idx >= pipeline.head and idx not in pipeline.dispositions:
            pipeline.dispositions[idx] = (
                "error", pipeline.contexts[idx], {"cause": cause, "prep": None})
    pipeline.answered_single.clear()
    pipeline.ask_pending = None
    while pipeline.head < pipeline.total and pipeline.head in pipeline.dispositions:
        pipeline._finalize_disposition(pipeline.head)
    while pipeline.elig_ptr < pipeline.total:
        idx = pipeline.elig_ptr
        outcome = pipeline._eligibility(idx)
        pipeline.elig_ptr += 1
        if outcome == "ask":
            pipeline.ask_pending = None
            pipeline.dispositions[idx] = (
                "error", pipeline.contexts[idx], {"cause": cause, "prep": None})
        if idx in pipeline.dispositions and pipeline.head == idx:
            pipeline._finalize_disposition(idx)
    while pipeline.head < pipeline.total and pipeline.head in pipeline.dispositions:
        pipeline._finalize_disposition(pipeline.head)
    if pipeline.executor is not None:
        pipeline.executor.shutdown(wait=True, cancel_futures=True)
        pipeline.executor = None


def _run_tagging_pipeline(
    *,
    tagger,
    settings,
    image_paths,
    decision_resolver,
    log_gui,
    stop_checker,
    get_string,
    progress_cb,
    failed_paths,
    changes_out,
    stats,
    unsupported_reason=None,
) -> BatchResult:
    """タグ付けパイプラインの入口。process_image_loop からだけ呼ばれる。"""
    pipeline = _TaggingPipeline(
        tagger=tagger, settings=settings, image_paths=image_paths,
        decision_resolver=decision_resolver, log_gui=log_gui,
        stop_checker=stop_checker, get_string=get_string,
        progress_cb=progress_cb, failed_paths=failed_paths,
        changes_out=changes_out, stats=stats,
        unsupported_reason=unsupported_reason,
    )
    try:
        pipeline.run()
        return pipeline.result
    except _PipelineFixedFailure as fixed:
        # 固定バッチ失敗: そのバッチと残りの適格分を推論なしで error 化する。
        try:
            _pipeline_errorize_remaining(pipeline, fixed.batch_indices, fixed.cause, str(fixed.cause))
        except BaseException:
            # 残件処理中の致命的例外も致命的経路へ合流させる。
            try:
                pipeline._fatal_cleanup()
            finally:
                if pipeline.executor is not None:
                    pipeline.executor.shutdown(wait=True, cancel_futures=True)
                    pipeline.executor = None
            raise
        return pipeline.result
    except _PipelineUnsupportedNow as unsupported_now:
        # 後発非対応化: 先行失敗件は通常の推論errorとして残し、残りを一括error化する。
        try:
            _pipeline_errorize_remaining(
                pipeline, unsupported_now.batch_indices, unsupported_now.cause, unsupported_now.reason)
        except BaseException:
            try:
                pipeline._fatal_cleanup()
            finally:
                if pipeline.executor is not None:
                    pipeline.executor.shutdown(wait=True, cancel_futures=True)
                    pipeline.executor = None
            raise
        return pipeline.result
    except BaseException:
        # 致命的例外: 保持分を会計してから伝播する（サマリは出さない）。
        try:
            pipeline._fatal_cleanup()
        finally:
            if pipeline.executor is not None:
                pipeline.executor.shutdown(wait=True, cancel_futures=True)
                pipeline.executor = None
        raise




def process_image_loop(
    tagger: OnnxTagger,
    settings: dict[str, Any],
    image_paths: list[Path],
    decision_resolver: Callable[[Path], OverwriteDecision] | None,
    log_gui: Callable[[str, str], None] | None,
    stop_checker: Callable[[], bool] | None,
    get_string: GetString | None,
    progress_cb: Callable[[int, int], None] | None = None,
    failed_paths: list[Path] | None = None,
    changes_out: list[FileChange] | None = None,
    stats: dict[str, Any] | None = None,
    force_legacy: bool = False,
) -> list[FileChange]:
    """設定に従って画像へタグを付け、既存 .txt の扱いを EXISTING_FILE_MODE で分岐する。

    `decision_resolver` は ASK モードのときだけ呼ばれる（spec.md 1.2節）。ASK 以外の
    モードでは、既存ファイル検出時にワーカースレッドから GUI への往復は一切発生しない。

    戻り値: 実際に書き換えたファイルの FileChange リスト。呼び出し側はこれを1つの
    Undo エントリ（CompositeUndoAction）にまとめる（design.md 4.4節）。

    `progress_cb(done, total)` は全体で最大 constants.PROGRESS_SIGNAL_BUDGET 回
    ＋最後の N/N（完了）だけ呼ぶ。REQ-C4: 発行は各アイテムの処理が終わってから
    （処理前ではない）。

    `changes_out` を渡すと、書き込みごとに FileChange がそこへも積まれる。致命的例外で
    ループが中断しても、ワーカーが処理済み分の Undo 情報を emit できるようにするため
    （REQ-C1）。

    REQ-3.1: 反復・進捗・停止・既存ファイル判定・失敗収集・サマリ集計・FileChange 収集は
    `batch_runner.run_batch()` に集約し、ここは「1 枚生成して書く」処理だけを持つ。
    """

    def core_log_gui(message: str, color: str = "black") -> None:
        if log_gui:
            log_gui(message, color)

    _get_string_internal = get_string if get_string else _get_string
    mode: ExistingFileMode = settings.get('EXISTING_FILE_MODE', ExistingFileMode.ASK)

    # 計測フック（既定では使わない）。キーの初期化はループ側の責務とし、値は秒。
    # legacy（直列）経路では eligibility/preprocess は未計測（0）として残す。
    if stats is not None:
        stats.setdefault('eligibility_s', 0.0)
        stats.setdefault('load_s', 0.0)
        stats.setdefault('preprocess_worker_s', 0.0)
        stats.setdefault('preprocess_wall_s', 0.0)
        stats.setdefault('inference_s', 0.0)
        stats.setdefault('postprocess_s', 0.0)
        stats.setdefault('write_s', 0.0)
        stats.setdefault('halved', False)
        stats.setdefault('inference_errors', 0)
        stats.setdefault('final_cap', 1)

    def index_str(context: ItemContext) -> str:
        return f"[{context.index+1}/{context.total}]"

    def on_item_start(context: ItemContext) -> None:
        # REQ-3.7: 相対パス計算は各ループ側に残す。入力ディレクトリ外のパスでは
        # 現行どおり relative_to の例外になり、既存ファイル判定より前に評価される。
        context.relative_path = context.image_path.relative_to(settings['INPUT_DIR'])

    def on_existing_skip(context: ItemContext) -> None:
        log_dbg(_get_string_internal(
            "TaggerCore", "Tag_Output_Skipped_Existing_File",
            current_index_str=index_str(context), relative_path=str(context.relative_path)))

    def on_duplicate_skip(context: ItemContext) -> None:
        # REQ-C5: 同じ .txt を共有する画像（a.png と a.jpg 等）。黙って処理済みに
        # しないよう、理由をユーザーに見える形で出す。
        log_dbg(f"tagging: {context.image_path} shares {context.output_path.name} with an "
                f"earlier image in this batch; skipping it.")
        core_log_gui(_get_string_internal(
            "TaggerCore", "Tag_Skipped_Duplicate_Output",
            current_index_str=index_str(context), output_path_name=context.output_path.name), "orange")

    def on_stop() -> None:
        core_log_gui(_get_string_internal("TaggerCore", "Tagging_Process_Aborted_By_User"), "red")
        log_dbg(_get_string_internal("TaggerCore", "Tagging_Process_Aborted_By_User_Debug"))

    def process_item(context: ItemContext) -> ItemOutcome:
        image_path = context.image_path
        output_path = context.output_path
        relative_path = context.relative_path
        current_index_str = index_str(context)
        # ルーチンの「処理中」表示は GUI へ流さず debug log のみ（issue #10）。GUI は progress_cb 経由。
        log_dbg(_get_string_internal("TaggerCore", "Processing_Image", current_index_str=current_index_str, relative_path=str(relative_path)))

        _load_start = perf_counter()
        try:
            # REQ-B2: 読み取りも書き込みと同じ正本の長パス変換を通す（260文字超・UNC）。
            with Image.open(long_path_str(image_path)) as opened_image:
                # REQ-A5: VLM 経路と同じく EXIF Orientation を適用してから推論する
                # （横向きのまま推論して黙って精度が落ちるのを防ぐ）。alpha は
                # exif_transpose 後も保持されるので、モデル側の合成にそのまま渡せる。
                image = ImageOps.exif_transpose(opened_image)
        except Exception as e:
            log_dbg(_get_string_internal("TaggerCore", "Image_Load_Failed", current_index_str=current_index_str, relative_path=str(relative_path), type_e_name=type(e).__name__, e=str(e)))
            core_log_gui(_get_string_internal("TaggerCore", "Image_Load_Failed_Short", current_index_str=current_index_str, relative_path_name=relative_path.name), "red")
            if stats is not None:
                stats['load_s'] = float(stats.get('load_s', 0.0)) + (perf_counter() - _load_start)
            return ItemOutcome.error()
        if stats is not None:
            stats['load_s'] = float(stats.get('load_s', 0.0)) + (perf_counter() - _load_start)

        _infer_start = perf_counter()
        try:
            results = tagger.infer_batch(
                images=[image],
                thresholds=settings['TAG_THRESHOLDS'],
                max_tags=settings['MAX_TAGS_PER_CATEGORY'],
            )
        except Exception as e:
            log_dbg(_get_string_internal("TaggerCore", "Tag_Inference_Failed", current_index_str=current_index_str, relative_path=str(relative_path), type_e_name=type(e).__name__, e=str(e)))
            core_log_gui(_get_string_internal("TaggerCore", "Tag_Inference_Failed_Short", current_index_str=current_index_str, relative_path_name=relative_path.name), "red")
            if stats is not None:
                stats['inference_s'] = float(stats.get('inference_s', 0.0)) + (perf_counter() - _infer_start)
                stats['inference_errors'] = int(stats.get('inference_errors', 0)) + 1
            return ItemOutcome.error()
        if stats is not None:
            stats['inference_s'] = float(stats.get('inference_s', 0.0)) + (perf_counter() - _infer_start)

        _write_start = perf_counter()
        try:
            return _write_tag_outcome(
                results=results, tagger=tagger, settings=settings,
                output_path=output_path, existed=context.existed,
                decision=context.decision, mode=context.mode,
                current_index_str=current_index_str, relative_path=relative_path,
                core_log_gui=core_log_gui, _get_string_internal=_get_string_internal,
            )
        finally:
            if stats is not None:
                stats['write_s'] = float(stats.get('write_s', 0.0)) + (perf_counter() - _write_start)

    _unsupported_reason = getattr(tagger, "unsupported_reason", None)
    _fixed_dim = getattr(tagger, "input_batch_dim", None)
    if stats is not None:
        if _unsupported_reason:
            stats['final_cap'] = 0
        elif isinstance(_fixed_dim, int) and not isinstance(_fixed_dim, bool) and _fixed_dim > 0:
            stats['final_cap'] = _fixed_dim
    if _unsupported_reason or (not force_legacy and _pipeline_compatible(tagger)):
        _pipe_result = _run_tagging_pipeline(
            tagger=tagger, settings=settings, image_paths=image_paths,
            decision_resolver=decision_resolver, log_gui=log_gui,
            stop_checker=stop_checker, get_string=_get_string_internal,
            progress_cb=progress_cb, failed_paths=failed_paths,
            changes_out=changes_out, stats=stats,
            unsupported_reason=str(_unsupported_reason) if _unsupported_reason else None,
        )
        core_log_gui(_get_string_internal(
            "TaggerCore", "Batch_Summary",
            written=_pipe_result.written, appended=_pipe_result.appended, skipped=_pipe_result.skipped,
            unchanged=_pipe_result.unchanged, errors=_pipe_result.errors, total=_pipe_result.total), "blue")
        return _pipe_result.changes

    result = run_batch(
        image_paths,
        mode=mode,
        output_path_for=lambda path: Path(os.path.splitext(str(path))[0] + ".txt"),
        process_item=process_item,
        decision_resolver=decision_resolver,
        stop_checker=stop_checker,
        progress_cb=progress_cb,
        failed_paths=failed_paths,
        on_item_start=on_item_start,
        on_existing_skip=on_existing_skip,
        on_duplicate_skip=on_duplicate_skip,
        on_stop=on_stop,
        # REQ-C4: 進捗は各アイテムの処理が終わってから発行する（現行の「処理前」から
        # 意図的に変更。§2.3）。停止チェックの順序自体は変えない。
        progress_after_item=True,
        changes_out=changes_out,
    )
    core_log_gui(_get_string_internal(
        "TaggerCore", "Batch_Summary",
        written=result.written, appended=result.appended, skipped=result.skipped,
        unchanged=result.unchanged, errors=result.errors, total=result.total), "blue")
    return result.changes

def filter_tags_by_solo_rule(
    tag_result: TagResult,
    tagger: OnnxTagger,
    enable_solo_limit: bool
) -> tuple[list[TagPrediction], set[str]]:
    """
    if solo tag is available.    
    Returns:
        (final_tags, all_series_tags)
    """
    general_tags = [pred for pred in tag_result.tags if pred.category == TagCategory.GENERAL]
    character_tags = [pred for pred in tag_result.tags if pred.category == TagCategory.CHARACTER]
    # Everything else (rating / copyright / style / artist / meta / model / quality / year) is
    # untouched by the solo rule - it only ever trims character tags. Dropping these here
    # would make the per-category thresholds / max-tag limits have no effect on output.
    other_tags = [pred for pred in tag_result.tags
                  if pred.category not in (TagCategory.GENERAL, TagCategory.CHARACTER)]
    solo_tag_found = any(pred.name.lower() == "solo" for pred in general_tags)
    all_series_tags: set[str] = set()
    final_tags: list[TagPrediction]

    # if solo tag is available, and a character tag exists
    if enable_solo_limit and solo_tag_found and character_tags:
        # Only keep the character tag with the highest score.
        character_tags.sort(key=lambda pred: pred.score, reverse=True)
        best_character_tag = character_tags[0]

        # get series tags from the best character tag
        char_meta = tagger.tag_meta_lookup.get(best_character_tag.name)
        if char_meta and char_meta.ips:
            all_series_tags.update(char_meta.ips)

        final_tags = general_tags + [best_character_tag] + other_tags
    else:
        # if solo tag not found
        for char_pred in character_tags:
            char_meta = tagger.tag_meta_lookup.get(char_pred.name)
            if char_meta and char_meta.ips:
                all_series_tags.update(char_meta.ips)

        final_tags = general_tags + character_tags + other_tags

    return final_tags, all_series_tags

def main(decision_resolver: Callable[[Path], OverwriteDecision] | None = None, log_gui: Callable[[str, str], None] | None = None, stop_checker: Callable[[], bool] | None = None, get_string: GetString | None = None):
    start_time = perf_counter()
    
    def core_log_gui(message: str, color: str = "black") -> None:
        if log_gui:
            log_gui(message, color)

    _get_string_internal = get_string if get_string else _get_string
    log_dbg(_get_string_internal("TaggerCore", "Info_Tagging_Core_Main_Start"))

    try:
        assert CONFIG_PATH.is_file(), _get_string_internal("TaggerCore", "Config_File_NotFound", CONFIG_PATH=str(CONFIG_PATH))
        # REQ-D1(b): `load_settings` へ渡すパーサは補間なしに揃える（`%` を含む
        # パスが InterpolationSyntaxError にならないように）。
        config = configparser.ConfigParser(interpolation=None)
        config.read(CONFIG_PATH, encoding='utf-8')
    except Exception as e:
        log_dbg(_get_string_internal("TaggerCore", "Fatal_Error_Config_Load_Failed", type_e_name=type(e).__name__, e=str(e)))
        core_log_gui(_get_string_internal("TaggerCore", "Fatal_Error_Config_Load_Failed_GUI"), "red")
        return

    app_settings = load_settings(config)

    tagger, settings_dict = setup_tagger_from_settings(app_settings, _get_string_internal)
    if not tagger or not settings_dict:
        core_log_gui(_get_string_internal("TaggerCore", "Error_Tagger_Init_Failed_GUI"), "red")
        return

    # 実効provider表示と非対応理由の表示・未検証化（ワーカー経路と同じ扱い）。
    try:
        _on_gpu = (tagger.session.get_providers() or [""])[0] == "CUDAExecutionProvider"
    except Exception:
        _on_gpu = False
    core_log_gui(_get_string_internal(
        "Workers", "TaggerThreadWorker_Provider_Gpu" if _on_gpu else "TaggerThreadWorker_Provider_Cpu"),
        "green" if _on_gpu else "black")
    _unsupported_reason = getattr(tagger, "unsupported_reason", None)
    if _unsupported_reason:
        core_log_gui(str(_unsupported_reason), "orange")
        try:
            from app_settings import update_model_verification_status
            if not update_model_verification_status(app_settings.model.model_id, False, _get_string_internal):
                log_dbg("main: model unverified update failed: save_config returned False")
        except Exception as e:
            log_dbg(f"main: model unverified update failed: {e}")

    image_paths = get_image_paths_recursive(settings_dict['INPUT_DIR'])
    if not image_paths:
        log_dbg(_get_string_internal("TaggerCore", "Warning_No_Image_Files_Found_In_Dir", INPUT_DIR=str(settings_dict['INPUT_DIR'])))
        core_log_gui(_get_string_internal("TaggerCore", "Warning_No_Image_Files_Found_GUI"), "orange")
        return

    core_log_gui(_get_string_internal("TaggerCore", "Total_Image_Files_Found", count=len(image_paths)), "blue")
    
    try:
        process_image_loop(tagger, settings_dict, image_paths, decision_resolver, log_gui, stop_checker, _get_string_internal)
    finally:
        # 実行中に後発非対応化された場合の理由表示・未検証化（致命的例外時も含む）。
        # 推論未実施で非対応化しなかった場合は行わない。
        _late_reason = getattr(tagger, "unsupported_reason", None)
        if _late_reason and not _unsupported_reason:
            core_log_gui(str(_late_reason), "orange")
            try:
                from app_settings import update_model_verification_status
                if not update_model_verification_status(app_settings.model.model_id, False, _get_string_internal):
                    log_dbg("main: late unsupported unverified update failed: save_config returned False")
            except Exception as e:
                log_dbg(f"main: late unsupported unverified update failed: {e}")

    end_time = perf_counter()
    log_dbg(_get_string_internal("TaggerCore", "Total_Processing_Time", time=f"{end_time - start_time:.2f}"))
    core_log_gui(_get_string_internal("TaggerCore", "Tagging_Process_Complete"), "green")

if __name__ == "__main__":
    main()


class TargetMode(Enum):
    """タグ付け対象の選択方針。"""
    ALL = auto()          # 全画像
    UNPROCESSED = auto()  # .txt が存在しない画像のみ
    FAILED = auto()       # 失敗リストとの積集合
    SELECTED = auto()     # 選択中の1件のみ


TARGET_MODE_MAP: dict[str, TargetMode] = {
    "ALL": TargetMode.ALL,
    "UNPROCESSED": TargetMode.UNPROCESSED,
    "FAILED": TargetMode.FAILED,
    "SELECTED": TargetMode.SELECTED,
}


def parse_target_mode(raw: str, get_string: GetString | None = None) -> TargetMode:
    """文字列を TargetMode に変換する。不正値は ALL にフォールバックする。"""
    mode = TARGET_MODE_MAP.get(str(raw).strip().upper())
    if mode is None:
        _get_string_internal = get_string if get_string else _get_string
        log_dbg(_get_string_internal("TaggerCore", "Invalid_Target_Mode_Debug", raw=raw))
        return TargetMode.ALL
    return mode


def filter_target_images(
    paths: Sequence[Path],
    mode: TargetMode,
    failed_paths: Sequence[Path] = (),
    selected: Path | None = None,
) -> list[Path]:
    """TargetMode に従って対象画像を絞り込む純粋関数。

    - ALL: そのまま返す。
    - UNPROCESSED: `.txt` が存在しないものだけ返す（空ファイルも処理済み扱い）。
    - FAILED: failed_paths との積集合を入力順で返す。
    - SELECTED: selected が入力内にあれば `[selected]`、なければ `[]`。
    """
    if mode is TargetMode.UNPROCESSED:
        return [p for p in paths if not p.with_suffix(".txt").is_file()]
    if mode is TargetMode.FAILED:
        failed_set = set(failed_paths)
        return [p for p in paths if p in failed_set]
    if mode is TargetMode.SELECTED:
        if selected is not None and selected in paths:
            return [selected]
        return []
    return list(paths)
