"""ImageTaggerGUI 側の Florence-2 captioner アダプタ。

エンジン（tagger_engine.captioner）の build_captioner を使い、アプリ側の責務
（設定解決、バッチループ、既存キャプション結合、GUI ログ・進捗・停止の接続）
だけをここに残す。
"""
from __future__ import annotations

import os
import traceback
from collections.abc import Callable
from pathlib import Path
from typing import Any

from tagger_engine.captioner import build_captioner
from tagger_engine.text_io import atomic_write_text, long_path_str, read_text

import constants
from app_settings import AppSettings
from batch_runner import ItemContext, ItemOutcome, run_batch
from batch_types import ExistingFileMode, FileChange, OverwriteDecision
from tagging_core import parse_existing_file_mode
from utils import GetString, log_dbg

# 依存不足を worker が「モデル破損」と誤判定しないための可用性フラグ。
# 推論・tokenizer 処理そのものは tagger_engine.captioner が持つ。
try:
    import onnxruntime as ort  # type: ignore
except (ImportError, OSError):
    ort = None
try:
    from tokenizers import Tokenizer  # type: ignore
except (ImportError, OSError):
    Tokenizer = None
try:
    import numpy as np  # type: ignore
except (ImportError, OSError):
    np = None
try:
    from PIL import Image, ImageOps
except (ImportError, OSError):
    Image = None
    ImageOps = None

_get_string: GetString = lambda section, key, **kwargs: str(key)
_last_setup_failure: tuple[str | None, str | None] = (None, None)


def captioner_dependencies_missing() -> bool:
    """Return True when a library required by the engine captioner is unavailable."""
    return any(item is None for item in (ort, Tokenizer, np, Image, ImageOps))


def take_last_setup_failure() -> tuple[str | None, str | None]:
    """Consume the last captioner build failure as (kind, reason)."""
    global _last_setup_failure
    failure = _last_setup_failure
    _last_setup_failure = (None, None)
    return failure


def setup_captioner_from_settings(app_settings: AppSettings, get_string: GetString | None) -> tuple[Any | None, dict[str, Any]]:
    """Resolve app settings and build the engine captioner for the selected model."""
    global _last_setup_failure
    _last_setup_failure = (None, None)
    _get_string_internal = get_string if get_string else _get_string
    try:
        model_id = app_settings.model.model_id
        result = build_captioner(
            model_id,
            constants.MODELS_DIR,
            onnx_threads=app_settings.behavior.onnx_threads,
            resource_root=constants.MODELS_RESOURCE_DIR,
            get_string=_get_string_internal,
            base_dir=constants.WRITABLE_BASE_DIR,
        )
        if result.captioner is None:
            _last_setup_failure = (result.kind, result.reason)
            log_dbg(
                "setup_captioner_from_settings: model_id="
                f"{model_id} is not a usable captioner entry ({result.kind}): {result.reason}")
            return None, {}

        settings_dict: dict[str, Any] = {
            "INPUT_DIR": Path(app_settings.paths.input_dir),
            "TASK": app_settings.caption.task,
            "EXISTING_FILE_MODE": parse_existing_file_mode(app_settings.behavior.existing_file_mode, _get_string_internal),
            "CAPTION_PLACEMENT": app_settings.caption.placement,
        }
        return result.captioner, settings_dict
    except Exception as e:
        _last_setup_failure = ("error", f"{type(e).__name__}: {e}")
        log_dbg(f"Error during Captioner initialization: {type(e).__name__}: {e}")
        log_dbg(f"Traceback: {traceback.format_exc()}")
        return None, {}


def caption_already_present(existing: str, caption: str) -> bool:
    """既存内容に、追加しようとするキャプションと完全一致する塊があるか（REQ-C6）。

    `vlm_persistence.caption_already_present`（改行区切り）の Florence 版。こちらは
    `combine_caption` が ", " で連結するため、", " を境界とした contiguous な完全一致
    だけを見る（意味的・表現的な類似は判定しない。既存の読み方は変えない）。
    再実行のたびに同じ文が増える（"cap" → "cap, cap" → …）のを止めるのが目的。
    """
    target_parts = [part.strip() for part in caption.strip().split(",")]
    if not any(target_parts):
        return True
    existing_parts = [part.strip() for part in existing.strip().strip(",").split(",")]
    width = len(target_parts)
    return any(
        existing_parts[start:start + width] == target_parts
        for start in range(len(existing_parts) - width + 1)
    )


def combine_caption(existing: str, caption: str, placement: str) -> str:
    """生成キャプションを既存内容と組み合わせる（2026-08-31 ユーザー要望）。

    danbooru タグ＋自然言語を1つの .txt に同居させるモデルがあるため、上書き以外に
    「前に追加」「後に追加」が要る。区切りは学習用キャプションの慣習に合わせて ", "。
    既存が空なら生成文のみ、生成文が空なら既存のみを返す。

    REQ-C6: APPEND／PREPEND では、既に同じキャプションが入っていれば既存をそのまま
    返す（再実行しても内容が増えない。VLM の `caption_already_present` と同じ考え方）。
    """
    existing = existing.strip().strip(",").strip()
    caption = caption.strip()
    if not existing:
        return caption
    if not caption:
        # 生成文が空なら、OVERWRITE でも既存を残す（空文字で潰さない）。docstring どおり。
        return existing
    if placement == "OVERWRITE":
        return caption
    if caption_already_present(existing, caption):
        # 同じキャプションを再実行しても増やさない（新規タグ無しのタガーと同じ振る舞い）。
        return existing
    if placement == "PREPEND":
        return f"{caption}, {existing}"
    return f"{existing}, {caption}"


def process_caption_loop(
    captioner: Any,
    settings: dict[str, Any],
    image_paths: list[Path],
    decision_resolver: Callable[[Path], OverwriteDecision] | None,
    log_gui: Callable[[str, str], None] | None,
    stop_checker: Callable[[], bool] | None,
    get_string: GetString | None,
    progress_cb: Callable[[int, int], None] | None = None,
    failed_paths: list[Path] | None = None,
    changes_out: list[FileChange] | None = None,
) -> list[FileChange]:
    """Captioner counterpart of tagging_core.process_image_loop.

    既存ファイルの扱い（ASK / OVERWRITE / SKIP / APPEND）は「そのファイルに書くか」
    だけを決める。実際にどう書くか — 生成キャプションを既存内容の前に入れるか、後ろに
    足すか、丸ごと置き換えるか — は CAPTION_PLACEMENT が担当する（combine_caption）。

    REQ-3.1: 反復・進捗・停止・既存ファイル判定・失敗収集・サマリ集計・FileChange 収集は
    `batch_runner.run_batch()` に集約し、ここは「1 枚生成して書く」処理だけを持つ。
    ASK の決定は SKIP かどうかにしか使わない（結合は placement のみで決まる現行挙動）。

    `changes_out` を渡すと、書き込みごとに FileChange がそこへも積まれる（REQ-C1）。
    """

    def core_log_gui(message: str, color: str = "black") -> None:
        if log_gui:
            log_gui(message, color)

    _get_string_internal = get_string if get_string else _get_string
    mode: ExistingFileMode = settings.get("EXISTING_FILE_MODE", ExistingFileMode.ASK)
    placement: str = settings.get("CAPTION_PLACEMENT", "OVERWRITE")
    # 「既存ファイルの扱い」で APPEND（＝常に追記）を選んでいるのに、キャプション挿入位置が
    # 既定の OVERWRITE のままだと、combine_caption が既存キャプションを丸ごと捨ててしまう
    # （PR#16 レビュー指摘: ラベルは「追記」なのに実際は上書き）。矛盾する組み合わせでは
    # 明示的な「追記」意図を優先し、既存内容を壊さない APPEND として扱う。PREPEND は尊重。
    if mode is ExistingFileMode.APPEND and placement == "OVERWRITE":
        placement = "APPEND"
    task_key = settings.get("TASK", captioner.config.default_task)
    task_prompt = captioner.config.tasks.get(task_key, captioner.config.tasks.get(captioner.config.default_task, "Describe with a paragraph what is shown in the image."))

    def index_str(context: ItemContext) -> str:
        return f"[{context.index+1}/{context.total}]"

    def on_item_start(context: ItemContext) -> None:
        # REQ-3.7: 相対パス計算は各ループ側に残す（入力ディレクトリ外では現行どおり
        # relative_to の例外になる）。
        context.relative_path = context.image_path.relative_to(settings["INPUT_DIR"])

    def on_existing_skip(context: ItemContext) -> None:
        log_dbg(_get_string_internal(
            "TaggerCore", "Tag_Skipped_Existing_File_Short",
            current_index_str=index_str(context), output_path_name=context.output_path.name))

    def on_duplicate_skip(context: ItemContext) -> None:
        # REQ-C5: 同じ .txt を共有する画像は、理由を出してスキップする。
        log_dbg(f"caption: {context.image_path} shares {context.output_path.name} with an "
                f"earlier image in this batch; skipping it.")
        core_log_gui(_get_string_internal(
            "TaggerCore", "Tag_Skipped_Duplicate_Output",
            current_index_str=index_str(context), output_path_name=context.output_path.name), "orange")

    def on_stop() -> None:
        core_log_gui(_get_string_internal("TaggerCore", "Tagging_Process_Aborted_By_User"), "red")

    def process_item(context: ItemContext) -> ItemOutcome:
        image_path = context.image_path
        output_path = context.output_path
        relative_path = context.relative_path
        current_index_str = index_str(context)

        # ルーチンの「処理中」表示は GUI へ流さず debug log のみ（issue #10）。GUI は progress_cb 経由。
        log_dbg(_get_string_internal("TaggerCore", "Processing_Image", current_index_str=current_index_str, relative_path=str(relative_path)))

        try:
            # REQ-B2: 画像の読み取りも正本の長パス変換を通す。
            with open(long_path_str(image_path), "rb") as f:
                with Image.open(f) as opened_image:
                    # alpha を落とさずに保持し、EXIF 回転と背景合成はエンジンの
                    # captioner 前処理へ任せる（REQ-A5 / A9）。
                    image = opened_image.copy()
        except Exception as e:
            log_dbg(f"Caption image load failed for {relative_path}: {type(e).__name__}: {e}")
            core_log_gui(_get_string_internal("TaggerCore", "Image_Load_Failed_Short", current_index_str=current_index_str, relative_path_name=relative_path.name), "red")
            return ItemOutcome.error()

        try:
            caption, cancelled = captioner.generate(image, task_prompt, stop_checker)
        except Exception as e:
            log_dbg(f"Caption generation failed for {relative_path}: {type(e).__name__}: {e}")
            core_log_gui(_get_string_internal("TaggerCore", "Tag_Inference_Failed_Short", current_index_str=current_index_str, relative_path_name=relative_path.name), "red")
            return ItemOutcome.error()

        if cancelled:
            # Stop was pressed mid-decode: `caption` is a truncated fragment. Writing it
            # would replace a good caption with a broken one, so abandon this image and
            # leave the loop - the outer stop check would end it on the next pass anyway.
            log_dbg(f"Caption generation cancelled for {relative_path}; not writing a partial caption.")
            core_log_gui(_get_string_internal("TaggerCore", "Caption_Cancelled_Short", current_index_str=current_index_str, relative_path_name=relative_path.name), "orange")
            return ItemOutcome.abort()

        if not caption.strip():
            # 生成が空文字を返した（モデルの不具合・極端な画像など）。OVERWRITE だと
            # combine_caption が空文字をそのまま返し、既存キャプションを空ファイルで
            # 潰してしまう。新規側でも中身のない .txt を作って「生成済み」に見せてしまう。
            # 失敗扱いにして触らない（PR#16 レビュー指摘: coderabbit）。
            log_dbg(f"Caption generation returned empty text for {relative_path}; leaving the file untouched.")
            core_log_gui(_get_string_internal("TaggerCore", "Caption_Empty_Short", current_index_str=current_index_str, relative_path_name=relative_path.name), "orange")
            return ItemOutcome.error()

        previous_content: str | None = None
        # REQ-B2: 存在判定も長パス変換を通す（誤って新規扱いにしない）。
        if Path(long_path_str(output_path)).is_file():
            try:
                # REQ-B2 / REQ-B4: 長パス変換と BOM 除去を通す。
                previous_content = read_text(output_path, encoding="utf-8-sig")
            except Exception as e:
                # 既存だが読めないファイルはここで previous_content=None のまま書くと
                # 「元は存在しなかった」と undo に誤認され、undo でファイルごと削除して
                # 原本を破壊する（PR#16 レビュー指摘）。OVERWRITE でも同じ undo 経由の
                # 破壊が起きるので placement を問わず触らずスキップする。
                log_dbg(f"caption: 既存ファイルの読み込みに失敗したためスキップします {output_path.name}: {type(e).__name__}: {e}")
                core_log_gui(_get_string_internal("TaggerCore", "Save_Failed_Short", current_index_str=current_index_str, output_path_name=output_path.name), "red")
                return ItemOutcome.error()

        new_content = combine_caption(previous_content or "", caption, placement)
        was_append = placement != "OVERWRITE" and previous_content is not None
        if previous_content is not None and new_content == previous_content:
            # 内容が変わらないなら mtime も変えない。ルーチン結果なので GUI へは出さず debug log のみ（issue #10）。
            log_dbg(_get_string_internal("TaggerCore", "Log_No_New_Tags", current_index_str=current_index_str, file_name=output_path.name))
            return ItemOutcome.unchanged()

        try:
            # REQ-2.3: 一時ファイル + os.replace で原子的に書く（REQ-2.7 の (iii) 段）。
            atomic_write_text(output_path, new_content, fsync=False, verify=False)
        except Exception as e:
            log_dbg(f"Caption save failed for {output_path.name}: {type(e).__name__}: {e}")
            core_log_gui(_get_string_internal("TaggerCore", "Save_Failed_Short", current_index_str=current_index_str, output_path_name=output_path.name), "red")
            return ItemOutcome.error()

        # ルーチンの出力成功は GUI へ流さず debug log のみ（issue #10）。
        log_dbg(_get_string_internal("TaggerCore", "Tag_Output_Success", current_index_str=current_index_str, output_path_name=output_path.name))

        change = FileChange(
            path=output_path, previous_content=previous_content,
            new_content=new_content, was_append=was_append)
        return ItemOutcome.written(change)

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
        # REQ-C4: 進捗は各アイテムの処理が終わってから発行する（意図的変更、§2.3）。
        progress_after_item=True,
        changes_out=changes_out,
    )
    core_log_gui(_get_string_internal(
        "TaggerCore", "Batch_Summary",
        written=result.written, appended=result.appended, skipped=result.skipped,
        unchanged=result.unchanged, errors=result.errors, total=result.total), "blue")
    return result.changes
