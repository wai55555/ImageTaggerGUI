"""tagger-engine pipeline: preprocessing pool + single-session batch inference.

コーディネータ（呼び出し側のワーカースレッド）で適格判定・回収・推論・
最終処分を行う。進捗・停止・書込はコールバックで受け、コールバックは
コーディネータスレッドから呼ばれる。前処理ワーカーはエンジン側が所有し、
実行終了時に必ず閉じる。
"""
from __future__ import annotations

import inspect
from collections import deque
from collections.abc import Callable
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor
from concurrent.futures import wait as _futures_wait
from dataclasses import dataclass, field
from pathlib import Path
from time import perf_counter
from typing import Any

from .core import (
    PreparedItem,
    TagResult,
    _normalize_onnx_threads,
    _tensor_bytes_estimate,
    log_dbg,
    resolve_batch_workers,
)
from .providers import classify_provider

PROGRESS_SIGNAL_BUDGET = 200


def _progress_step_for(total: int, budget: int = PROGRESS_SIGNAL_BUDGET) -> int:
    if total <= 0:
        return 1
    return max(1, -(-total // max(1, budget)))


@dataclass
class EngineItemContext:
    """1件ぶんの文脈。書込コールバックへそのまま渡される。"""
    index: int
    total: int
    image_path: Path
    output_path: Path
    mode: str = "overwrite"
    existed: bool = False
    decision: str | None = None
    relative_path: Any = None


@dataclass(frozen=True)
class ItemStatus:
    """1ページ分の最終状態。status は success 系と区別できる語彙で返す。"""
    index: int
    path: Path
    status: str  # written / unchanged / corrupt / error / skipped_duplicate / skipped_existing / cancelled
    reason: str = ""


@dataclass
class PipelineResult:
    """パイプライン1回分の集計とページ単位の状態。"""
    total: int
    changes: list = field(default_factory=list)
    failed: list = field(default_factory=list)
    items: list = field(default_factory=list)
    written: int = 0
    skipped: int = 0
    unchanged: int = 0
    errors: int = 0
    stopped_at: int | None = None
    effective_batch: int = 0
    effective_workers: int = 0

    @property
    def appended(self) -> int:
        return sum(1 for change in self.changes if getattr(change, "was_append", False))


@dataclass
class PipelineHooks:
    """呼び出し側が注入する結線。書込・ダイアログ・既存判定はアプリ側の責務。

    フック契約:
    - 全フックはコーディネータスレッドから直列に呼ばれる（スレッドセーフな
      共有状態は呼び出し側の責務。エンジン内部状態は触らないこと）。
    - ``write_fn(ctx, tag_result, account)`` は書込完了後に ``account(change)``
      を最大1回呼んでよい（二重呼出しは無視される）。戻り値の kind は
      "written" / "unchanged" / "error" のいずれか。未知の kind は error 扱い。
      通常の例外はその1件の error として会計される（MemoryError と
      BaseException は致命的経路へ伝播する）。
    - ``progress_cb`` は最終処分後に予算間引きで呼ばれる（コーディネータ
      スレッド）。例外は致命的として伝播するが、計上済み件は二重計上しない。
    - ``resolve_ask_fn`` は ASK flush 時点でのみ呼ばれる。戻り値は
      "skip" / "overwrite" / "append"。
    """
    output_path_for: Callable[[Path], Path]
    relative_path_for: Callable[[Path], Any]
    exists_fn: Callable[[Path], bool]
    write_fn: Callable[[EngineItemContext, TagResult, Callable[[Any], None]], tuple[str, Any]]
    mode: str = "overwrite"  # ask / overwrite / skip / append
    ask_target_fn: Callable[[Path], bool] | None = None
    resolve_ask_fn: Callable[[Path], str | None] | None = None  # "skip" / "overwrite" / "append"
    log_fn: Callable[[str, str], None] | None = None
    localize: Callable[..., str] | None = None
    on_accounted: Callable[[Any], None] | None = None
    # 重複判定のキー比較を大文字小文字無視にするか（txt衝突対策の既定は True）。
    # 結果列API（collect_tag_results）は入力キーそのもので判定するため False を渡す。
    duplicate_casefold: bool = True


def _duplicate_indices(image_paths, output_path_for, *, casefold: bool = True) -> dict[int, int]:
    first_seen: dict[str, int] = {}
    duplicates: dict[int, int] = {}
    for index, image_path in enumerate(image_paths):
        key = str(output_path_for(image_path))
        if casefold:
            key = key.casefold()
        first = first_seen.setdefault(key, index)
        if first != index:
            duplicates[index] = first
    return duplicates


@dataclass
class _WriteOutcome:
    kind: str
    change: Any = None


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

    tagger_plugin_sentinel = object()
    # prepare_one / infer_prepared_scores are called with one positional arg.
    for method in ("prepare_one", "infer_prepared_scores"):
        try:
            inspect.signature(getattr(tagger, method)).bind(tagger_plugin_sentinel)
        except (TypeError, ValueError):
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

    def __init__(self, *, tagger, image_paths, thresholds, max_tags,
                 batch_setting, workers_setting, onnx_threads_setting, hooks,
                 progress_cb, stop_checker, failed_paths, stats, unsupported_reason=None):
        self.tagger = tagger
        self.hooks = hooks
        self.thresholds = thresholds
        self.max_tags = max_tags
        self.image_paths = list(image_paths)
        self.decision_resolver = hooks.resolve_ask_fn
        self.log_gui_cb = hooks.log_fn
        self.stop_checker = stop_checker
        self.get_string_fn = hooks.localize if hooks.localize else (lambda section, key, **kw: str(key))
        self.progress_cb = progress_cb
        self.failed_paths = failed_paths
        self.changes_out = None  # 外部リストへの追記は on_accounted フック経由で行う
        self.stats = stats
        if hooks.mode not in ("ask", "overwrite", "skip", "append"):
            raise ValueError(f"unknown pipeline mode: {hooks.mode!r}")
        self.mode: str = hooks.mode
        self.total = len(self.image_paths)
        self.step = _progress_step_for(self.total) if self.total else 1
        self.result = PipelineResult(total=self.total)
        self.duplicates = _duplicate_indices(self.image_paths, self._output_for,
                                             casefold=hooks.duplicate_casefold)
        self.seen_failed: set[Path] = set(failed_paths or ())

        self.contexts: dict[int, EngineItemContext] = {}
        # 保持中の最終処分（kind: duplicate / existing_skip / error）
        self.dispositions: dict[int, tuple[str, EngineItemContext, Any]] = {}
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
        onnx_threads = _normalize_onnx_threads(onnx_threads_setting)
        if unsupported_reason:
            # 非対応モデルでは自動値計算を行わず、基準バッチは1に固定する
            # （適格判定差の上限もこの基準で決まる）。
            resolved_batch, resolved_workers = 1, 1
        else:
            resolved_batch, resolved_workers = resolve_batch_workers(
                provider_class=provider_class,
                input_size=size,
                batch_setting=batch_setting,
                workers_setting=workers_setting,
                onnx_threads=onnx_threads,
            )
        self.base_batch = self.fixed_dim if self.fixed_dim else resolved_batch
        self.workers = resolved_workers
        self.result.effective_batch = self.base_batch
        self.result.effective_workers = self.workers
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
        return self.hooks.output_path_for(path)

    def _msg(self, key: str, plain: str, **kw) -> str:
        # ローカライズが注入されていれば従来キーで、なければ素の英語文で出す
        # （エンジン単体ではアプリの言語キーを前提にしない）。
        if self.hooks.localize:
            return self.hooks.localize("TaggerCore", key, **kw)
        return plain.format(**kw) if kw else plain

    def _log_gui(self, message: str, color: str = "black") -> None:
        if self.log_gui_cb:
            self.log_gui_cb(message, color)

    def _index_str(self, ctx: EngineItemContext) -> str:
        return f"[{ctx.index + 1}/{ctx.total}]"

    def _stopped(self) -> bool:
        return bool(self.stop_checker and self.stop_checker())

    def _emit_stop_once(self) -> None:
        if not self.stop_logged:
            self.stop_logged = True
            self._log_gui(self._msg("Tagging_Process_Aborted_By_User", "Tagging process aborted by user"), "red")
            log_dbg(self._msg("Tagging_Process_Aborted_By_User_Debug", "Tagging process aborted by user (debug)"))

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
    def _record_status(self, idx: int, status: str, reason: str = "") -> None:
        self.result.items.append(ItemStatus(index=idx, path=self.image_paths[idx], status=status, reason=reason))

    def _finalize_disposition(self, idx: int, *, emit_progress: bool = True) -> None:
        self.answered_single.discard(idx)
        # ログ例外で中断しても再計上しないための印（計上はこの後の分岐で行う）。
        self._accounted_finalized.add(idx)
        kind, ctx, payload = self.dispositions.pop(idx)
        current_index_str = self._index_str(ctx)
        if kind == "duplicate":
            self.result.skipped += 1
            self._record_status(idx, "skipped_duplicate",
                                reason=f"duplicate of index {self.duplicates.get(idx)}")
            log_dbg(f"tagging: {ctx.image_path} shares {ctx.output_path.name} with an "
                    f"earlier image in this batch; skipping it.")
            self._log_gui(self._msg(
                "Tag_Skipped_Duplicate_Output",
                "skipped duplicate output {output_path_name} at {current_index_str}",
                current_index_str=current_index_str, output_path_name=ctx.output_path.name), "orange")
        elif kind == "existing_skip":
            self.result.skipped += 1
            self._record_status(idx, "skipped_existing", reason="existing txt")
            log_dbg(self._msg(
                "Tag_Output_Skipped_Existing_File",
                "skipped existing file at {current_index_str}: {relative_path}",
                current_index_str=current_index_str, relative_path=str(ctx.relative_path)))
        else:  # error
            self.result.errors += 1
            _prep0 = payload.get("prep") if isinstance(payload, dict) else None
            self._record_status(idx, "corrupt" if (_prep0 is not None and getattr(_prep0, "error_kind", None) == "load") else "error")
            self._mark_failed(ctx.image_path)
            prep: PreparedItem | None = payload.get("prep") if isinstance(payload, dict) else None
            if prep is not None:
                self._add_prep_stats(prep)
            cause = payload.get("cause") if isinstance(payload, dict) else None
            if cause is not None and prep is not None and prep.error_kind == "load":
                log_dbg(self._msg(
                    "Image_Load_Failed",
                    "image load failed at {current_index_str}: {relative_path} ({type_e_name}: {e})",
                    current_index_str=current_index_str,
                    relative_path=str(ctx.relative_path), type_e_name=type(cause).__name__, e=str(cause)))
                self._log_gui(self._msg(
                    "Image_Load_Failed_Short",
                    "failed to load {relative_path_name} at {current_index_str}",
                    current_index_str=current_index_str,
                    relative_path_name=ctx.relative_path.name), "red")
            else:
                log_dbg(self._msg(
                    "Tag_Inference_Failed",
                    "inference failed at {current_index_str}: {relative_path} ({type_e_name}: {e})",
                    current_index_str=current_index_str,
                    relative_path=str(ctx.relative_path),
                    type_e_name=type(cause).__name__ if cause else "RuntimeError",
                    e=str(cause) if cause else "inference unavailable"))
                self._log_gui(self._msg(
                    "Tag_Inference_Failed_Short",
                    "inference failed for {relative_path_name} at {current_index_str}",
                    current_index_str=current_index_str,
                    relative_path_name=ctx.relative_path.name), "red")
        self._release_reservation(idx)
        self.head = idx + 1
        if emit_progress:
            self._emit_progress(self.head)

    def _finalize_write_outcome(self, idx: int, outcome: _WriteOutcome, *, emit_progress: bool = True) -> None:
        # 書込直前の再確認（_write_item）で既存SKIPへ回された場合は、
        # 書込結果ではなく既存側の処分として数える。
        if idx in self.dispositions:
            self._finalize_disposition(idx, emit_progress=emit_progress)
            return
        self.answered_single.discard(idx)
        ctx = self.contexts[idx]
        if idx in self._accounted_written:
            self._record_status(idx, "written")
        elif outcome.kind == "written":
            self._on_written_account(idx, outcome.change)
            self._record_status(idx, "written")
        elif outcome.kind == "unchanged":
            self.result.unchanged += 1
            self._record_status(idx, "unchanged")
        elif outcome.kind == "error" and idx in self._accounted_written:
            self._record_status(idx, "written")
        elif outcome.kind == "error":
            self._record_status(idx, "error")
            self.result.errors += 1
            self._mark_failed(ctx.image_path)
        self.head = idx + 1
        if emit_progress:
            self._emit_progress(self.head)

    def _on_written_account(self, idx: int, change) -> None:
        # 書込直後（成功ログ・進捗より先）に結果とカウンタを確定させる。
        # account コールバックは1件につき最大1回だけ効く（二重呼出しは無視）。
        if idx in self._accounted_written:
            return
        self.result.written += 1
        self.result.changes.append(change)
        self._accounted_written.add(idx)
        if self.hooks.on_accounted is not None:
            try:
                self.hooks.on_accounted(change)
            except MemoryError:
                raise
            except Exception as cb_error:
                log_dbg(f"onnx pipeline: on_accounted callback failed for index {idx}: {cb_error!r}")

    def _write_item(self, idx: int, tag_result) -> _WriteOutcome:
        ctx = self.contexts[idx]
        write_start = perf_counter()
        try:
            # 先読み時に不在だった出力先が、推論完了までに作られている場合がある。
            # 先読み時の existed/decision のまま書くと、SKIP は既存ファイルを
            # 上書きし、ASK は確認せず、APPEND は追記せず置き換えてしまう。
            # 書込直前に再確認し、現在の状態へモード規則を適用し直す。
            if ctx.existed and not self.hooks.exists_fn(ctx.output_path):
                # 既存だったファイルが推論中に消えた場合は、新規書込として扱う。
                ctx.existed = False
                ctx.decision = None
            if not ctx.existed and self.hooks.exists_fn(ctx.output_path):
                if self.mode == "skip":
                    self.dispositions[idx] = ("existing_skip", ctx, None)
                    return _WriteOutcome(kind="unchanged", change=None)
                if self.mode == "ask":
                    if self.hooks.resolve_ask_fn is None:
                        self.dispositions[idx] = ("existing_skip", ctx, None)
                        return _WriteOutcome(kind="unchanged", change=None)
                    if self._stopped():
                        raise _PipelineStop()
                    decision = self.hooks.resolve_ask_fn(ctx.output_path)
                    if decision not in ("skip", "overwrite", "append"):
                        log_dbg(f"onnx pipeline: resolve_ask_fn returned {decision!r}; treating as skip")
                        decision = "skip"
                    if decision == "skip":
                        self.dispositions[idx] = ("existing_skip", ctx, None)
                        return _WriteOutcome(kind="unchanged", change=None)
                    ctx.decision = decision
                elif self.mode == "append":
                    ctx.decision = "append"
                ctx.existed = True
            kind, change = self.hooks.write_fn(
                ctx, tag_result, lambda ch: self._on_written_account(idx, ch))
            if kind not in ("written", "unchanged", "error"):
                log_dbg(f"onnx pipeline: write_fn returned unknown kind {kind!r} for index {idx}; treating as error")
                kind, change = "error", None
            return _WriteOutcome(kind=kind, change=change)
        except _PipelineStop:
            raise
        except MemoryError:
            raise
        except Exception as write_error:
            # 書込側の想定外例外はその1件のerrorとして会計し、全体は止めない。
            # （MemoryError と BaseException は致命的経路へそのまま伝播する。）
            log_dbg(f"onnx pipeline: write_fn failed for index {idx}: {write_error!r}")
            return _WriteOutcome(kind="error", change=None)
        finally:
            if self.stats is not None:
                self.stats['write_s'] = float(self.stats.get('write_s', 0.0)) + (perf_counter() - write_start)

    # --- 適格判定 ---------------------------------------------------------
    def _eligibility(self, idx: int) -> str:
        """1件の適格判定を行う。戻り値は duplicate/existing/ask/eligible/error。"""
        started = perf_counter()
        try:
            ctx = EngineItemContext(
                index=idx, total=self.total, image_path=self.image_paths[idx],
                output_path=self._output_for(self.image_paths[idx]), mode=self.mode,
            )
            self.contexts[idx] = ctx
            if idx in self.duplicates:
                self.dispositions[idx] = ("duplicate", ctx, None)
                return "duplicate"
            # 相対パス計算は既存判定より前に行う（現行どおり。例外は致命的）。
            ctx.relative_path = Path(self.hooks.relative_path_for(ctx.image_path))
            ctx.existed = bool(self.hooks.exists_fn(ctx.output_path))
            if ctx.existed:
                if self.mode == "skip":
                    self.dispositions[idx] = ("existing_skip", ctx, None)
                    return "existing"
                if self.mode == "ask" and self.hooks.resolve_ask_fn is None:
                    self.dispositions[idx] = ("existing_skip", ctx, None)
                    return "existing"
                if self.inference_disabled:
                    self.dispositions[idx] = ("error", ctx, {"cause": RuntimeError(str(self.inference_disabled_reason)), "prep": None})
                    return "error"
                if self.hooks.resolve_ask_fn is not None and (
                        self.hooks.ask_target_fn is None
                        or self.hooks.ask_target_fn(ctx.output_path)):
                    return "ask"
            ctx.decision = (
                "overwrite" if self.mode == "overwrite"
                else "append" if self.mode == "append"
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

    def _wait_some(self) -> None:
        if self.futures:
            _futures_wait(list(self.futures.values()), timeout=0.05, return_when=FIRST_COMPLETED)
            self._collect_done()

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
                thresholds=self.thresholds,
                max_tags=self.max_tags,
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
                    except Exception as _set_error:
                        log_dbg(f"onnx pipeline: could not set unsupported_reason on tagger: {_set_error!r}")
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
        if not self.hooks.exists_fn(ctx.output_path):
            # flush 直前に既存txtが消えていれば、ダイアログを出さず適格として扱う。
            # It was not answered by the user, so do not force it past a stop.
            ctx.existed = False
            ctx.decision = "overwrite"
            self.pending_submit.append(idx)
            return
        decision = self.hooks.resolve_ask_fn(ctx.output_path)  # 例外は致命的として伝播
        if decision not in ("skip", "overwrite", "append"):
            log_dbg(f"onnx pipeline: resolve_ask_fn returned {decision!r}; treating as skip")
            decision = "skip"
        if decision == "skip":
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
                self._record_status(idx, "cancelled")
                self._mark_failed(ctx.image_path)
                self.head = idx + 1
                continue
            # 未到達分は相対パスを計算せずに分類する。
            if idx in self.duplicates:
                # skipped の計上は _finalize_disposition が行う（二重計上しない）。
                fake = EngineItemContext(index=idx, total=self.total, image_path=self.image_paths[idx],
                                   output_path=self._output_for(self.image_paths[idx]), mode=self.mode)
                self.contexts[idx] = fake
                self.dispositions[idx] = ("duplicate", fake, None)
                self._finalize_disposition(idx, emit_progress=False)
                continue
            output_path = self._output_for(self.image_paths[idx])
            if self.mode == "skip" and self.hooks.exists_fn(output_path):
                self.result.skipped += 1
                self._record_status(idx, "skipped_existing", reason="existing txt")
                self.head = idx + 1
                continue
            if (self.mode == "ask" and self.hooks.resolve_ask_fn is None
                    and self.hooks.exists_fn(output_path)):
                self.result.skipped += 1
                self._record_status(idx, "skipped_existing", reason="existing txt")
                self.head = idx + 1
                continue
            self.result.errors += 1
            self._record_status(idx, "cancelled")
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
            self._record_status(idx, "error")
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


def run_tagging(
    tagger,
    image_paths,
    *,
    thresholds=None,
    max_tags=None,
    batch_setting=0,
    workers_setting=0,
    onnx_threads_setting=0,
    hooks: PipelineHooks,
    progress_cb=None,
    stop_checker=None,
    failed_paths=None,
    stats=None,
    unsupported_reason=None,
) -> PipelineResult:
    """一括タグ付けの公開入口。

    パイプライン用インターフェースを持つタガーはプール＋バッチ推論で、
    持たないタガーは直列の infer_batch へ落とす。非対応理由がある場合は
    推論せず、適格判定（重複・既存・ASKの分類）だけを行って残りを
    error 化する。コールバックはコーディネータスレッドから呼ばれる。
    """
    reason = unsupported_reason or getattr(tagger, "unsupported_reason", None)
    if reason or _pipeline_compatible(tagger):
        pipeline = _TaggingPipeline(
            tagger=tagger, image_paths=image_paths,
            thresholds=thresholds, max_tags=max_tags,
            batch_setting=batch_setting, workers_setting=workers_setting,
            onnx_threads_setting=onnx_threads_setting, hooks=hooks,
            progress_cb=progress_cb, stop_checker=stop_checker,
            failed_paths=failed_paths, stats=stats,
            unsupported_reason=str(reason) if reason else None,
        )
        try:
            pipeline.run()
            return pipeline.result
        except _PipelineFixedFailure as fixed:
            try:
                _pipeline_errorize_remaining(pipeline, fixed.batch_indices, fixed.cause, str(fixed.cause))
            except BaseException:
                try:
                    pipeline._fatal_cleanup()
                finally:
                    if pipeline.executor is not None:
                        pipeline.executor.shutdown(wait=True, cancel_futures=True)
                        pipeline.executor = None
                raise
            return pipeline.result
        except _PipelineUnsupportedNow as unsupported_now:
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
            try:
                pipeline._fatal_cleanup()
            finally:
                if pipeline.executor is not None:
                    pipeline.executor.shutdown(wait=True, cancel_futures=True)
                    pipeline.executor = None
            raise
    return _run_serial(
        tagger, image_paths, thresholds=thresholds, max_tags=max_tags,
        hooks=hooks, progress_cb=progress_cb, stop_checker=stop_checker,
        failed_paths=failed_paths, stats=stats,
    )


def _run_serial(tagger, image_paths, *, thresholds, max_tags, hooks,
                progress_cb, stop_checker, failed_paths, stats) -> PipelineResult:
    """インターフェースを持たないタガー向けの直列フォールバック（外部利用者向け）。

    パイプライン経路と同じフック契約に揃える: 重複はスキップ、既存ファイルの
    モード判定とASK解決、write_fnの例外はその1件のerror（MemoryErrorは伝播）、
    未知kindはerror、account/on_accountedは1件1回まで。
    """
    from PIL import Image as _PILImage
    from PIL import ImageOps as _PILImageOps

    from .text_io import long_path_str as _lps

    paths = list(image_paths)
    total = len(paths)
    result = PipelineResult(total=total, effective_batch=1, effective_workers=1)
    seen: set[Path] = set(failed_paths or ())

    def _mark_failed(path):
        if path in seen:
            return
        seen.add(path)
        result.failed.append(path)
        if failed_paths is not None:
            failed_paths.append(path)

    duplicates = _duplicate_indices(paths, hooks.output_path_for,
                                    casefold=hooks.duplicate_casefold)
    step = _progress_step_for(total) if total else 1
    for idx, path in enumerate(paths):
        ctx = EngineItemContext(
            index=idx, total=total, image_path=path,
            output_path=hooks.output_path_for(path), mode=hooks.mode,
        )
        if stop_checker and stop_checker():
            result.errors += 1
            result.items.append(ItemStatus(index=idx, path=path, status="cancelled", reason="stopped"))
            _mark_failed(path)
            for rest in range(idx + 1, total):
                result.errors += 1
                result.items.append(ItemStatus(index=rest, path=paths[rest], status="cancelled", reason="stopped"))
                _mark_failed(paths[rest])
            result.stopped_at = idx
            break
        if idx in duplicates:
            result.skipped += 1
            result.items.append(ItemStatus(
                index=idx, path=path, status="skipped_duplicate",
                reason=f"duplicate of index {duplicates[idx]}"))
            if progress_cb and ((idx + 1) % step == 0 or idx == total - 1):
                progress_cb(idx + 1, total)
            continue
        try:
            ctx.relative_path = Path(hooks.relative_path_for(path))
        except Exception:
            result.errors += 1
            result.items.append(ItemStatus(index=idx, path=path, status="error"))
            _mark_failed(path)
            if progress_cb and ((idx + 1) % step == 0 or idx == total - 1):
                progress_cb(idx + 1, total)
            continue
        ctx.existed = bool(hooks.exists_fn(ctx.output_path)) if hooks.exists_fn else False
        if ctx.existed:
            if hooks.mode == "skip":
                result.skipped += 1
                result.items.append(ItemStatus(index=idx, path=path, status="skipped_existing", reason="existing txt"))
                if progress_cb and ((idx + 1) % step == 0 or idx == total - 1):
                    progress_cb(idx + 1, total)
                continue
            if hooks.mode == "ask":
                if hooks.resolve_ask_fn is None:
                    result.skipped += 1
                    result.items.append(ItemStatus(index=idx, path=path, status="skipped_existing", reason="existing txt"))
                    if progress_cb and ((idx + 1) % step == 0 or idx == total - 1):
                        progress_cb(idx + 1, total)
                    continue
                _is_target = hooks.ask_target_fn(ctx.output_path) if hooks.ask_target_fn else True
                if _is_target:
                    _decision = hooks.resolve_ask_fn(ctx.output_path)
                    if _decision == "skip" or _decision not in ("overwrite", "append"):
                        result.skipped += 1
                        result.items.append(ItemStatus(index=idx, path=path, status="skipped_existing", reason="existing txt"))
                        if progress_cb and ((idx + 1) % step == 0 or idx == total - 1):
                            progress_cb(idx + 1, total)
                        continue
                    ctx.decision = _decision
            elif hooks.mode == "overwrite":
                ctx.decision = "overwrite"
            elif hooks.mode == "append":
                ctx.decision = "append"
        try:
            with _PILImage.open(_lps(path)) as opened:
                image = _PILImageOps.exif_transpose(opened)
                image.load()
                image = image.copy()
        except Exception:
            result.errors += 1
            result.items.append(ItemStatus(index=idx, path=path, status="corrupt"))
            _mark_failed(path)
        else:
            try:
                results = tagger.infer_batch(
                    [image], thresholds=thresholds, max_tags=max_tags)
                if len(results) != 1:
                    raise ValueError(f"infer_batch returned {len(results)} results for 1 image")
                tag_result = results[0]
            except Exception:
                result.errors += 1
                result.items.append(ItemStatus(index=idx, path=path, status="error"))
                _mark_failed(path)
            else:
                # Re-check existence immediately before writing, as in the pipeline.
                write_skip = False
                if hooks.exists_fn and ctx.existed and not hooks.exists_fn(ctx.output_path):
                    ctx.existed = False
                    ctx.decision = None
                if hooks.exists_fn and not ctx.existed and hooks.exists_fn(ctx.output_path):
                    if hooks.mode == "skip":
                        write_skip = True
                    elif hooks.mode == "ask":
                        if hooks.resolve_ask_fn is None:
                            write_skip = True
                        elif stop_checker and stop_checker():
                            result.errors += 1
                            result.items.append(ItemStatus(index=idx, path=path, status="cancelled", reason="stopped"))
                            _mark_failed(path)
                            for rest in range(idx + 1, total):
                                result.errors += 1
                                result.items.append(ItemStatus(index=rest, path=paths[rest], status="cancelled", reason="stopped"))
                                _mark_failed(paths[rest])
                            result.stopped_at = idx
                            break
                        else:
                            _decision = hooks.resolve_ask_fn(ctx.output_path)
                            if _decision not in ("overwrite", "append"):
                                write_skip = True
                            else:
                                ctx.decision = _decision
                    elif hooks.mode == "append":
                        ctx.decision = "append"
                    elif hooks.mode == "overwrite":
                        ctx.decision = "overwrite"
                    ctx.existed = True
                if write_skip:
                    result.skipped += 1
                    result.items.append(ItemStatus(index=idx, path=path, status="skipped_existing", reason="existing txt"))
                else:
                    _accounted: list = []

                    def _account(change, _acc=_accounted, _idx=idx):
                        if _idx in _acc:
                            return
                        _acc.append(_idx)
                        result.changes.append(change)
                        if hooks.on_accounted is not None:
                            try:
                                hooks.on_accounted(change)
                            except MemoryError:
                                raise
                            except Exception as _cb_error:
                                log_dbg(f"onnx serial: on_accounted callback failed for index {_idx}: {_cb_error!r}")

                    try:
                        kind, _change = hooks.write_fn(ctx, tag_result, _account)
                    except MemoryError:
                        raise
                    except Exception as _write_error:
                        log_dbg(f"onnx serial: write_fn failed for index {idx}: {_write_error!r}")
                        kind, _change = "error", None
                    if kind not in ("written", "unchanged", "error"):
                        kind = "error"
                    if idx in _accounted:
                        result.written += 1
                        result.items.append(ItemStatus(index=idx, path=path, status="written"))
                    elif kind == "written":
                        result.written += 1
                        result.changes.append(_change)
                        if hooks.on_accounted is not None:
                            try:
                                hooks.on_accounted(_change)
                            except MemoryError:
                                raise
                            except Exception as _cb_error:
                                log_dbg(f"onnx serial: on_accounted callback failed for index {idx}: {_cb_error!r}")
                        result.items.append(ItemStatus(index=idx, path=path, status="written"))
                    elif kind == "unchanged":
                        result.unchanged += 1
                        result.items.append(ItemStatus(index=idx, path=path, status="unchanged"))
                    else:
                        result.errors += 1
                        result.items.append(ItemStatus(index=idx, path=path, status="error"))
                        _mark_failed(path)
        if progress_cb and ((idx + 1) % step == 0 or idx == total - 1):
            progress_cb(idx + 1, total)
    return result


@dataclass
class TaggingResults:
    """結果列を返す入口（collect_tag_results）の戻り値。"""
    results: list = field(default_factory=list)  # 入力順の TagResult|None
    statuses: list = field(default_factory=list)  # ItemStatus 列（入力順）
    failed: list = field(default_factory=list)
    written: int = 0
    skipped: int = 0
    unchanged: int = 0
    errors: int = 0
    stopped_at: int | None = None
    effective_batch: int = 0
    effective_workers: int = 0


def collect_tag_results(
    tagger,
    image_paths,
    *,
    thresholds=None,
    max_tags=None,
    batch_setting: int = 0,
    workers_setting: int = 0,
    onnx_threads_setting: int = 0,
    progress_cb=None,
    stop_checker=None,
    failed_paths=None,
    stats=None,
) -> TaggingResults:
    """txt 書出しを前提としない一括タグ付け（結果列を返す入口）。

    入力順の TagResult 列（失敗・スキップ・キャンセルは None）と
    ページ単位の状態を返す。入力は一度だけ list 化して使い回す
    （ジェネレータ入力でも結果列が空にならない）。重複判定は入力キー
    そのもの（大文字小文字を区別する）基準のため、同名で拡張子違いの
    入力も欠落しない。既存ファイルの扱いは行わない
    （mode="overwrite" 固定で exists 判定も行わない）。
    """
    paths = list(image_paths)
    captured: dict[int, TagResult] = {}

    def _write(ctx, tag_result, account):
        captured[ctx.index] = tag_result
        account(tag_result)
        return "written", tag_result

    hooks = PipelineHooks(
        output_path_for=lambda p: Path(p),
        relative_path_for=lambda p: Path(p.name),
        exists_fn=lambda p: False,
        write_fn=_write,
        mode="overwrite",
        duplicate_casefold=False,
    )
    result = run_tagging(
        tagger, paths, thresholds=thresholds, max_tags=max_tags,
        batch_setting=batch_setting, workers_setting=workers_setting,
        onnx_threads_setting=onnx_threads_setting, hooks=hooks,
        progress_cb=progress_cb, stop_checker=stop_checker,
        failed_paths=failed_paths, stats=stats,
    )
    return TaggingResults(
        results=[captured.get(i) for i in range(len(paths))],
        statuses=list(result.items),
        failed=list(result.failed),
        written=result.written, skipped=result.skipped,
        unchanged=result.unchanged, errors=result.errors,
        stopped_at=result.stopped_at,
        effective_batch=result.effective_batch,
        effective_workers=result.effective_workers,
    )
