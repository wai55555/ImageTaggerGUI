"""ONNX タグ付けパイプラインの計測スクリプト（配布物には入れない）。

使い方:
    python tools/bench_onnx_pipeline.py --matrix [--images DIR] [--repeat N] [--out FILE]
    python tools/bench_onnx_pipeline.py --model-id pixai-tagger-v1.0 --provider cuda \
        --batch 4 --workers 2 [--legacy] [--concurrent-compare] [--out FILE]

結果は標準出力へ `BENCH_JSON ` 接頭辞付きの JSON 行で出す。--out 指定時は
集約 JSON も書く。モデル・画像が無い場合は不足を明示して終了する
（ダウンロードはしない）。

計測の扱い（記録）:
- 2026-12-13 の計測実行は、PCへの負荷が大きい（子プロセスが CPU/GPU を
  ほぼ占有する）ためユーザーの判断で後回しとし、本セッションで得た
  ベンチ結果は無効として破棄した。再計測は PC が空いている時間に行う。
- そのため自動値表は初期値のまま「未計測」として扱う。確定値への
  書き換えは、妥当な条件で再計測できた場合のみ行う。
- 既知の制限として記録: MemoryError 時の次ウィンドウ破棄は実行中の
  前処理futureには届かず完了後に準備済みとして保持される場合があり、
  部分バッチの MemoryError では破棄しない（本体側コード内コメントにも明記）。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import statistics
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

# 直接起動時はスクリプトのディレクトリだけが sys.path に入るため、遅延 import
# する src/ 配下のモジュールを cwd 非依存で解決できるよう src を足す。
_SRC = Path(__file__).resolve().parents[1] / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from tagger_engine import core as engine_core
from tagger_engine.providers import classify_provider

TARGET_MODELS = ("pixai-tagger-v1.0", "wd_eva02_large_v3", "pixai-tagger-v0.9")
BATCH_GRID = (1, 2, 4, 8, 16)
WORKER_GRID = (1, 2, 4)
TIME_BUDGET_S = 7200.0


# ---------------------------------------------------------------------------
# 判定ロジック（純粋関数。単体テストの対象）
# ---------------------------------------------------------------------------

def representative_seconds(times) -> float | None:
    """代表値: 3回以上は中央値、2回は大きい方（保守側）、1回はその値。"""
    values = [float(t) for t in times if t is not None]
    if not values:
        return None
    if len(values) >= 3:
        return float(statistics.median(values))
    return max(values)


def txt_agreement(legacy_hashes: dict, cond_hashes: dict) -> tuple[float, int, int]:
    """(一致率, 一致件数, 余分件数)。分母は legacy で txt が書かれた件数。"""
    denominator = len(legacy_hashes)
    if denominator == 0:
        return 0.0, 0, len(cond_hashes)
    matched = sum(1 for key, digest in cond_hashes.items() if legacy_hashes.get(key) == digest)
    extra = sum(1 for key in cond_hashes if key not in legacy_hashes)
    return matched / denominator, matched, extra


def legacy_self_agreement(rep_hashes: list[dict]) -> float:
    """1反復目対各反復の一致率の最小値（分母は両反復の txt 件数の大きい方）。"""
    if len(rep_hashes) <= 1:
        return 1.0
    base = rep_hashes[0]
    worst = 1.0
    for other in rep_hashes[1:]:
        denominator = max(len(base), len(other))
        if denominator == 0:
            continue
        matched = sum(1 for key, digest in other.items() if base.get(key) == digest)
        worst = min(worst, matched / denominator)
    return worst


def record_throughput(record: dict) -> float | None:
    seconds = record.get("representative_s")
    if seconds is None:
        seconds = record.get("seconds")
    count = record.get("image_count") or 0
    if not seconds or not count:
        return None
    return count / float(seconds)


def select_condition(candidates: list[dict], legacy_throughput: float | None) -> dict | None:
    """最速比97%かつlegacy比97%を満たす中でバッチ小→ワーカー小で選ぶ。"""
    usable = [c for c in candidates if c.get("throughput")]
    if not usable:
        return None
    fastest = max(c["throughput"] for c in usable)
    eligible = []
    for c in usable:
        if c["throughput"] < 0.97 * fastest:
            continue
        if legacy_throughput and c["throughput"] < 0.97 * legacy_throughput:
            continue
        eligible.append(c)
    if not eligible:
        return None
    eligible.sort(key=lambda c: (c["batch"], c["workers"]))
    return eligible[0]


def estimate_matrix_seconds(legacy_rep_by_key: dict, repeats: int, conditions_per_key: int, extra_children: int = 0) -> float:
    total = sum(float(v) * repeats * conditions_per_key for v in legacy_rep_by_key.values() if v)
    children = len(legacy_rep_by_key) * conditions_per_key * repeats + extra_children
    return total + children * 5.0


def plan_reductions(legacy_rep_by_key: dict, repeats: int, conditions: list[dict]) -> dict:
    """時間予算超過時の削減計画を返す（条件は matrix 順のリスト）。

    順序: 反復を2へ → CPU・1008pxのワーカー4を落とす →
    CPU・1008pxのバッチ16/8を落とす → 逆順に切り捨てる。
    legacy が無効なキーは推定から外し、その条件は未計測として落とす。
    """
    valid_keys = {k for k, v in legacy_rep_by_key.items() if v}
    active = [c for c in conditions if (c["model_id"], c["provider"]) in valid_keys]
    dropped_invalid = [c for c in conditions if (c["model_id"], c["provider"]) not in valid_keys]
    reductions: list[str] = []
    if dropped_invalid:
        reductions.append("legacy無効なモデル×providerの条件を未計測として除外")
    current_repeats = repeats

    def _estimate(conds, reps):
        per_key: dict = {}
        for c in conds:
            per_key[(c["model_id"], c["provider"])] = per_key.get((c["model_id"], c["provider"]), 0) + 1
        total = 0.0
        for key, rep_s in legacy_rep_by_key.items():
            if not rep_s:
                continue
            total += float(rep_s) * reps * per_key.get(key, 0)
        # 子プロセス数: 条件×反復 + legacy反復 + スコア差/並行比較（キー毎に最大2個）
        children = len(conds) * reps + len(valid_keys) * reps + len(valid_keys) * 2
        return total + children * 5.0

    if _estimate(active, current_repeats) <= TIME_BUDGET_S:
        return {"repeat": current_repeats, "conditions": active, "reductions": reductions,
                "unmeasured_conditions": dropped_invalid, "estimate_s": _estimate(active, current_repeats)}
    if current_repeats > 2:
        reductions.append("反復を2へ削減")
        current_repeats = 2
    if _estimate(active, current_repeats) <= TIME_BUDGET_S:
        return {"repeat": current_repeats, "conditions": active, "reductions": reductions,
                "unmeasured_conditions": dropped_invalid, "estimate_s": _estimate(active, current_repeats)}

    def _is_cpu_large(c):
        return c["provider"] == "cpu" and int(c.get("input_size") or 0) > 512

    step = [c for c in active if not (_is_cpu_large(c) and c["workers"] == 4)]
    if len(step) != len(active):
        reductions.append("CPU・1008px帯のワーカー4条件を除外")
        dropped_invalid.extend(c for c in active if c not in step)
        active = step
    if _estimate(active, current_repeats) <= TIME_BUDGET_S:
        return {"repeat": current_repeats, "conditions": active, "reductions": reductions,
                "unmeasured_conditions": dropped_invalid, "estimate_s": _estimate(active, current_repeats)}

    step = [c for c in active if not (_is_cpu_large(c) and c["batch"] in (16, 8))]
    if len(step) != len(active):
        reductions.append("CPU・1008px帯のバッチ16/8条件を除外")
        dropped_invalid.extend(c for c in active if c not in step)
        active = step
    while active and _estimate(active, current_repeats) > TIME_BUDGET_S:
        dropped_invalid.append(active.pop())
        reductions.append("推定超過のため末尾条件を未計測として切り捨て")
    return {"repeat": current_repeats, "conditions": active, "reductions": reductions,
            "unmeasured_conditions": dropped_invalid, "estimate_s": _estimate(active, current_repeats)}


def build_selection(groups: dict, legacy: dict, meta: dict) -> dict:
    """条件グループと legacy 記録から自動値表の選択・再検証を行う。

    groups: {(model, provider): [condition records]}（代表値・一致率計算済み）
    legacy: {(model, provider): {"throughput":..., "self_agreement":..., "valid":bool, "input_size":int, "fixed_dim":...}}
    meta: {"logical_cores": int, "onnx_threads": int}
    """

    frozen_bands: set[tuple[str, str]] = set()
    frozen_worker_classes: set[str] = set()
    unmeasured: list[str] = []
    per_model_fastest: dict = {}

    # 削減で落とした条件（meta["dropped_conditions"]）と、計画条件の一部が
    # 欠落・無効なセルは未計測として初期値を残し、残条件だけで選択・写像しない。
    def _class_band(provider_name, size):
        pc = "gpu" if provider_name == "cuda" else "cpu"
        return pc, ("small" if int(size or 448) <= 512 else "large")

    for dropped in meta.get("dropped_conditions") or []:
        pc, band = _class_band(dropped.get("provider"), dropped.get("input_size"))
        frozen_bands.add((pc, band))
        frozen_worker_classes.add(pc)
    planned_map = meta.get("planned") or {}
    for key, records in groups.items():
        expected = planned_map.get(key)
        if not expected:
            continue
        observed = {(r.get("batch"), r.get("workers")) for r in records}
        any_invalid = any(not r.get("valid") for r in records)
        if observed != set(expected) or any_invalid:
            pc, band = _class_band(key[1], (records[0].get("input_size") if records else 448))
            if (pc, band) not in frozen_bands:
                unmeasured.append(f"{key[0]}|{key[1]}: 計画条件の一部が欠落・無効のためセルを未計測")
            frozen_bands.add((pc, band))
            frozen_worker_classes.add(pc)

    # 凍結判定: legacy 無効・タイムアウト・self agreement 95%未満。
    # 凍結先は要求側providerで決める。実効providerがCPUへ落ちたCUDA要求の
    # 失敗でCPU帯を凍結すると、正常なCPU計測の自動値反映を妨げるため。
    for key, leg in legacy.items():
        model, provider = key
        provider_class = "gpu" if provider == "cuda" else "cpu"
        if not leg.get("valid") or float(leg.get("self_agreement", 1.0)) < 0.95:
            if not leg.get("input_size"):
                # サイズ不明時は帯を推定せず、その分類の全帯を凍結する。
                frozen_bands.add((provider_class, "small"))
                frozen_bands.add((provider_class, "large"))
                frozen_worker_classes.add(provider_class)
                unmeasured.append(f"{model}/{provider}: legacy無効かつ入力サイズ不明のため全帯を凍結")
            else:
                band = "small" if int(leg["input_size"]) <= 512 else "large"
                frozen_bands.add((provider_class, band))
                frozen_worker_classes.add(provider_class)
                unmeasured.append(f"{model}/{provider}: legacy無効または不安定のため共有セルを凍結")

    selections: dict = {}
    for key, records in groups.items():
        model, provider = key
        leg = legacy.get(key)
        if leg is None or not leg.get("valid"):
            continue
        provider_class = classify_provider(str(records[0].get("provider_effective") or ""))
        band = "small" if int(records[0].get("input_size") or 448) <= 512 else "large"
        if (provider_class, band) in frozen_bands:
            continue
        gate = min(0.99, float(leg.get("self_agreement", 1.0)))
        expected_provider = "CUDAExecutionProvider" if provider == "cuda" else "CPUExecutionProvider"
        candidates = []
        for r in records:
            if not r.get("valid"):
                continue
            # 実効providerが要求と一致しない条件は候補にしない（分類一致では足りない）。
            if r.get("provider_effective") and r["provider_effective"] != expected_provider:
                continue
            if r.get("agreement") is not None and r["agreement"] < gate:
                continue
            if r.get("extra_txt", 0) >= 1:
                continue
            thr = record_throughput(r)
            if thr:
                cand = dict(r)
                cand["throughput"] = thr
                candidates.append(cand)
        if not candidates:
            # 固定バッチFで全条件が除外されたモデルを含む帯セルは未計測。
            fixed = leg.get("fixed_dim")
            if fixed:
                frozen_bands.add((provider_class, band))
                unmeasured.append(f"{model}/{provider}: 固定バッチ{fixed}で全条件が除外されたため帯セルを未計測")
            else:
                selections[key] = {"batch": 1, "workers": 1, "fallback": True,
                                   "provider_class": provider_class, "band": band}
            continue
        fastest = max(c["throughput"] for c in candidates)
        per_model_fastest[key] = fastest
        chosen = select_condition(candidates, leg.get("throughput"))
        if chosen is None:
            selections[key] = {"batch": 1, "workers": 1, "fallback": True,
                               "provider_class": provider_class, "band": band}
        else:
            selections[key] = {"batch": int(chosen["batch"]), "workers": int(chosen["workers"]),
                               "fallback": False, "provider_class": provider_class, "band": band}

    batch_table = {pc: dict(vals) for pc, vals in engine_core.AUTO_BATCH_TABLE.items()}
    worker_table = dict(engine_core.AUTO_WORKER_TABLE)
    _band_values: dict = {}
    for key, sel in selections.items():
        pc, band = sel["provider_class"], sel["band"]
        if (pc, band) in frozen_bands:
            continue
        _band_values.setdefault((pc, band), []).append(1 if sel["fallback"] else int(sel["batch"]))
    for (pc, band), values in _band_values.items():
        # 選択値をそのまま写す（初期値との最小値は取らない。帯内では小さい方）。
        batch_table[pc][band] = min(values)
    for pc in worker_table:
        if pc in frozen_worker_classes:
            continue
        chosen_workers = [s["workers"] for s in selections.values() if s["provider_class"] == pc]
        if chosen_workers:
            worker_table[pc] = min(chosen_workers)

    def _effective(model_key, bt, wt):
        leg = legacy.get(model_key, {})
        pc = classify_provider(str(leg.get("provider_effective") or ""))
        size = int(leg.get("input_size") or 448)
        band = "small" if size <= 512 else "large"
        formula_b = engine_core._formula_batch(pc, size)
        eff_b = engine_core._snap_down_to_grid(min(bt[pc][band], formula_b), engine_core.AUTO_BATCH_GRID)
        formula_w = engine_core._formula_workers(pc, int(meta.get("logical_cores") or os.cpu_count() or 1), int(meta.get("onnx_threads") or 0))
        eff_w = engine_core._snap_down_to_grid(min(wt[pc], formula_w), engine_core.AUTO_WORKER_GRID)
        return eff_b, eff_w, pc, band

    _gates = {
        k: min(0.99, float(legacy.get(k, {}).get("self_agreement", 1.0)))
        for k in groups
    }

    def _throughput_at(model_key, batch, workers):
        gate = _gates.get(model_key, 1.0)
        for r in groups.get(model_key, []):
            if r.get("batch") != batch or r.get("workers") != workers or not r.get("valid"):
                continue
            if r.get("agreement") is not None and r["agreement"] < gate:
                continue
            if r.get("extra_txt", 0) >= 1:
                continue
            thr = record_throughput(r)
            if thr:
                return thr
        return None

    revalidation: list[str] = []
    effective: dict = {}
    for key in selections:
        eff_b, eff_w, pc, band = _effective(key, batch_table, worker_table)
        effective[key] = (eff_b, eff_w)
    # 再検証ループ（共有セルを上げる。優先順位は凍結＞後退＞再検証引上げ）。
    for _ in range(16):
        changed = False
        for key in list(selections):
            if selections[key].get("fallback"):
                continue  # 1/1後退は再検証引上げの対象にしない（凍結＞後退＞引上げ）
            if key not in per_model_fastest:
                continue
            eff_b, eff_w = effective[key]
            thr = _throughput_at(key, eff_b, eff_w)
            fastest = per_model_fastest[key]
            if thr is not None and thr >= 0.97 * fastest:
                continue
            pc = selections[key]["provider_class"]
            band = selections[key]["band"]
            if pc in frozen_worker_classes or (pc, band) in frozen_bands:
                continue
            raised = False
            # ワーカーを一段上げる（共有セル）。ただし同一provider分類に
            # 1/1後退モデルがある場合は共有表を上げない（後退＞引上げ）。
            # 本体はモデル別ではなく共有表で決まるため、上げると後退モデルの
            # 実効値も1でなくなる。
            _pc_has_fallback = any(
                s.get("fallback") and s["provider_class"] == pc
                for s in selections.values())
            wgrid = list(engine_core.AUTO_WORKER_GRID)
            # 候補は現在の共有表の一段上（実効値基準では表を下げてしまう）。
            _cur_w = worker_table[pc]
            wi = wgrid.index(_cur_w) if _cur_w in wgrid else -1
            if not _pc_has_fallback and wi >= 0 and wi + 1 < len(wgrid):
                new_w_table = dict(worker_table)
                new_w_table[pc] = wgrid[wi + 1]
                # 候補表で対象モデルの実効ワーカー数が実際に増えなければ
                # 受理しない（式制限で頭打ちの引上げを繰り返さない）。
                _target_new_w = _effective(key, batch_table, new_w_table)[1]
                ok = _target_new_w > eff_w
                for other, osel in selections.items():
                    # 対象自身は段階引上げの途中経過でも止めない。他モデルが
                    # 97%を割らないことだけを制約とする。
                    if other == key or osel["provider_class"] != pc or other not in per_model_fastest:
                        continue
                    if osel.get("fallback"):
                        continue
                    ob, ow, _, _ = _effective(other, batch_table, new_w_table)
                    othr = _throughput_at(other, ob, ow)
                    if othr is None or othr < 0.97 * per_model_fastest[other]:
                        ok = False
                        break
                if ok:
                    worker_table = new_w_table
                    raised = True
                    revalidation.append(f"{key}: ワーカーを{eff_w}→{_target_new_w}へ引上げて再検証")
            _fallback_bands = {(s["provider_class"], s["band"]) for s in selections.values() if s.get("fallback")}
            if not raised and (pc, band) not in _fallback_bands:
                bgrid = list(engine_core.AUTO_BATCH_GRID)
                _cur_b = batch_table[pc][band]
                bi = bgrid.index(_cur_b) if _cur_b in bgrid else -1
                if bi >= 0 and bi + 1 < len(bgrid):
                    new_b_table = {k: dict(v) for k, v in batch_table.items()}
                    new_b_table[pc][band] = bgrid[bi + 1]
                    # ワーカー側と同様、実効バッチが実際に増える候補だけ受理する。
                    _target_new_b = _effective(key, new_b_table, worker_table)[0]
                    ok = _target_new_b > eff_b
                    for other, osel in selections.items():
                        if other == key or osel["provider_class"] != pc or osel["band"] != band:
                            continue
                        if other not in per_model_fastest or osel.get("fallback"):
                            continue
                        ob, ow, _, _ = _effective(other, new_b_table, worker_table)
                        othr = _throughput_at(other, ob, ow)
                        if othr is None or othr < 0.97 * per_model_fastest[other]:
                            ok = False
                            break
                    if ok:
                        batch_table = new_b_table
                        raised = True
                        revalidation.append(f"{key}: バッチを{eff_b}→{_target_new_b}へ引上げて再検証")
            if raised:
                changed = True
                for other in selections:
                    ob, ow, _, _ = _effective(other, batch_table, worker_table)
                    effective[other] = (ob, ow)
                break
            # 上げられない場合の判定はループ後に行う。
        if not changed:
            break

    for _k, _sel in selections.items():
        if _sel.get("fallback"):
            # selections の1/1（後退の記録）と、共有表から本体が実際に使う
            # 実効値は分けて扱う。上の引上げ抑制により共有表由来でも1/1になる。
            _fb, _fw, _, _ = _effective(_k, batch_table, worker_table)
            effective[_k] = (_fb, _fw)

    unreached: list[str] = []
    formula_limited: list[str] = []
    for key, fastest in per_model_fastest.items():
        eff_b, eff_w = effective[key]
        thr = _throughput_at(key, eff_b, eff_w)
        if thr is not None and thr >= 0.97 * fastest:
            continue
        pc = selections[key]["provider_class"]
        band = selections[key]["band"]
        size = int(legacy.get(key, {}).get("input_size") or 448)
        formula_b = engine_core._formula_batch(pc, size)
        formula_w = engine_core._formula_workers(pc, int(meta.get("logical_cores") or os.cpu_count() or 1), int(meta.get("onnx_threads") or 0))
        bgrid = list(engine_core.AUTO_BATCH_GRID)
        wgrid = list(engine_core.AUTO_WORKER_GRID)
        at_grid_max = eff_b >= bgrid[-1] and eff_w >= wgrid[-1]
        batch_capped = eff_b >= formula_b and batch_table[pc][band] >= formula_b
        worker_capped = eff_w >= formula_w and worker_table[pc] >= formula_w
        _limited_axes = []
        if batch_capped:
            _limited_axes.append("バッチ軸")
        if worker_capped:
            _limited_axes.append("ワーカー軸")
        formula_capped = bool(_limited_axes)
        if at_grid_max and not formula_capped:
            # 格子上限まで上げても満たさなければ、そのモデルで最速の組合せを採る。
            best = max(groups[key], key=lambda r: record_throughput(r) or 0.0)
            effective[key] = (int(best["batch"]), int(best["workers"]))
            unreached.append(f"{key}: 共有セルでは未達のためモデル別最速組合せ {effective[key]} を採用")
        elif formula_capped:
            formula_limited.append(f"{key}: {'/'.join(_limited_axes)}の式制限のため現在の実効組合せ {effective[key]} を受入（式制限）")
        else:
            unreached.append(f"{key}: 共有セルを上げられず現在の実効組合せ {effective[key]} を受入")

    return {
        "batch_table": batch_table,
        "worker_table": worker_table,
        "selections": {f"{k[0]}|{k[1]}": v for k, v in selections.items()},
        "effective": {f"{k[0]}|{k[1]}": list(v) for k, v in effective.items()},
        "frozen_bands": sorted(f"{a}|{b}" for a, b in frozen_bands),
        "frozen_worker_classes": sorted(frozen_worker_classes),
        "revalidation": revalidation,
        "unreached": unreached,
        "formula_limited": formula_limited,
        "unmeasured": unmeasured,
    }


# ---------------------------------------------------------------------------
# 子プロセス（計測本体）
# ---------------------------------------------------------------------------

def _working_set_mb() -> float | None:
    try:
        if sys.platform.startswith("win"):
            import ctypes
            from ctypes import wintypes

            class _PMC(ctypes.Structure):
                _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD),
                            ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
                            ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t),
                            ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t), ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                            ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t)]

            pmc = _PMC()
            pmc.cb = ctypes.sizeof(_PMC)
            ctypes.windll.kernel32.GetCurrentProcess.restype = wintypes.HANDLE
            ctypes.windll.psapi.GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.c_void_p, wintypes.DWORD]
            ctypes.windll.psapi.GetProcessMemoryInfo.restype = wintypes.BOOL
            handle = ctypes.windll.kernel32.GetCurrentProcess()
            if ctypes.windll.psapi.GetProcessMemoryInfo(handle, ctypes.byref(pmc), pmc.cb):
                return pmc.WorkingSetSize / (1024.0 * 1024.0)
            return None
        import resource
        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    except Exception:
        return None


def _vram_used_mb() -> float | None:
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=5, check=False,
        )
        if out.returncode != 0:
            return None
        values = [float(x) for x in out.stdout.replace(",", " ").split() if _is_number(x)]
        return max(values) if values else None
    except Exception:
        return None


def _is_number(text: str) -> bool:
    try:
        float(text)
        return True
    except ValueError:
        return False


class _Sampler(threading.Thread):
    def __init__(self, vram_baseline):
        super().__init__(daemon=True)
        self._stop_event = threading.Event()
        self.peak_ram = 0.0
        self.peak_vram_delta = None
        self._vram_baseline = vram_baseline
        self._started_once = False

    def run(self):
        while not self._stop_event.is_set():
            ram = _working_set_mb()
            if ram is not None:
                self.peak_ram = max(self.peak_ram, ram)
            if self._vram_baseline is not None:
                used = _vram_used_mb()
                if used is not None:
                    delta = used - self._vram_baseline
                    self.peak_vram_delta = delta if self.peak_vram_delta is None else max(self.peak_vram_delta, delta)
            self._stop_event.wait(0.1)

    def start_once(self):
        if not self._started_once:
            self._started_once = True
            self.start()

    def stop(self):
        self._stop_event.set()
        if self.is_alive():
            self.join(timeout=2)


# 計測用fixtureであることを示す印。親が作ったfixture（の複製）でなければ
# _clear_txts でユーザーの画像フォルダの.txtを消さないためのガード。
_FIXTURE_MARKER = ".onnx-bench-fixture"


def _clear_txts(images_dir: Path) -> None:
    for txt in images_dir.rglob("*.txt"):
        try:
            txt.unlink()
        except OSError:
            pass


def _hash_txts(images_dir: Path) -> dict:
    hashes = {}
    for txt in sorted(images_dir.rglob("*.txt")):
        rel = txt.relative_to(images_dir).as_posix()
        hashes[rel] = hashlib.sha256(txt.read_bytes()).hexdigest()
    return hashes


def _image_paths(images_dir: Path):
    import tagging_core
    return tagging_core.get_image_paths_recursive(images_dir)


def _build_tagger(args):
    """本番と同じ解決経路でタガーと設定を構築する。検証失敗は例外。"""
    from tagger_engine.providers import preload_gpu_dlls
    from tagger_engine.registry import get_model_entry

    import app_settings as aps
    import constants
    import tagging_core

    entry_model_id = args.model_id
    entry = get_model_entry(entry_model_id, constants.model_roots(), constants.pixai_model_dir())
    if entry is None:
        raise SystemExit(f"unknown model-id: {entry_model_id}")
    if getattr(entry, "model_type", None) == "captioner":
        raise SystemExit(f"model-id is a captioner: {entry_model_id}")

    preload_gpu_dlls()

    config = aps.get_default_config()
    settings = aps.load_settings(config)
    settings.model.model_id = entry_model_id
    settings.behavior.onnx_device = "cuda" if args.provider == "cuda" else "cpu"
    cores = os.cpu_count() or 1
    settings.behavior.onnx_threads = min(int(args.onnx_threads or 0), cores) if args.onnx_threads else 0

    # モデル別シード（全カテゴリ未touched）を共有純粋関数で適用する。
    from utils import config_mapping
    ui_cfg = config_mapping(entry.config, "ui")
    from tagger_engine.core import seed_thresholds_limits
    seed_thr, seed_lim = seed_thresholds_limits(ui_cfg)
    for category, value in seed_thr.items():
        if hasattr(settings.thresholds, category):
            setattr(settings.thresholds, category, value)
    for category, value in seed_lim.items():
        if hasattr(settings.limits, category):
            setattr(settings.limits, category, value)

    tagger, settings_dict = tagging_core.setup_tagger_from_settings(settings, None)
    if not tagger or not settings_dict:
        raise RuntimeError("tagger setup failed")
    settings_dict['INPUT_DIR'] = Path(args.images)
    from batch_types import ExistingFileMode
    settings_dict['EXISTING_FILE_MODE'] = ExistingFileMode.OVERWRITE
    settings_dict['ONNX_BATCH_SIZE'] = int(args.batch or 0)
    settings_dict['ONNX_PREPROCESS_WORKERS'] = int(args.workers or 0)
    settings_dict['ONNX_THREADS'] = int(settings.behavior.onnx_threads or 0)
    return tagger, settings_dict, entry


def _warmup(tagger, settings_dict, images_dir: Path, batch_eff: int, warmup_images: int, fixed_dim) -> None:
    paths = _image_paths(images_dir)
    if not paths:
        raise RuntimeError("no images for warmup")
    # ウォームアップ画像数は最低2バッチ分へ引き上げる。
    warmup_images = max(int(warmup_images or 0), 2 * int(batch_eff or 1))
    # 等間隔抽出（不足分は循環して補う）。
    step = max(1, len(paths) // max(1, warmup_images))
    sample = paths[::step][:warmup_images]
    while len(sample) < warmup_images:
        sample.append(paths[len(sample) % len(paths)])
    prepared = []
    for path in sample:
        item = tagger.prepare_one(path)
        if item.error_kind is None:
            prepared.append(item)
    if not prepared:
        raise RuntimeError("warmup preparation failed for all sampled images")

    def _run_shape(count):
        batch = list(prepared[:count])
        while len(batch) < count:
            batch.append(batch[0])
        tagger.infer_prepared(
            batch,
            thresholds=settings_dict.get('TAG_THRESHOLDS'),
            max_tags=settings_dict.get('MAX_TAGS_PER_CATEGORY'),
        )

    _run_shape(batch_eff)
    if not fixed_dim:
        total = len(paths)
        tail = total % batch_eff
        if tail != 0:
            _run_shape(tail)


def _child_record(args, mode: str) -> dict:
    from tagger_engine.providers import classify_provider

    import tagging_core

    record: dict = {
        "mode": mode,
        "model_id": args.model_id,
        "provider_requested": args.provider,
        "batch_requested": int(args.batch or 0),
        "workers_requested": int(args.workers or 0),
        "onnx_threads_requested": int(args.onnx_threads or 0),
        "valid": True,
        "invalid_reasons": [],
    }
    vram_baseline = _vram_used_mb()
    sampler = _Sampler(vram_baseline)
    sampler.start_once()  # セッション生成前からピークを取り始める
    try:
        tagger, settings_dict, _entry = _build_tagger(args)
    except BaseException as e:
        record["valid"] = False
        record["invalid_reasons"].append(f"setup failed: {type(e).__name__}: {e}")
        sampler.stop()
        return record

    record["provider_effective"] = getattr(tagger, "effective_provider", "")
    record["providers"] = list(getattr(tagger, "session_providers", []) or [])
    record["input_size"] = int(getattr(tagger.inference_config, "input_size", 0) or 0)
    record["fixed_dim"] = getattr(tagger, "input_batch_dim", None)
    record["unsupported_reason"] = getattr(tagger, "unsupported_reason", None)
    cores = os.cpu_count() or 1
    from app_settings import normalize_hidden_onnx_value as _norm_threads
    record["onnx_threads_effective"] = _norm_threads(args.onnx_threads or 0, cores)

    provider_class = classify_provider(record["provider_effective"])
    expected_provider = "CUDAExecutionProvider" if args.provider == "cuda" else "CPUExecutionProvider"
    if record["provider_effective"] != expected_provider:
        record["valid"] = False
        record["invalid_reasons"].append(f"provider mismatch: requested {args.provider} ({expected_provider}), effective {record['provider_effective']!r}")
    if record["unsupported_reason"]:
        record["valid"] = False
        record["invalid_reasons"].append(f"unsupported: {record['unsupported_reason']}")

    images_dir = Path(args.images)
    image_paths = _image_paths(images_dir)
    record["image_count"] = len(image_paths)

    try:
        if mode == "concurrent":
            return _child_concurrent(args, record, tagger, settings_dict, image_paths, sampler)
        if mode == "score":
            return _child_score(args, record, tagger, settings_dict, image_paths, sampler)

        # legacy/pipeline は出力txtを消して書き直すため、親が用意した計測用
        # fixture（印付き）以外では実行しない。ユーザーの画像フォルダを
        # --images に直接渡されてもタグやメモを消さない。
        if not (images_dir / _FIXTURE_MARKER).is_file():
            record["valid"] = False
            record["invalid_reasons"].append(
                "images dir is not a bench fixture (missing marker); refusing to clear txts")
            sampler.stop()
            record["peak_ram_mb"] = sampler.peak_ram
            record["peak_vram_delta_mb"] = sampler.peak_vram_delta if sampler.peak_vram_delta is not None else "取得不可"
            return record

        _clear_txts(images_dir)
        batch_eff, workers_eff = engine_core.resolve_batch_workers(
            provider_class=provider_class,
            input_size=record["input_size"],
            batch_setting=int(args.batch or 0),
            workers_setting=int(args.workers or 0),
            onnx_threads=record["onnx_threads_effective"],
            logical_cores=cores,
        )
        if record["fixed_dim"]:
            batch_eff = int(record["fixed_dim"])
        record["batch_effective"] = batch_eff
        record["workers_effective"] = workers_eff

        sampler.start_once()
        try:
            if mode == "legacy":
                _warmup_legacy(tagger, settings_dict, image_paths)
            else:
                _warmup(tagger, settings_dict, images_dir, batch_eff,
                        int(args.warmup_images or 20), record["fixed_dim"])
        except Exception as e:
            record["valid"] = False
            record["invalid_reasons"].append(f"warmup failed: {type(e).__name__}: {e}")
            sampler.stop()
            record["peak_ram_mb"] = sampler.peak_ram
            record["peak_vram_delta_mb"] = sampler.peak_vram_delta if sampler.peak_vram_delta is not None else "取得不可"
            return record

        _clear_txts(images_dir)
        stats: dict = {}
        failed_paths: list = []
        start = time.perf_counter()
        tagging_core.process_image_loop(
            tagger, settings_dict, image_paths,
            decision_resolver=None, log_gui=None, stop_checker=None, get_string=None,
            progress_cb=None, failed_paths=failed_paths, changes_out=[],
            stats=stats, force_legacy=(mode == "legacy"),
        )
        seconds = time.perf_counter() - start
        sampler.stop()
    except BaseException as e:
        sampler.stop()
        record["valid"] = False
        record["invalid_reasons"].append(f"loop failed: {type(e).__name__}: {e}")
        return record

    record["seconds"] = seconds
    record["images_per_sec"] = (len(image_paths) / seconds) if seconds > 0 else None
    record["stages"] = stats
    record["halved"] = bool(stats.get('halved'))
    record["inference_errors"] = int(stats.get('inference_errors', 0))
    record["final_cap"] = stats.get('final_cap')
    record["hashes"] = _hash_txts(images_dir)
    record["peak_ram_mb"] = sampler.peak_ram
    record["peak_vram_delta_mb"] = sampler.peak_vram_delta if sampler.peak_vram_delta is not None else "取得不可"
    record["failed_paths"] = [str(p) for p in failed_paths]
    record["failed_count"] = len(failed_paths)
    if failed_paths:
        record["valid"] = False
        record["invalid_reasons"].append(f"image processing failed for {len(failed_paths)} image(s)")
    if record["halved"] or record["inference_errors"]:
        record["valid"] = False
        record["invalid_reasons"].append("halved or inference errors occurred")
    if mode == "legacy" and not record["hashes"]:
        record["valid"] = False
        record["invalid_reasons"].append("legacy wrote no txt files")
    if int(args.workers or 0) > 0:
        from app_settings import normalize_hidden_onnx_value
        if record.get("workers_effective") != normalize_hidden_onnx_value(int(args.workers), 16):
            record["valid"] = False
            record["invalid_reasons"].append(
                f"workers mismatch: requested {args.workers}, effective {record.get('workers_effective')}")
    if int(args.batch or 0) > 0 and not record["fixed_dim"] and stats.get('final_cap') not in (None, int(args.batch)):
        # 明示バッチに対する実効値のずれは自動値選択の根拠から外す（記録専用）。
        record["invalid_reasons"].append(f"effective batch {stats.get('final_cap')} != requested {args.batch}")
        record["valid"] = False
    return record


def _warmup_legacy(tagger, settings_dict, image_paths) -> None:
    if not image_paths:
        raise RuntimeError("no images for legacy warmup")
    from PIL import Image as _PILImage
    with _PILImage.open(image_paths[0]) as im:
        image = im.copy()
    tagger.infer_batch([image], thresholds=settings_dict.get('TAG_THRESHOLDS'),
                       max_tags=settings_dict.get('MAX_TAGS_PER_CATEGORY'))


def _child_concurrent(args, record, tagger, settings_dict, image_paths, sampler):
    import numpy as np
    n = int(args.batch or 0)
    if n < 2:
        record["valid"] = False
        record["invalid_reasons"].append("concurrent compare requires batch >= 2")
        return record
    prepared = []
    for path in image_paths:
        item = tagger.prepare_one(path)
        if item.error_kind is None:
            prepared.append(item)
        if len(prepared) >= n:
            break
    while len(prepared) < n and prepared:
        prepared.append(prepared[0])
    if len(prepared) < n:
        record["valid"] = False
        record["invalid_reasons"].append("not enough prepared items for concurrent compare")
        return record

    def _feed(items):
        batch = np.stack([it.tensor for it in items], axis=0)
        feed = {tagger.input_name: batch}
        for name in items[0].extra_inputs:
            feed[name] = np.stack([it.extra_inputs[name] for it in items], axis=0)
        return feed

    full_feed = _feed(prepared)
    half = (n + 1) // 2
    feed_a = _feed(prepared[:half])
    feed_b = _feed(prepared[half:n])
    out_name = tagger.output_name
    repeats = max(1, int(args.repeat or 1))
    # ウォームアップ: 満杯形状と分割形状を計測区間外で各1回流す。
    tagger.session.run([out_name], full_feed)
    _warm_threads = [threading.Thread(target=lambda f=feed_a: tagger.session.run([out_name], f)),
                     threading.Thread(target=lambda f=feed_b: tagger.session.run([out_name], f))]
    for _th in _warm_threads:
        _th.start()
    for _th in _warm_threads:
        _th.join()
    times_single: list[float] = []
    times_split: list[float] = []
    sampler.start_once()
    try:
        for rep in range(repeats):
            orders = ("single", "split") if rep % 2 == 0 else ("split", "single")
            for variant in orders:
                if variant == "single":
                    t0 = time.perf_counter()
                    tagger.session.run([out_name], full_feed)
                    times_single.append(time.perf_counter() - t0)
                else:
                    barrier = threading.Barrier(2)
                    errors: list = []

                    def _run(feed, _barrier=barrier, _errors=errors):
                        try:
                            _barrier.wait(timeout=30)
                            tagger.session.run([out_name], feed)
                        except Exception as e:
                            _errors.append(e)

                    threads = [threading.Thread(target=_run, args=(feed_a,)),
                               threading.Thread(target=_run, args=(feed_b,))]
                    t0 = time.perf_counter()
                    for th in threads:
                        th.start()
                    for th in threads:
                        th.join()
                    times_split.append(time.perf_counter() - t0)
                    if errors:
                        raise errors[0]
    finally:
        sampler.stop()
    record["concurrent"] = {
        "n": n,
        "single_s": representative_seconds(times_single),
        "split_s": representative_seconds(times_split),
        "single_times": times_single,
        "split_times": times_split,
    }
    if times_single and times_split:
        med_single = statistics.median(times_single)
        med_split = statistics.median(times_split)
        record["concurrent"]["split_gain_pct"] = (1.0 - med_split / med_single) * 100.0 if med_single else None
    record["peak_ram_mb"] = sampler.peak_ram
    record["peak_vram_delta_mb"] = sampler.peak_vram_delta if sampler.peak_vram_delta is not None else "取得不可"
    return record


def _child_score(args, record, tagger, settings_dict, image_paths, sampler):
    import numpy as np
    if getattr(tagger, "unsupported_reason", None):
        record["skipped"] = True
        record["invalid_reasons"] = record.get("invalid_reasons", []) + ["unsupported model: score diff not measured"]
        return record
    n = int(args.batch or 0)
    if n < 2:
        record["skipped"] = True
        return record
    successes = []
    decoded_count = 0
    for path in image_paths:
        item = tagger.prepare_one(path)
        if item.error_kind is None:
            decoded_count += 1
            # スコア比較に必要なのは先頭n件だけ。残りは件数だけ数え、
            # 準備済みテンソルを全件保持してメモリを圧迫しない。
            if len(successes) < n:
                successes.append(item)
    if not successes:
        record["valid"] = False
        record["invalid_reasons"].append("score compare: no decoded images")
        return record

    thresholds = settings_dict.get('TAG_THRESHOLDS') or {}
    from tagger_engine.core import TagCategory
    tag_thresholds = []
    for tag in tagger.tags:
        cat = TagCategory(tag.category)
        tag_thresholds.append(float(thresholds.get(cat, thresholds.get(TagCategory.GENERAL, 0.0))))
    tag_thresholds = np.asarray(tag_thresholds, dtype=np.float64)

    def _compare(prepared):
        auto = tagger.infer_prepared_scores(prepared)
        single_rows = []
        for item in prepared:
            single_rows.append(tagger.infer_prepared_scores([item])[0])
        single = np.stack(single_rows, axis=0) if single_rows else auto
        max_diff = float(np.max(np.abs(auto - single))) if auto.size else 0.0
        crossing = int(np.sum((auto >= tag_thresholds) != (single >= tag_thresholds)))
        return {"count": len(prepared), "max_abs_diff": max_diff, "threshold_crossings": crossing}

    results = {}
    batch = list(successes[:n])
    while len(batch) < n:
        batch.append(batch[0])
    results["full"] = _compare(batch)
    total_success = decoded_count
    tail = total_success % n or (n - 1)
    if tail and tail != n:
        tail_batch = list(successes[:tail])
        while len(tail_batch) < tail:
            tail_batch.append(tail_batch[0])
        results["tail"] = _compare(tail_batch)
    record["score_diff"] = results
    record["decoded_count"] = total_success
    return record


def run_child(args) -> int:
    record = _child_record(args, args.mode)
    print("BENCH_JSON " + json.dumps(record, ensure_ascii=False))
    return 0


# ---------------------------------------------------------------------------
# 親プロセス（マトリクス・集約）
# ---------------------------------------------------------------------------

def _total_ram_mb() -> float | None:
    try:
        if sys.platform.startswith("win"):
            import ctypes
            from ctypes import wintypes

            class _MS(ctypes.Structure):
                _fields_ = [("dwLength", wintypes.DWORD), ("dwMemoryLoad", wintypes.DWORD),
                            ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                            ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                            ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                            ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]

            ms = _MS()
            ms.dwLength = ctypes.sizeof(_MS)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(ms)):
                return ms.ullTotalPhys / (1024.0 * 1024.0)
            return None
        return os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE") / (1024.0 * 1024.0)
    except Exception:
        return None


def _env_info(images_dir: Path, image_files: list[Path]) -> dict:
    import platform as _platform
    info = {
        "os": _platform.platform(),
        "ram_total_mb": _total_ram_mb(),
        "platform": sys.platform,
        "python": sys.version.split()[0],
        "cpu_count": os.cpu_count(),
        "image_count": len(image_files),
        "image_total_bytes": sum(p.stat().st_size for p in image_files if p.exists()),
    }
    try:
        import onnxruntime as ort
        info["onnxruntime"] = ort.__version__
        info["available_providers"] = list(ort.get_available_providers())
    except Exception:
        info["onnxruntime"] = "取得不可"
    try:
        out = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True, timeout=5, check=False)
        info["gpu"] = out.stdout.strip() if out.returncode == 0 and out.stdout.strip() else "取得不可"
    except Exception:
        info["gpu"] = "取得不可"
    try:
        info["cpu"] = os.uname().machine if hasattr(os, "uname") else "unknown"
    except Exception:
        info["cpu"] = "unknown"
    return info


def _prepare_fixture(images_dir: Path, target_images: int, work_root: Path) -> tuple[Path, dict]:
    import constants as _constants

    source_paths: list[Path] = []
    for ext in _constants.IMAGE_EXTENSIONS:
        source_paths.extend(images_dir.rglob(f"*{ext}"))
    source_paths = sorted(source_paths)
    if not source_paths:
        raise SystemExit(f"no images found under {images_dir}")
    dest_root = Path(work_root) / "images"
    dest_root.mkdir(parents=True, exist_ok=True)
    copied: list[Path] = []
    serial = 0
    for src in source_paths:
        rel_parent = src.relative_to(images_dir).parent
        target_dir = dest_root / rel_parent
        target_dir.mkdir(parents=True, exist_ok=True)
        serial += 1
        target = target_dir / f"{serial:04d}_{src.name}"
        target.write_bytes(src.read_bytes())
        copied.append(target)
    augmented = 0
    _consecutive_decode_failures = 0
    if len(copied) < target_images:
        from PIL import Image
        index = 0
        while len(copied) < target_images and source_paths:
            src = source_paths[index % len(source_paths)]
            index += 1
            variant = None
            try:
                with Image.open(src) as im:
                    im.load()
                    scale = (0.5, 1.5, 0.75)[index % 3]
                    size = (max(1, int(im.width * scale)), max(1, int(im.height * scale)))
                    variant = im.convert("RGB").resize(size)
            except Exception:
                variant = None
            if variant is None:
                _consecutive_decode_failures += 1
                if _consecutive_decode_failures >= len(source_paths):
                    raise SystemExit(
                        f"fixture augmentation failed: no source image could be decoded; "
                        f"have {len(copied)} of {target_images} images")
                continue
            _consecutive_decode_failures = 0
            rel_parent = src.relative_to(images_dir).parent
            target_dir = dest_root / rel_parent
            serial += 1
            target = target_dir / f"{serial:04d}_{src.stem}_variant{index}.jpg"
            variant.save(target, format="JPEG", quality=90)
            copied.append(target)
            augmented += 1
    (dest_root / _FIXTURE_MARKER).write_text("onnx-bench fixture\n", encoding="utf-8")
    meta = {
        "source_count": len(source_paths),
        "final_count": len(copied),
        "augmented": augmented,
        "method": "serial-prefixed copies preserving subfolders; shortfall filled with resized JPEG variants" if augmented else "serial-prefixed copies preserving subfolders",
    }
    return dest_root, meta


def _child_value(rec, key):
    """子の結果を採用するか。無効な子からは値を取らない。"""
    if not rec or not rec.get("valid"):
        reasons = (rec or {}).get("invalid_reasons") or ["child invalid"]
        return {"valid": False, "invalid_reasons": list(reasons)}
    return rec.get(key)


def _run_child(args_list: list[str], timeout_s: float | None) -> dict | None:
    popen_kwargs = {}
    if sys.platform.startswith("win"):
        popen_kwargs["creationflags"] = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
    proc = subprocess.Popen(
        [sys.executable, *args_list],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, **popen_kwargs,
    )
    try:
        stdout, stderr = proc.communicate(timeout=timeout_s)
    except subprocess.TimeoutExpired:
        # タイムアウト時は孫プロセスも含めて終わらせ、終了を待つ。
        if sys.platform.startswith("win"):
            subprocess.run(["taskkill", "/F", "/T", "/PID", str(proc.pid)],
                           capture_output=True, check=False)
        else:
            proc.kill()
        try:
            proc.communicate(timeout=30)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
        return {"valid": False, "invalid_reasons": [f"timeout ({timeout_s}s)"], "timed_out": True}
    record = None
    for line in (stdout or "").splitlines():
        if line.startswith("BENCH_JSON "):
            try:
                record = json.loads(line[len("BENCH_JSON "):])
                break
            except json.JSONDecodeError:
                record = None
                break
    if record is None:
        return {"valid": False, "invalid_reasons": [f"no BENCH_JSON line (exit {proc.returncode})"],
                "stderr_tail": (stderr or "")[-500:]}
    if proc.returncode != 0:
        record["valid"] = False
        record.setdefault("invalid_reasons", []).append(f"abnormal exit (exit {proc.returncode})")
    return record


def _write_json_atomic(out_path, payload, indent=None) -> None:
    """同じディレクトリの一時ファイルへ書き切ってから置き換える。

    置き換えに失敗した場合は既存ファイルを保持したまま例外を送出する。
    """
    path = Path(out_path)
    text = json.dumps(payload, ensure_ascii=False, indent=indent, default=str)
    fd, tmp_name = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(text)
        os.replace(tmp_name, path)
    except BaseException:
        try:
            Path(tmp_name).unlink(missing_ok=True)
        except OSError:
            pass
        raise


def _write_checkpoint(out_path, payload) -> None:
    if not out_path:
        return
    try:
        _write_json_atomic(out_path, payload, indent=1)
    except OSError as e:
        print(f"bench: checkpoint write failed: {e}", file=sys.stderr)


def _child_argv(mode, model_id, images_dir, provider, batch, workers, onnx_threads, warmup_images, repeat=1):
    return [
        str(Path(__file__).resolve()), "--child", "--mode", mode,
        "--model-id", model_id, "--images", str(images_dir), "--provider", provider,
        "--batch", str(batch), "--workers", str(workers),
        "--onnx-threads", str(onnx_threads), "--warmup-images", str(warmup_images),
        "--repeat", str(repeat),
    ]


def run_matrix(args) -> dict:

    work_root = Path(tempfile.mkdtemp(prefix="onnx-bench-"))
    fixture_dir, fixture_meta = _prepare_fixture(Path(args.images), int(args.target_images or 100), work_root)
    legacy_dir = Path(work_root) / "legacy-images"
    import shutil
    shutil.copytree(fixture_dir, legacy_dir)
    image_files = _image_paths(fixture_dir)
    image_count = len(image_files)

    env = _env_info(fixture_dir, image_files)
    models = list(TARGET_MODELS)
    providers = ["cuda", "cpu"]
    repeats = int(args.repeat or 3)
    warmup = int(args.warmup_images or 20)

    # legacy を先に測る（代表値とタイムアウト推定の基にする）。
    legacy_records: dict = {}
    legacy_agg: dict = {}
    for model_id in models:
        for provider in providers:
            reps = []
            hashes_by_rep = []
            for _rep in range(repeats):
                rec = _run_child(
                    _child_argv("legacy", model_id, legacy_dir, provider, 0, 0, int(args.onnx_threads or 0), warmup),
                    timeout_s=1800,
                )
                if rec is None:
                    rec = {"valid": False, "invalid_reasons": ["no result"]}
                reps.append(rec)
                if rec.get("hashes"):
                    hashes_by_rep.append(rec["hashes"])
            times = [r.get("seconds") for r in reps if r.get("seconds")]
            rep_s = representative_seconds(times)
            valid = bool(reps) and all(r.get("valid") for r in reps) and rep_s is not None and any(r.get("hashes") for r in reps)
            any_hashes = next((r["hashes"] for r in reps if r.get("hashes")), {})
            size = next((r.get("input_size") for r in reps if r.get("input_size")), None)
            fixed = next((r.get("fixed_dim") for r in reps if r.get("fixed_dim") is not None), None)
            provider_eff = next((r.get("provider_effective") for r in reps if r.get("provider_effective")), "")
            throughput = (image_count / rep_s) if rep_s else None
            legacy_agg[(model_id, provider)] = {
                "valid": valid,
                "representative_s": rep_s,
                "throughput": throughput,
                "self_agreement": legacy_self_agreement(hashes_by_rep) if hashes_by_rep else 0.0,
                "input_size": size,
                "fixed_dim": fixed,
                "provider_effective": provider_eff,
                "reps": reps,
                "hashes_rep1": hashes_by_rep[0] if hashes_by_rep else any_hashes,
            }
            legacy_records[f"{model_id}|{provider}"] = legacy_agg[(model_id, provider)]

    # 条件計画と予算削減。
    conditions: list[dict] = []
    for model_id in models:
        leg = legacy_agg.get((model_id, "cuda")) or legacy_agg.get((model_id, "cpu")) or {}
        size = leg.get("input_size") or 448
        for provider in providers:
            for batch in BATCH_GRID:
                for workers in WORKER_GRID:
                    conditions.append({
                        "model_id": model_id, "provider": provider,
                        "batch": batch, "workers": workers, "input_size": size,
                    })
    legacy_rep_seconds = {
        key: (value.get("representative_s") if value.get("valid") else None)
        for key, value in legacy_agg.items()
    }
    plan = plan_reductions(legacy_rep_seconds, repeats, conditions)
    planned = plan["conditions"]
    repeats = int(plan["repeat"])
    if repeats < int(args.repeat or 3):
        # 削減時は legacy の代表値・自己一致率・段階時間を最初の2反復から再計算する。
        for _entry in legacy_agg.values():
            _reps = (_entry.get("reps") or [])[:repeats]
            if not _reps:
                continue
            _times = [(r.get("seconds"), r) for r in _reps if r.get("seconds")]
            _rep_s = representative_seconds([s for s, _ in _times]) if _times else None
            _hashes = [r["hashes"] for r in _reps if r.get("hashes")]
            _entry["representative_s"] = _rep_s
            _entry["throughput"] = (image_count / _rep_s) if _rep_s else None
            _entry["self_agreement"] = legacy_self_agreement(_hashes) if _hashes else 0.0
            _entry["hashes_rep1"] = _hashes[0] if _hashes else {}
            _entry["valid"] = bool(_reps) and all(r.get("valid") for r in _reps) and _rep_s is not None and bool(_hashes)
            if _times:
                _best = min(_times, key=lambda sr: abs(sr[0] - _rep_s))[1] if _rep_s else _times[0][1]
                _entry["stages"] = _best.get("stages")
    raw_records: list[dict] = []
    _write_checkpoint(getattr(args, "out", None), {
        "stage": "legacy_done", "env": env, "fixture": fixture_meta,
        "legacy": {f"{k[0]}|{k[1]}": {kk: vv for kk, vv in v.items() if kk not in ("reps", "hashes_rep1")} for k, v in legacy_agg.items()},
        "legacy_hashes_rep1": {f"{k[0]}|{k[1]}": v.get("hashes_rep1", {}) for k, v in legacy_agg.items()},
        "plan": {"repeat": repeats, "reductions": plan["reductions"], "planned": len(planned)},
        "raw_records": raw_records,
    })

    # マトリクス実行（反復はラウンドロビン順）。
    groups: dict = {}
    for rep_index in range(repeats):
        for cond in planned:
            key = (cond["model_id"], cond["provider"])
            leg = legacy_agg.get(key, {})
            per_image = (leg.get("representative_s") / image_count) if leg.get("representative_s") and image_count else None
            timeout_s = (per_image * image_count * 10 + 60) if per_image else 1800
            rec = _run_child(
                _child_argv("pipeline", cond["model_id"], fixture_dir, cond["provider"],
                            cond["batch"], cond["workers"], int(args.onnx_threads or 0), warmup),
                timeout_s=timeout_s,
            )
            if rec is None:
                rec = {"valid": False, "invalid_reasons": ["no result"]}
            rec.setdefault("model_id", cond["model_id"])
            rec.setdefault("provider_requested", cond["provider"])
            rec.setdefault("batch_requested", cond["batch"])
            rec.setdefault("workers_requested", cond["workers"])
            rec.setdefault("input_size", cond["input_size"])
            groups.setdefault(key, {}).setdefault((cond["batch"], cond["workers"]), {"reps": [], "hashes": [], "hashes_by_rep": []})
            slot = groups[key][(cond["batch"], cond["workers"])]
            slot["reps"].append(rec)
            slot["hashes_by_rep"].append(rec.get("hashes") or {})
            raw_records.append({"cond": {**cond, "rep": rep_index}, "record": rec})
            _write_checkpoint(getattr(args, "out", None), {
                "stage": "matrix_partial", "raw_records": raw_records,
                "completed": len(raw_records), "planned_total": len(planned) * repeats,
            })
            if rec.get("hashes") and len(slot["hashes"]) == 0:
                slot["hashes"] = rec["hashes"]

    condition_records: dict = {}
    flat_groups: dict = {}
    for key, by_effective in groups.items():
        leg = legacy_agg.get(key, {})
        flat: list[dict] = []
        for (batch, workers), slot in by_effective.items():
            reps = slot["reps"]
            rep_s = representative_seconds([r.get("seconds") for r in reps])
            valid = all(r.get("valid") for r in reps) and rep_s is not None
            # 反復ごとにlegacyと比較し、時間代表値に使う全反復の最低一致率と
            # 最大の余分出力で判定する（初回反復だけでは不安定な出力を見逃す）。
            _per_rep = [txt_agreement(leg.get("hashes_rep1") or {}, h) for h in slot["hashes_by_rep"]]
            if not _per_rep:
                _per_rep = [txt_agreement(leg.get("hashes_rep1") or {}, slot["hashes"])]
            agreement = min(a for a, _, _ in _per_rep)
            extra = max(e for _, _, e in _per_rep)
            if extra >= 1:
                valid = False
            base = dict(reps[0]) if reps else {}
            base.update({
                "batch": batch, "workers": workers,
                "representative_s": rep_s,
                "seconds": rep_s,
                "image_count": image_count,
                "agreement": agreement,
                "extra_txt": extra,
                "valid": valid,
                "hashes": slot["hashes"],
            })
            flat.append(base)
        flat_groups[key] = flat
        condition_records[f"{key[0]}|{key[1]}"] = flat

    _planned_map: dict = {}
    for _c in planned:
        _planned_map.setdefault((_c["model_id"], _c["provider"]), []).append((_c["batch"], _c["workers"]))
    meta = {"logical_cores": os.cpu_count() or 1, "onnx_threads": int(args.onnx_threads or 0),
            "planned": _planned_map, "dropped_conditions": plan.get("unmeasured_conditions") or []}
    selection = build_selection(flat_groups, legacy_agg, meta) if not args.onnx_threads else {
        "note": "onnx_threads明示指定のため自動値表へは書き戻さない",
        "batch_table": engine_core.AUTO_BATCH_TABLE,
        "worker_table": engine_core.AUTO_WORKER_TABLE,
        "selections": {}, "effective": {}, "frozen_bands": [], "frozen_worker_classes": [],
        "revalidation": [], "unreached": [], "formula_limited": [], "unmeasured": ["onnx_threads明示指定"],
    }

    # 並行比較とスコア差（選択した実効組合せ。unmeasured の場合は対象外）。
    concurrent: dict = {}
    score_diff: dict = {}
    for key, eff in selection.get("effective", {}).items():
        model_id, provider = key.split("|")
        n_val = int(eff[0])
        if n_val >= 2 and not legacy_agg.get((model_id, provider), {}).get("fixed_dim"):
            rec = _run_child(
                _child_argv("concurrent", model_id, fixture_dir, provider, n_val, int(eff[1]), int(args.onnx_threads or 0), warmup, repeat=repeats),
                timeout_s=1800,
            )
            if rec:
                concurrent[key] = _child_value(rec, "concurrent")
        if n_val >= 2 and not legacy_agg.get((model_id, provider), {}).get("fixed_dim"):
            rec = _run_child(
                _child_argv("score", model_id, fixture_dir, provider, n_val, int(eff[1]), int(args.onnx_threads or 0), warmup, repeat=1),
                timeout_s=1800,
            )
            if rec:
                score_diff[key] = _child_value(rec, "score_diff")

    result = {
        "env": env,
        "fixture": fixture_meta,
        "work_root": str(work_root),
        "conditions": condition_records,
        "legacy": {k: {kk: vv for kk, vv in v.items() if kk not in ("reps", "hashes_rep1")} for k, v in legacy_records.items()},
        "legacy_hashes_rep1": {k: v.get("hashes_rep1", {}) for k, v in legacy_records.items()},
        "selection": selection,
        "revalidation": selection.get("revalidation", []),
        "reductions": plan["reductions"] + [f"推定 {plan['estimate_s']:.0f}s"],
        "unmeasured": selection.get("unmeasured", []) + [
            f"{c['model_id']}|{c['provider']} batch={c['batch']} workers={c['workers']}"
            for c in plan["unmeasured_conditions"]
        ],
        "concurrent": concurrent,
        "score_diff": score_diff,
        "repeat": repeats,
        "planned_conditions": len(planned),
    }
    return result


def run_single(args) -> dict:

    work_root = Path(tempfile.mkdtemp(prefix="onnx-bench-single-"))
    fixture_dir, fixture_meta = _prepare_fixture(Path(args.images), int(args.target_images or 100), work_root)
    legacy_dir = Path(work_root) / "legacy-images"
    import shutil
    shutil.copytree(fixture_dir, legacy_dir)
    image_files = _image_paths(fixture_dir)
    image_count = len(image_files)
    env = _env_info(fixture_dir, image_files)

    # 単一条件でも legacy を先に測る。無効・タイムアウト時は本条件を測らず、
    # 未計測として正常終了する（タイムアウト推定の基にもなる）。
    legacy_rec = _run_child(
        _child_argv("legacy", args.model_id, legacy_dir, args.provider, 0, 0, int(args.onnx_threads or 0), int(args.warmup_images or 20)),
        timeout_s=1800,
    )
    _legacy_valid = bool(
        legacy_rec and legacy_rec.get("valid") and legacy_rec.get("hashes") and legacy_rec.get("seconds"))
    if not _legacy_valid:
        return {
            "env": env, "fixture": fixture_meta, "work_root": str(work_root),
            "condition": {"valid": False, "unmeasured": True,
                          "invalid_reasons": ["legacy invalid or timed out; condition not measured"]},
            "legacy": legacy_rec, "agreement": None, "extra_txt": None,
            "concurrent": None, "score_diff": None, "unmeasured": True,
        }
    if getattr(args, "legacy", False):
        # --legacy 指定時はlegacyのみ計測して終了する（単一条件モード用）。
        return {
            "env": env, "fixture": fixture_meta, "work_root": str(work_root),
            "condition": legacy_rec, "legacy": legacy_rec,
            "agreement": None, "extra_txt": None,
            "concurrent": None, "score_diff": None, "unmeasured": False,
        }
    # legacy を先に測ってタイムアウトを決める（単一条件でも legacy を含む場合は先行）。
    per_image = None
    if legacy_rec and legacy_rec.get("seconds") and image_count:
        per_image = legacy_rec["seconds"] / image_count
    effective_n = int(args.batch or 0)
    rec = _run_child(
        _child_argv("pipeline", args.model_id, fixture_dir, args.provider, args.batch, args.workers, int(args.onnx_threads or 0), int(args.warmup_images or 20)),
        timeout_s=(per_image * image_count * 10 + 60) if per_image else 1800,
    )
    if rec is None:
        rec = {"valid": False, "invalid_reasons": ["no result"]}
    if rec.get("batch_effective"):
        effective_n = int(rec["batch_effective"])
    elif rec.get("final_cap"):
        effective_n = int(rec["final_cap"])

    agreement = None
    extra_txt = None
    if legacy_rec and legacy_rec.get("hashes") is not None and rec.get("hashes") is not None:
        agreement, _m, extra_txt = txt_agreement(legacy_rec["hashes"], rec["hashes"])
        rec["agreement"] = agreement
        rec["extra_txt"] = extra_txt

    concurrent = None
    if args.concurrent_compare and effective_n >= 2 and not rec.get("fixed_dim") and not rec.get("unsupported_reason"):
        conc = _run_child(
            _child_argv("concurrent", args.model_id, fixture_dir, args.provider, effective_n, args.workers, int(args.onnx_threads or 0), int(args.warmup_images or 20), repeat=1),
            timeout_s=1800,
        )
        concurrent = _child_value(conc, "concurrent")

    score = None
    if effective_n >= 2 and not rec.get("fixed_dim") and not rec.get("unsupported_reason"):
        sc = _run_child(
            _child_argv("score", args.model_id, fixture_dir, args.provider, effective_n, args.workers, int(args.onnx_threads or 0), int(args.warmup_images or 20), repeat=1),
            timeout_s=1800,
        )
        score = _child_value(sc, "score_diff")

    return {
        "env": env,
        "fixture": fixture_meta,
        "work_root": str(work_root),
        "condition": rec,
        "legacy": legacy_rec,
        "agreement": agreement,
        "extra_txt": extra_txt,
        "concurrent": concurrent,
        "score_diff": score,
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="ONNX pipeline benchmark (not shipped)")
    parser.add_argument("--child", action="store_true")
    parser.add_argument("--mode", default="pipeline", choices=["pipeline", "legacy", "concurrent", "score"])
    parser.add_argument("--model-id", default="pixai-tagger-v1.0")
    parser.add_argument("--images", default=None)
    parser.add_argument("--provider", default="cuda", choices=["cuda", "cpu"])
    parser.add_argument("--batch", type=int, default=0)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--onnx-threads", type=int, default=0)
    parser.add_argument("--repeat", type=int, default=3)
    parser.add_argument("--warmup-images", type=int, default=20)
    parser.add_argument("--target-images", type=int, default=100)
    parser.add_argument("--legacy", action="store_true", help="単一条件モードでlegacyのみを計測する")
    parser.add_argument("--concurrent-compare", action="store_true")
    parser.add_argument("--matrix", action="store_true")
    parser.add_argument("--out", default=None)
    args = parser.parse_args(argv)

    if args.child:
        return run_child(args)

    if args.images is None:
        import constants
        args.images = str(constants.BASE_DIR / "inputs")

    # モデルID検証（単一条件）
    if not args.matrix:
        from tagger_engine.registry import get_model_entry

        import constants
        entry = get_model_entry(args.model_id, constants.model_roots(), constants.pixai_model_dir())
        if entry is None or getattr(entry, "model_type", None) == "captioner":
            print(f"BENCH_JSON {json.dumps({'error': f'unknown or captioner model-id: {args.model_id}', 'valid': False}, ensure_ascii=False)}")
            return 2

    result = run_matrix(args) if args.matrix else run_single(args)
    print("BENCH_JSON " + json.dumps(result, ensure_ascii=False))
    if args.out:
        _write_json_atomic(args.out, result, indent=1)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
