"""計測スクリプト bench_onnx_pipeline の判定ロジックの単体テスト（合成JSON）。"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))

import bench_onnx_pipeline as bench


def test_representative_seconds_rules():
    assert bench.representative_seconds([3.0]) == 3.0
    assert bench.representative_seconds([2.0, 5.0]) == 5.0  # 2回は大きい方
    assert bench.representative_seconds([1.0, 5.0, 3.0]) == 3.0  # 3回は中央値
    assert bench.representative_seconds([]) is None


def test_txt_agreement_counts_extra_and_missing():
    legacy = {"a.txt": "1", "b.txt": "2", "c.txt": "3"}
    cond = {"a.txt": "1", "b.txt": "X", "d.txt": "9"}
    rate, matched, extra = bench.txt_agreement(legacy, cond)
    assert matched == 1
    assert extra == 1
    assert rate == 1 / 3


def test_legacy_self_agreement_minimum():
    reps = [{"a": "1", "b": "2"}, {"a": "1", "b": "2"}, {"a": "1", "b": "X", "c": "3"}]
    # 1反復目対3反復目: 分母は大きい方3、一致1。
    assert bench.legacy_self_agreement(reps) == 1 / 3
    assert bench.legacy_self_agreement([{"a": "1"}]) == 1.0


def _cand(batch, workers, thr):
    return {"batch": batch, "workers": workers, "throughput": thr}


def test_select_condition_picks_smallest_within_97_percent():
    cands = [_cand(16, 4, 100.0), _cand(4, 2, 98.0), _cand(2, 1, 96.0), _cand(1, 1, 50.0)]
    chosen = bench.select_condition(cands, legacy_throughput=90.0)
    assert (chosen["batch"], chosen["workers"]) == (4, 2)


def test_select_condition_none_when_below_legacy_ratio():
    cands = [_cand(4, 2, 80.0)]
    assert bench.select_condition(cands, legacy_throughput=100.0) is None


def test_plan_reductions_drops_invalid_legacy_keys():
    legacy = {("m1", "cuda"): 10.0, ("m2", "cpu"): None}
    conditions = [
        {"model_id": "m1", "provider": "cuda", "batch": 1, "workers": 1, "input_size": 448},
        {"model_id": "m2", "provider": "cpu", "batch": 1, "workers": 1, "input_size": 448},
    ]
    plan = bench.plan_reductions(legacy, 3, conditions)
    assert [c["model_id"] for c in plan["conditions"]] == ["m1"]
    assert len(plan["unmeasured_conditions"]) == 1


def test_plan_reductions_reduces_repeat_first():
    legacy = {("m1", "cuda"): 1000.0}
    conditions = [
        {"model_id": "m1", "provider": "cuda", "batch": b, "workers": w, "input_size": 448}
        for b in (1, 2, 4, 8, 16) for w in (1, 2, 4)
    ]
    plan = bench.plan_reductions(legacy, 3, conditions)
    assert plan["repeat"] == 2
    assert any("反復を2へ" in r for r in plan["reductions"])
    assert 0 < len(plan["conditions"]) <= 15


def _group_record(model, provider, batch, workers, seconds, agreement=1.0, valid=True, size=448):
    return {
        "model_id": model, "provider_requested": provider,
        "provider_effective": "CUDAExecutionProvider" if provider == "cuda" else "CPUExecutionProvider",
        "batch": batch, "workers": workers,
        "representative_s": seconds, "seconds": seconds,
        "image_count": 100, "agreement": agreement, "extra_txt": 0,
        "valid": valid, "input_size": size,
    }


def _legacy(throughput=10.0, self_agreement=1.0, valid=True, size=448, provider="cuda"):
    return {
        "valid": valid, "throughput": throughput, "self_agreement": self_agreement,
        "input_size": size,
        "provider_effective": "CUDAExecutionProvider" if provider == "cuda" else "CPUExecutionProvider",
        "fixed_dim": None,
    }


def test_build_selection_picks_and_maps_minimum():
    groups = {
        ("pixai-tagger-v1.0", "cuda"): [
            _group_record("pixai-tagger-v1.0", "cuda", 1, 1, 20.0, size=1008),
            _group_record("pixai-tagger-v1.0", "cuda", 4, 2, 10.0, size=1008),
            _group_record("pixai-tagger-v1.0", "cuda", 16, 4, 9.8, size=1008),
        ],
    }
    legacy = {("pixai-tagger-v1.0", "cuda"): _legacy(throughput=5.0, size=1008)}
    sel = bench.build_selection(groups, legacy, {"logical_cores": 20, "onnx_threads": 0})
    chosen = sel["selections"]["pixai-tagger-v1.0|cuda"]
    assert (chosen["batch"], chosen["workers"]) == (4, 2)
    assert sel["batch_table"]["gpu"]["large"] == 4


def test_build_selection_agreement_gate_excludes_condition():
    groups = {
        ("m", "cuda"): [
            _group_record("m", "cuda", 4, 2, 10.0, agreement=0.90),   # ゲート99%未満
            _group_record("m", "cuda", 1, 1, 12.0, agreement=1.0),
        ],
    }
    legacy = {("m", "cuda"): _legacy(throughput=5.0, self_agreement=1.0)}
    sel = bench.build_selection(groups, legacy, {"logical_cores": 20, "onnx_threads": 0})
    chosen = sel["selections"]["m|cuda"]
    assert (chosen["batch"], chosen["workers"]) == (1, 1)


def test_build_selection_legacy_unstable_freezes_shared_cells():
    groups = {
        ("m1", "cuda"): [_group_record("m1", "cuda", 4, 2, 10.0)],
        ("m2", "cuda"): [_group_record("m2", "cuda", 4, 2, 10.0)],
    }
    legacy = {
        ("m1", "cuda"): _legacy(throughput=5.0, self_agreement=0.90),  # 95%未満で凍結
        ("m2", "cuda"): _legacy(throughput=5.0, self_agreement=1.0),
    }
    sel = bench.build_selection(groups, legacy, {"logical_cores": 20, "onnx_threads": 0})
    assert "gpu" in sel["frozen_worker_classes"]
    assert sel["selections"] == {}
    # 凍結中は初期値のまま。
    assert sel["batch_table"]["gpu"]["small"] == 16
    assert sel["worker_table"]["gpu"] == 4


def test_build_selection_no_candidate_falls_back_to_1_1():
    groups = {
        ("m", "cpu"): [_group_record("m", "cpu", 4, 2, 50.0)],
    }
    legacy = {("m", "cpu"): _legacy(throughput=10.0, provider="cpu")}
    sel = bench.build_selection(groups, legacy, {"logical_cores": 20, "onnx_threads": 0})
    # legacy比97%未満のため後退。
    assert sel["selections"]["m|cpu"]["fallback"] is True
    assert sel["batch_table"]["cpu"]["small"] == 1


def test_plan_reductions_cpu_drops_are_recorded_unmeasured():
    legacy = {("m1", "cpu"): 1000.0}
    conditions = [
        {"model_id": "m1", "provider": "cpu", "batch": b, "workers": w,
         "input_size": 1008}
        for b in (1, 2, 4, 8, 16) for w in (1, 2, 4)
    ]
    plan = bench.plan_reductions(legacy, 3, conditions)
    dropped = {(c["batch"], c["workers"]) for c in plan["unmeasured_conditions"]}
    assert (16, 4) in dropped or (8, 4) in dropped or len(dropped) >= 1
    assert plan["repeat"] == 2


def test_plan_reductions_never_increases_repeat_one():
    legacy = {("m1", "cuda"): 100000.0}
    conditions = [
        {"model_id": "m1", "provider": "cuda", "batch": 16, "workers": 4, "input_size": 448},
    ]
    plan = bench.plan_reductions(legacy, 1, conditions)
    assert plan["repeat"] == 1


def test_build_selection_partial_cell_is_unmeasured():
    # 計画の全組合せのうち1つが欠落している -> セルは未計測で初期値のまま。
    groups = {
        ("m", "cuda"): [_group_record("m", "cuda", 4, 2, 10.0)],
    }
    legacy = {("m", "cuda"): _legacy(throughput=5.0)}
    meta = {"logical_cores": 20, "onnx_threads": 0,
            "planned": {("m", "cuda"): [(4, 2), (16, 4)]}}
    sel = bench.build_selection(groups, legacy, meta)
    assert sel["selections"] == {}
    assert sel["batch_table"]["gpu"]["small"] == 16
    assert any("未計測" in u for u in sel["unmeasured"])


def test_build_selection_dropped_conditions_freeze_cell():
    groups = {
        ("m", "cpu"): [_group_record("m", "cpu", 4, 2, 10.0)],
    }
    legacy = {("m", "cpu"): _legacy(throughput=5.0, provider="cpu")}
    meta = {"logical_cores": 20, "onnx_threads": 0,
            "dropped_conditions": [{"model_id": "m", "provider": "cpu", "batch": 16,
                                     "workers": 4, "input_size": 1008}]}
    sel = bench.build_selection(groups, legacy, meta)
    # CPU大帯セルとCPUワーカー分類は未計測（初期値のまま・選択写像しない）。
    assert sel["batch_table"]["cpu"]["large"] == 4
    assert sel["worker_table"]["cpu"] == 2
    assert ("cpu", "large") not in [(s["provider_class"], s["band"]) for s in sel["selections"].values()]


def test_build_selection_revalidation_raises_shared_worker():
    def rec(model, batch, workers, sec):
        return _group_record(model, "cuda", batch, workers, sec)

    groups = {
        ("a", "cuda"): [rec("a", 16, 1, 10.0), rec("a", 16, 2, 10.0), rec("a", 16, 4, 9.8)],
        ("b", "cuda"): [rec("b", 16, 1, 20.0), rec("b", 16, 2, 10.0), rec("b", 16, 4, 9.8)],
    }
    legacy = {
        ("a", "cuda"): _legacy(throughput=5.0),
        ("b", "cuda"): _legacy(throughput=5.0),
    }
    sel = bench.build_selection(groups, legacy, {"logical_cores": 20, "onnx_threads": 0})
    # 共有ワーカー表が1のままだと b が97%未満になるため、2へ引き上げて再検証する。
    assert sel["worker_table"]["gpu"] == 2
    assert any("引上げ" in r for r in sel["revalidation"])


def test_build_selection_formula_limit_terminates():
    groups = {
        ("m", "cuda"): [
            _group_record("m", "cuda", 4, 1, 20.0),
            _group_record("m", "cuda", 4, 4, 10.0),
        ],
    }
    legacy = {("m", "cuda"): _legacy(throughput=5.0)}
    # 1コア環境では式のワーカー上限が1で、表を上げても実効値は変わらない。
    sel = bench.build_selection(groups, legacy, {"logical_cores": 1, "onnx_threads": 0})
    assert sel["formula_limited"], sel
    assert sel["effective"]["m|cuda"][1] == 1


def test_build_selection_frozen_beats_fallback():
    # legacy不安定で凍結されるセルは 1/1 後退ではなく未計測（初期値）のまま。
    groups = {
        ("m", "cuda"): [_group_record("m", "cuda", 4, 2, 50.0)],
    }
    legacy = {("m", "cuda"): _legacy(throughput=10.0, self_agreement=0.80)}
    sel = bench.build_selection(groups, legacy, {"logical_cores": 20, "onnx_threads": 0})
    assert sel["selections"] == {}
    assert sel["batch_table"]["gpu"]["small"] == 16


def test_build_selection_mapping_copies_selection_above_initial():
    # CPU小帯の初期値は4だが、選択値16は初期値を上回ってもそのまま写す。
    groups = {
        ("m", "cpu"): [
            _group_record("m", "cpu", 16, 4, 10.0),
            _group_record("m", "cpu", 1, 1, 20.0),
        ],
    }
    legacy = {("m", "cpu"): _legacy(throughput=5.0, provider="cpu")}
    sel = bench.build_selection(groups, legacy, {"logical_cores": 20, "onnx_threads": 0})
    assert sel["batch_table"]["cpu"]["small"] == 16


def test_warmup_uses_at_least_two_batches(tmp_path):
    import bench_onnx_pipeline as bench_mod
    from tagger_engine.core import PreparedItem

    for i in range(4):
        (tmp_path / f"w_{i}.png").write_bytes(b"x")

    class _FakeTagger:
        def __init__(self):
            self.prepare_calls = 0
            self.infer_shapes = []

        def prepare_one(self, path):
            self.prepare_calls += 1
            item = PreparedItem()
            item.tensor = __import__("numpy").zeros((3, 2, 2), dtype="float32")
            return item

        def infer_prepared(self, items, thresholds=None, max_tags=None, stats=None):
            self.infer_shapes.append(len(items))
            return [object() for _ in items]

    fake = _FakeTagger()
    bench_mod._warmup(fake, {}, tmp_path, batch_eff=8, warmup_images=2, fixed_dim=None)
    # 最低2バッチ分(16枚分)の準備を試みる。
    assert fake.prepare_calls >= 16
    assert fake.infer_shapes[0] == 8


def test_build_selection_multistep_worker_raise():
    # 対象モデルはワーカーを2段上げないと97%に届かない。1段目で止めないこと。
    def rec(model, workers, sec):
        return _group_record(model, "cuda", 16, workers, sec)

    groups = {
        ("a", "cuda"): [rec("a", 1, 10.0), rec("a", 2, 10.0), rec("a", 4, 9.8)],
        ("b", "cuda"): [rec("b", 1, 20.0), rec("b", 2, 16.0), rec("b", 4, 9.8)],
    }
    legacy = {
        ("a", "cuda"): _legacy(throughput=5.0),
        ("b", "cuda"): _legacy(throughput=5.0),
    }
    sel = bench.build_selection(groups, legacy, {"logical_cores": 20, "onnx_threads": 0})
    assert sel["worker_table"]["gpu"] == 4
    raises = [r for r in sel["revalidation"] if "ワーカー" in r]
    assert len(raises) >= 2


def test_build_selection_fallback_model_stays_1_1():
    def rec(model, batch, workers, sec):
        return _group_record(model, "cpu", batch, workers, sec)

    groups = {
        # a は legacy 比97%未満しか出せず後退。b はワーカー引上げで届く。
        ("a", "cpu"): [rec("a", 4, 2, 50.0)],
        ("b", "cpu"): [rec("b", 4, 1, 20.0), rec("b", 4, 2, 12.0), rec("b", 4, 4, 10.0)],
    }
    legacy = {
        ("a", "cpu"): _legacy(throughput=10.0, provider="cpu"),
        ("b", "cpu"): _legacy(throughput=5.0, provider="cpu"),
    }
    sel = bench.build_selection(groups, legacy, {"logical_cores": 20, "onnx_threads": 0})
    assert sel["selections"]["a|cpu"]["fallback"] is True
    assert sel["effective"]["a|cpu"] == [1, 1]


def test_build_selection_provider_mismatch_excluded():
    bad = _group_record("m", "cuda", 16, 4, 10.0)
    bad["provider_effective"] = "CPUExecutionProvider"  # 要求は cuda
    good = _group_record("m", "cuda", 1, 1, 12.0)
    groups = {("m", "cuda"): [bad, good]}
    legacy = {("m", "cuda"): _legacy(throughput=5.0)}
    sel = bench.build_selection(groups, legacy, {"logical_cores": 20, "onnx_threads": 0})
    chosen = sel["selections"]["m|cuda"]
    assert (chosen["batch"], chosen["workers"]) == (1, 1)


def test_build_selection_unknown_size_freezes_all_bands():
    groups = {
        ("m", "cuda"): [_group_record("m", "cuda", 4, 2, 10.0)],
    }
    legacy = {("m", "cuda"): {"valid": False, "throughput": None, "self_agreement": 1.0,
                              "input_size": None, "provider_effective": "CUDAExecutionProvider",
                              "fixed_dim": None}}
    sel = bench.build_selection(groups, legacy, {"logical_cores": 20, "onnx_threads": 0})
    assert set(sel["frozen_bands"]) == {"gpu|large", "gpu|small"}
    assert sel["selections"] == {}


def test_child_value_discards_invalid_child_results():
    bad = {"valid": False, "invalid_reasons": ["provider mismatch"],
           "concurrent": {"single_s": 1.0, "split_s": 0.5}}
    value = bench._child_value(bad, "concurrent")
    assert value["valid"] is False
    assert "single_s" not in value
    good = {"valid": True, "concurrent": {"single_s": 1.0}}
    assert bench._child_value(good, "concurrent") == {"single_s": 1.0}
    assert bench._child_value(None, "concurrent")["valid"] is False


def test_run_child_launches_real_subprocess(tmp_path):
    # _child_valueへの直接入力だけでは子プロセス起動（Popen引数）や
    # BENCH_JSONの受け渡しは検証できない。モデル/GPUなしで実子を起動する。
    script = tmp_path / "child_stub.py"
    script.write_text(
        "import json\n"
        "print('BENCH_JSON ' + json.dumps({'valid': True, 'value': 42}))\n",
        encoding="utf-8")
    record = bench._run_child([str(script)], timeout_s=30)
    assert record is not None
    assert record["valid"] is True
    assert record["value"] == 42


def test_build_selection_gated_out_combo_not_accepted_as_effective():
    # (16,4) は速いが一致率ゲート未満。再検証でも実効組合せとして受理しない。
    fast_ungated = _group_record("m", "cuda", 16, 4, 10.0, agreement=0.50)
    gated = _group_record("m", "cuda", 16, 2, 10.2, agreement=1.0)
    gated1 = _group_record("m", "cuda", 16, 1, 10.4, agreement=1.0)
    groups = {("m", "cuda"): [fast_ungated, gated, gated1]}
    legacy = {("m", "cuda"): _legacy(throughput=5.0)}
    sel = bench.build_selection(groups, legacy, {"logical_cores": 20, "onnx_threads": 0})
    assert sel["effective"]["m|cuda"] != [16, 4]
