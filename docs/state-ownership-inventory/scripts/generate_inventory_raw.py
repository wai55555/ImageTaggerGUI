"""状態所有権棚卸しの生データ生成スクリプト（読み取り専用）。

使い方:
    python generate_inventory_raw.py [--root <repo root>] [--out <出力ディレクトリ>]

- src/ 配下を AST で走査し、MainWindow への self.<属性> 代入・読み取り、
  衛星5ファイルの self.mw.<属性> 書き込み/読み取り/メソッド呼び出し、
  衛星側の自前状態、テスト側の依存箇所を JSON と要約 Markdown に出す。
- リポジトリは一切変更しない。出所や識別子は出力に含めない。
"""
from __future__ import annotations

import argparse
import ast
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

SATELLITES = [
    "worker_host.py",
    "startup_prompts.py",
    "settings_binding.py",
    "tag_panel.py",
    "model_mode_controller.py",
]
MAIN_FILE = "main_window.py"


def line_text(lines: list[str], lineno: int) -> str:
    if 1 <= lineno <= len(lines):
        return lines[lineno - 1].strip()
    return ""


def stmt_count(fn: ast.FunctionDef) -> int:
    """docstring を除いた本体の文の数。"""
    body = list(fn.body)
    if (
        body
        and isinstance(body[0], ast.Expr)
        and isinstance(body[0].value, ast.Constant)
        and isinstance(body[0].value.value, str)
    ):
        body = body[1:]
    return len(body)


def target_attrs(node: ast.expr) -> list[str]:
    """代入ターゲットから self.<name> / self.mw.<name> の属性名を取り出す。"""
    out: list[str] = []
    if isinstance(node, ast.Attribute):
        v = node.value
        if isinstance(v, ast.Name) and v.id == "self":
            out.append(node.attr)
        elif (
            isinstance(v, ast.Attribute)
            and v.attr == "mw"
            and isinstance(v.value, ast.Name)
            and v.value.id == "self"
        ):
            out.append("mw." + node.attr)
    elif isinstance(node, (ast.Tuple, ast.List)):
        for elt in node.elts:
            out.extend(target_attrs(elt))
    elif isinstance(node, ast.Starred):
        out.extend(target_attrs(node.value))
    return out


class Visitor(ast.NodeVisitor):
    def __init__(self, fname: str, lines: list[str]):
        self.fname = fname
        self.lines = lines
        self.class_stack: list[str] = []
        self.method_stack: list[str] = []
        # (kind, attr) -> list of records ; kind: assign/augassign/read/call
        self.records: list[dict] = []

    def _ctx(self) -> dict:
        return {
            "file": self.fname,
            "class": self.class_stack[-1] if self.class_stack else None,
            "method": self.method_stack[-1] if self.method_stack else None,
        }

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        self.class_stack.append(node.name)
        self.generic_visit(node)
        self.class_stack.pop()

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        self.method_stack.append(node.name)
        self.generic_visit(node)
        self.method_stack.pop()

    visit_AsyncFunctionDef = visit_FunctionDef

    def _record(self, kind: str, attr: str, lineno: int, text: str) -> None:
        rec = self._ctx()
        rec.update(kind=kind, attr=attr, line=lineno, text=text[:160])
        self.records.append(rec)

    def visit_Assign(self, node: ast.Assign) -> None:
        text = line_text(self.lines, node.lineno)
        for t in node.targets:
            for a in target_attrs(t):
                self._record("assign", a, node.lineno, text)
            # ネスト書き込み: self.mw.<root>.<sub> = ... を root 単位で記録
            if isinstance(t, ast.Attribute):
                chain = []
                cur: ast.expr = t
                while isinstance(cur, ast.Attribute):
                    chain.append(cur.attr)
                    cur = cur.value
                chain.reverse()  # 例: ['mw', 'settings', 'window', 'geometry']
                if len(chain) >= 3 and chain[0] == "mw" and isinstance(cur, ast.Name) and cur.id == "self":
                    self._record("assign_nested", "mw." + chain[1], node.lineno, text)
        self.generic_visit(node)

    def visit_AnnAssign(self, node: ast.AnnAssign) -> None:
        text = line_text(self.lines, node.lineno)
        for a in target_attrs(node.target):
            self._record("assign", a, node.lineno, text)
        self.generic_visit(node)

    def visit_AugAssign(self, node: ast.AugAssign) -> None:
        text = line_text(self.lines, node.lineno)
        for a in target_attrs(node.target):
            self._record("augassign", a, node.lineno, text)
        self.generic_visit(node)

    def visit_Attribute(self, node: ast.Attribute) -> None:
        # 代入ターゲットは Assign 側で拾うので、Load のみ読み取りとして記録
        if isinstance(node.ctx, ast.Load):
            v = node.value
            text = line_text(self.lines, node.lineno)
            if isinstance(v, ast.Name) and v.id == "self":
                self._record("read", node.attr, node.lineno, text)
            elif (
                isinstance(v, ast.Attribute)
                and v.attr == "mw"
                and isinstance(v.value, ast.Name)
                and v.value.id == "self"
            ):
                self._record("read", "mw." + node.attr, node.lineno, text)
        self.generic_visit(node)

    def visit_Call(self, node: ast.Call) -> None:
        f = node.func
        if isinstance(f, ast.Attribute):
            v = f.value
            text = line_text(self.lines, node.lineno)
            if (
                isinstance(v, ast.Attribute)
                and v.attr == "mw"
                and isinstance(v.value, ast.Name)
                and v.value.id == "self"
            ):
                self._record("call", "mw." + f.attr, node.lineno, text)
        self.generic_visit(node)


def parse_file(path: Path) -> tuple[ast.Module, list[str]]:
    src = path.read_text(encoding="utf-8", errors="replace")
    return ast.parse(src, filename=path.name), src.splitlines()


def main() -> int:
    ap = argparse.ArgumentParser()
    script_dir = Path(__file__).resolve().parent
    default_root = script_dir.parents[2]
    ap.add_argument("--root", type=Path, default=default_root)
    ap.add_argument("--out", type=Path, default=script_dir.parent / "raw")
    args = ap.parse_args()
    root: Path = args.root.resolve()
    out: Path = args.out
    out.mkdir(parents=True, exist_ok=True)
    src_dir = root / "src"
    tests_dir = root / "tests"

    # --- ファイル一覧と行数 -------------------------------------------------
    file_lines: dict[str, int] = {}
    trees: dict[str, ast.Module] = {}
    file_text: dict[str, list[str]] = {}
    for p in sorted(src_dir.glob("*.py")):
        tree, lines = parse_file(p)
        trees[p.name] = tree
        file_text[p.name] = lines
        file_lines[p.name] = len(lines)

    # --- MainWindow: メソッドと属性 ----------------------------------------
    mw_class = None
    for node in trees[MAIN_FILE].body:
        if isinstance(node, ast.ClassDef) and node.name == "MainWindow":
            mw_class = node
            break
    assert mw_class is not None, "MainWindow が見つからない"

    methods = []
    for node in mw_class.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            methods.append(
                {
                    "name": node.name,
                    "line": node.lineno,
                    "end_line": node.end_lineno,
                    "stmts": stmt_count(node),
                    "stmts_incl_docstring": len(node.body),
                    "decorators": [ast.unparse(d) for d in node.decorator_list],
                }
            )
    method_names = {m["name"] for m in methods}

    # 全 src の走査
    all_records: list[dict] = []
    for fname in sorted(trees):
        v = Visitor(fname, file_text[fname])
        v.visit(trees[fname])
        all_records.extend(v.records)

    mw_assign_attrs = sorted(
        {
            r["attr"]
            for r in all_records
            if r["file"] == MAIN_FILE
            and r["class"] == "MainWindow"
            and r["kind"] in ("assign", "augassign")
            and not r["attr"].startswith("mw.")
        }
    )

    def in_main_window(r: dict) -> bool:
        return r["file"] == MAIN_FILE and r["class"] == "MainWindow"

    def in_satellite(r: dict) -> bool:
        return r["file"] in SATELLITES

    inventory = []
    for attr in mw_assign_attrs:
        assigns_mw = [
            r for r in all_records
            if in_main_window(r) and r["attr"] == attr and r["kind"] in ("assign", "augassign")
        ]
        reads_mw = [
            r for r in all_records
            if in_main_window(r) and r["attr"] == attr and r["kind"] == "read"
        ]
        writes_sat = [
            r for r in all_records
            if in_satellite(r) and r["attr"] == "mw." + attr and r["kind"] in ("assign", "augassign")
        ]
        reads_sat = [
            r for r in all_records
            if in_satellite(r) and r["attr"] == "mw." + attr and r["kind"] == "read"
        ]
        # 初期化場所: MainWindow.__init__ 内の最初の代入を優先
        init_places = [r for r in assigns_mw if r["method"] == "__init__"]
        chosen = init_places[0] if init_places else (assigns_mw[0] if assigns_mw else None)
        inventory.append(
            {
                "attr": attr,
                "init": (
                    {"file": chosen["file"], "line": chosen["line"], "text": chosen["text"]}
                    if chosen
                    else None
                ),
                "mw_assign_count": len(assigns_mw),
                "mw_assign_methods": sorted({r["method"] for r in assigns_mw if r["method"]}),
                "mw_assign_sample": [
                    {"line": r["line"], "text": r["text"]} for r in assigns_mw[:3]
                ],
                "mw_read_count": len(reads_mw),
                "sat_write_count": len(writes_sat),
                "sat_writes": [
                    {"file": r["file"], "line": r["line"], "method": r["method"], "text": r["text"]}
                    for r in writes_sat
                ],
                "sat_read_count": len(reads_sat),
                "sat_read_files": sorted({r["file"] for r in reads_sat}),
            }
        )

    # --- 衛星からのメソッド呼び出し集約 --------------------------------------
    sat_calls = [r for r in all_records if in_satellite(r) and r["kind"] == "call"]
    call_agg: dict[str, dict] = {}
    for r in sat_calls:
        name = r["attr"][len("mw."):]
        e = call_agg.setdefault(
            name,
            {"method": name, "is_mainwindow_method": name in method_names, "calls": []},
        )
        e["calls"].append({"file": r["file"], "line": r["line"], "method": r["method"]})
    for e in call_agg.values():
        e["count"] = len(e["calls"])
        e["files"] = sorted({c["file"] for c in e["calls"]})

    # --- 衛星側の自前状態 ------------------------------------------------------
    sat_own_state = []
    for fname in SATELLITES:
        recs = [
            r for r in all_records
            if r["file"] == fname
            and r["kind"] in ("assign", "augassign")
            and not r["attr"].startswith("mw.")
            and r["attr"] != "mw"
        ]
        for r in recs:
            sat_own_state.append(
                {
                    "file": fname,
                    "class": r["class"],
                    "method": r["method"],
                    "attr": r["attr"],
                    "line": r["line"],
                    "text": r["text"],
                }
            )
    # 衛星モジュールのモジュール変数（代入）
    module_globals = []
    for fname in SATELLITES + [MAIN_FILE]:
        for node in trees[fname].body:
            if isinstance(node, ast.Assign):
                for t in node.targets:
                    if isinstance(t, ast.Name):
                        module_globals.append(
                            {"file": fname, "name": t.id, "line": node.lineno,
                             "text": line_text(file_text[fname], node.lineno)[:160]}
                        )
            elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
                module_globals.append(
                    {"file": fname, "name": node.target.id, "line": node.lineno,
                     "text": line_text(file_text[fname], node.lineno)[:160]}
                )

    # self.mw を含む行（carrep: 仕様の324行の再現用、テキスト grep ベース）
    sat_mw_lines = {}
    total = 0
    for fname in SATELLITES:
        n = sum(1 for ln in file_text[fname] if "self.mw" in ln)
        sat_mw_lines[fname] = n
        total += n
    sat_mw_lines["TOTAL"] = total

    # --- スレッド/タイマー/ダイアログ関連のテキスト検索 -------------------------
    thread_keywords = [
        "QThread(", "threading.Thread", "QTimer(", ".start()", "deleteLater",
        "finished.connect", "wait(", "quit(", "terminate(", "requestInterruption",
        "setParent(", "moveToThread",
    ]
    thread_hits = []
    for fname in sorted(trees):
        for i, ln in enumerate(file_text[fname], 1):
            for kw in thread_keywords:
                if kw in ln:
                    thread_hits.append(
                        {"file": fname, "line": i, "kw": kw, "text": ln.strip()[:200]}
                    )
                    break

    # --- 衛星だけが作る MW 属性（65属性の外） -----------------------------------
    sat_only_attrs = {}
    for r in all_records:
        if in_satellite(r) and r["attr"].startswith("mw.") and r["kind"] in ("assign", "augassign"):
            name = r["attr"][len("mw."):]
            if name not in mw_assign_attrs:
                sat_only_attrs.setdefault(name, []).append(
                    {"file": r["file"], "line": r["line"], "method": r["method"], "text": r["text"]}
                )

    # --- テスト ---------------------------------------------------------------
    test_py_files = sorted(tests_dir.glob("test_*.py"))
    all_test_files = sorted(p for p in tests_dir.iterdir() if p.is_file())
    test_count = 0
    for p in test_py_files:
        t, _ = parse_file(p)
        for node in ast.walk(t):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name.startswith("test_"):
                test_count += 1
    # メインウィンドウ属性へのテスト側参照（.attr アクセスを数える）
    test_attr_refs: dict[str, int] = {}
    test_attr_assigns: dict[str, int] = {}
    for attr in mw_assign_attrs:
        pat = re.compile(r"\." + re.escape(attr) + r"\b")
        refs = 0
        assigns = 0
        for p in test_py_files:
            text = p.read_text(encoding="utf-8", errors="replace")
            refs += len(pat.findall(text))
            assigns += len(re.findall(r"\." + re.escape(attr) + r"\s*=(?!=)", text))
        test_attr_refs[attr] = refs
        test_attr_assigns[attr] = assigns
    # monkeypatch / setattr / モジュール属性差し替えの行
    patch_lines = []
    patch_pat = re.compile(r"monkeypatch|setattr\(|patch\.object|unittest\.mock|Mock\(|Fake")
    mw_module_assign = re.compile(r"main_window\.([A-Za-z_][A-Za-z0-9_]*)\s*=(?!=)")
    for p in test_py_files:
        for i, ln in enumerate(p.read_text(encoding="utf-8", errors="replace").splitlines(), 1):
            if patch_pat.search(ln) or mw_module_assign.search(ln):
                patch_lines.append({"file": p.name, "line": i, "text": ln.strip()[:200]})
    mw_module_names = Counter()
    for p in test_py_files:
        for m in mw_module_assign.finditer(p.read_text(encoding="utf-8", errors="replace")):
            mw_module_names[m.group(1)] += 1

    def _setattr_counts() -> Counter:
        c: Counter = Counter()
        pat = re.compile(r"(?:monkeypatch\.setattr|setattr)\(\s*main_window\s*,\s*[\"']([A-Za-z_][A-Za-z0-9_]*)[\"']")
        for p in test_py_files:
            for m in pat.finditer(p.read_text(encoding="utf-8", errors="replace")):
                c[m.group(1)] += 1
        return c

    def _setattr_instance_counts() -> Counter:
        c = Counter()
        pat = re.compile(r"(?:monkeypatch\.setattr|setattr)\(\s*(?:mw|window|win|self\.mw)\s*,\s*[\"']([A-Za-z_][A-Za-z0-9_]*)[\"']")
        for p in test_py_files:
            for m in pat.finditer(p.read_text(encoding="utf-8", errors="replace")):
                c[m.group(1)] += 1
        return c

    data = {
        "head_note": "基準は実行時に --root で与えたツリー（手順書は作業開始時に git で確認する）",
        "file_lines": {k: file_lines[k] for k in [MAIN_FILE] + SATELLITES},
        "main_window": {
            "methods": len(methods),
            "one_stmt_methods": sum(1 for m in methods if m["stmts"] == 1),
            "one_stmt_names": sorted(m["name"] for m in methods if m["stmts"] == 1),
            "method_list": methods,
        },
        "mw_attr_count": len(mw_assign_attrs),
        "mw_attrs": mw_assign_attrs,
        "inventory": inventory,
        "sat_mw_lines": sat_mw_lines,
        "sat_mw_lines_total": total,
        "sat_write_total": sum(1 for r in all_records if in_satellite(r) and r["kind"] in ("assign", "augassign") and r["attr"].startswith("mw.")),
        "sat_nested_writes": [
            {"file": r["file"], "line": r["line"], "class": r["class"], "method": r["method"], "root": r["attr"], "text": r["text"]}
            for r in all_records
            if in_satellite(r) and r["kind"] == "assign_nested"
        ],
        "sat_calls_aggregated": sorted(call_agg.values(), key=lambda e: (-e["count"], e["method"])),
        "sat_calls_total": len(sat_calls),
        "sat_own_state": sat_own_state,
        "sat_only_assign_attrs": sat_only_attrs,
        "module_globals": module_globals,
        "thread_hits": thread_hits,
        "tests": {
            "total_files_in_tests_dir": len(all_test_files),
            "test_files": len(test_py_files),
            "def_test_count": test_count,
            "attr_refs": test_attr_refs,
            "attr_assigns": test_attr_assigns,
            "mw_module_replacements": dict(mw_module_names.most_common()),
            "setattr_main_window_module": dict(_setattr_counts()),
            "setattr_mw_instance": dict(_setattr_instance_counts()),
            "patch_lines": patch_lines,
        },
    }

    (out / "raw_data.json").write_text(
        json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8"
    )

    # --- 要約 Markdown ---------------------------------------------------------
    md: list[str] = []
    md.append("# 生データ要約（generate_inventory_raw.py の出力）\n")
    md.append(f"- src/main_window.py: {file_lines[MAIN_FILE]} 行（Python splitlines）")
    md.append(f"- MainWindow メソッド: {len(methods)}（うち本体1文: docstringを含む数え方で {sum(1 for m in methods if m['stmts_incl_docstring'] == 1)}、docstringを除くと {sum(1 for m in methods if m['stmts'] == 1)}）")
    md.append(f"- MainWindow 内代入属性: {len(mw_assign_attrs)} 種")
    md.append(f"- 衛星5ファイルの `self.mw` を含む行: 合計 {total}（{sat_mw_lines}）")
    md.append(f"- 衛星からの self.mw.<属性> への書き込み(AST): {data['sat_write_total']} 件")
    md.append(f"- 衛星からの self.mw.<メソッド> 呼び出し(AST): {len(sat_calls)} 件 / {len(call_agg)} 種")
    md.append(f"- tests/: 全ファイル {len(all_test_files)}、test_*.py {len(test_py_files)}、def test_ {test_count} 件\n")
    md.append("## 属性一覧（代入・読み取り件数）\n")
    md.append("| 属性 | 初期化(最初) | MW内代入 | MW内読取 | 衛星書込 | 衛星読取 | テスト参照 |")
    md.append("|---|---|---|---|---|---|---|")
    for e in inventory:
        init = f"{e['init']['line']}行" if e["init"] else "-"
        md.append(
            f"| {e['attr']} | {init} | {e['mw_assign_count']} | {e['mw_read_count']} | {e['sat_write_count']} | {e['sat_read_count']} | {test_attr_refs[e['attr']]} |"
        )
    md.append("\n## 衛星からの書き込み全件\n")
    md.append("| ファイル:行 | 衛星メソッド | 対象 | 行内容 |")
    md.append("|---|---|---|---|")
    for e in inventory:
        for w in e["sat_writes"]:
            md.append(f"| {w['file']}:{w['line']} | {w['method']} | mw.{e['attr']} | {w['text']} |")
    md.append("\n## 衛星からのネスト書き込み（self.mw.<root>.<sub> への代入）\n")
    md.append("| ファイル:行 | 衛星メソッド | ルート | 行内容 |")
    md.append("|---|---|---|---|")
    for w in data["sat_nested_writes"]:
        md.append(f"| {w['file']}:{w['line']} | {w['method']} | {w['root']} | {w['text']} |")
    md.append("\n## 衛星からのメソッド呼び出し集約\n")
    md.append("| メソッド | MainWindow定義 | 件数 | ファイル |")
    md.append("|---|---|---|---|")
    for e in data["sat_calls_aggregated"]:
        md.append(f"| {e['method']} | {'○' if e['is_mainwindow_method'] else '×'} | {e['count']} | {', '.join(e['files'])} |")
    md.append("\n## 衛星だけが MW に作る属性（MainWindow 内代入65種の外）\n")
    md.append("| 属性 | 書き込み | 経路 |")
    md.append("|---|---|---|")
    for name, ws in sorted(sat_only_attrs.items()):
        for w in ws:
            md.append(f"| {name} | {w['file']}:{w['line']} ({w['method']}) | {w['text']} |")
    if not sat_only_attrs:
        md.append("| （なし） | | |")
    md.append("\n## 衛星側の自前状態（self.<属性> への代入）\n")
    md.append("| ファイル:行 | クラス.メソッド | 属性 | 行内容 |")
    md.append("|---|---|---|---|")
    for s in sat_own_state:
        md.append(f"| {s['file']}:{s['line']} | {s['class']}.{s['method']} | {s['attr']} | {s['text']} |")
    md.append("\n## モジュール変数（衛星5ファイル + main_window）\n")
    md.append("| ファイル:行 | 名前 | 行内容 |")
    md.append("|---|---|---|")
    for g in module_globals:
        md.append(f"| {g['file']}:{g['line']} | {g['name']} | {g['text']} |")
    (out / "raw_summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"methods={len(methods)} one_stmt_incl_docstring={sum(1 for m in methods if m['stmts_incl_docstring'] == 1)} one_stmt_excl={sum(1 for m in methods if m['stmts'] == 1)}")
    print(f"attrs={len(mw_assign_attrs)} sat_mw_lines={total} sat_writes={data['sat_write_total']} sat_call_kinds={len(call_agg)} sat_calls={len(sat_calls)}")
    print(f"tests_files={len(all_test_files)} test_py={len(test_py_files)} def_test={test_count}")
    print(f"wrote {(out / 'raw_data.json')} and {(out / 'raw_summary.md')}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
