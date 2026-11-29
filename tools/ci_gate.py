"""CI の lint／型ゲート（REQ-9.1 / U-7）。

既存コードには多数の ruff／pyright 指摘が残っているため、「0 件」ではなく
**ベースラインを超えないこと**を条件にする（新規の警告を増やさない、が §9.1 の要求）。
実際の件数をログに出し、ベースラインは `tools/ci_baselines.json` で管理する。

使い方: python tools/ci_gate.py ruff|pyright
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASELINES = ROOT / "tools" / "ci_baselines.json"


def _baseline(tool: str) -> int:
    data = json.loads(BASELINES.read_text(encoding="utf-8"))
    return int(data[tool])


def _count_ruff() -> int:
    import importlib.util

    if importlib.util.find_spec("ruff") is None:
        raise SystemExit("ruff is not installed (pip install ruff)")
    proc = subprocess.run(
        [sys.executable, "-m", "ruff", "check", ".", "--output-format=json"],
        cwd=ROOT, capture_output=True, text=True,
        encoding="utf-8", errors="replace",
    )
    if proc.returncode not in (0, 1):
        raise SystemExit(f"ruff failed to run: {proc.stderr.strip()}")
    if not (proc.stdout or "").strip():
        # 0 件なら ruff は "[]" を返す。空は「動かなかった」とみなす。
        raise SystemExit(f"ruff produced no output (stderr: {proc.stderr.strip()})")
    try:
        return len(json.loads(proc.stdout))
    except json.JSONDecodeError as exc:
        raise SystemExit(f"could not parse ruff output: {exc}") from exc


def _count_pyright() -> int:
    proc = subprocess.run(
        [sys.executable, "-m", "pyright", "--outputjson"],
        cwd=ROOT, capture_output=True, text=True,
        encoding="utf-8", errors="replace",
    )
    if proc.returncode not in (0, 1):
        raise SystemExit(f"pyright failed to run: {proc.stderr.strip()}")
    try:
        data = json.loads(proc.stdout or "{}")
    except json.JSONDecodeError as exc:
        raise SystemExit(f"could not parse pyright output: {exc}") from exc
    return int(data.get("summary", {}).get("errorCount", 0))


def main(argv: list[str]) -> int:
    if len(argv) != 2 or argv[1] not in ("ruff", "pyright"):
        raise SystemExit("usage: ci_gate.py ruff|pyright")
    tool = argv[1]
    count = {"ruff": _count_ruff, "pyright": _count_pyright}[tool]()
    limit = _baseline(tool)
    status = "OK" if count <= limit else "REGRESSION"
    print(f"{tool}: {count} findings (baseline {limit}) -> {status}")
    if count > limit:
        print(f"::error::{tool} findings increased: {count} > {limit}. "
              "Fix the new findings or lower/fix the existing ones.")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
