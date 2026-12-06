"""VLM モデルカタログの作成ツール（REQ-27 / K-3）。

範囲は「プロバイダーのモデル一覧の取得 → 未収録分からのエントリ下書き生成 →
binding 実在確認」まで。確定は PR の差分レビューで行う（アプリ本体は読み取り専用）。

使い方::

    # 1) 全プロバイダーの実一覧を取得して保存（API キーは keyring / .env / 環境変数）
    python tools/build_vlm_catalog.py fetch-lists --out catalog/model_lists.json

    # 2) 未収録モデルの下書きを既存カタログへ足した候補を作る
    python tools/build_vlm_catalog.py draft --lists catalog/model_lists.json \
        --base catalog/vlm_model_catalog.json --out catalog/candidate.json \
        --catalog-version 2026.12.2

    # 3) 候補の全 binding が実在することを確認（1件でも無ければ終了コード 1）
    python tools/build_vlm_catalog.py verify --lists catalog/model_lists.json \
        --catalog catalog/candidate.json

ファミリーごとの ID 変換規則（本家はダッシュ表記、ゲートウェイ側はドット表記など）は
このスクリプト側にだけ置く。アプリ本体の下書き照合は汎用の厳格照合のままにする。
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

# プロバイダー別の接続 ID（内蔵接続は connection_id == "builtin-<provider>"）。
DEFAULT_PROVIDERS = (
    "gemini", "openrouter", "cloudflare", "groq", "nvidia",
    "huggingface", "vercel", "openai", "anthropic", "xai",
)

# ツール専用の ID 表記ゆれ吸収。アプリ本体には持ち込まない（REQ-27）。
_ID_VARIANT_RULES = (
    # 4.5 / 4-5（ゲートウェイのドット表記と本家のダッシュ表記）
    (re.compile(r"(?<=\d)\.(?=\d)"), "-"),
    # 大文字小文字は比較時だけ無視する
)


def tool_normalize_model_id(model_id: str) -> str:
    """比較用に ID の表記ゆれを吸収する（ツール専用）。"""
    raw = str(model_id or "").strip().lower()
    for pattern, replacement in _ID_VARIANT_RULES:
        raw = pattern.sub(replacement, raw)
    return raw


def tool_same_model(a: str, b: str) -> bool:
    """サイズ数値トークンの完全一致を要求する厳格照合（ツール版）。"""
    from vlm_config import strip_provider_prefix
    from vlm_models import _numeric_tokens, _sig_tokens

    na = tool_normalize_model_id(strip_provider_prefix(a))
    nb = tool_normalize_model_id(strip_provider_prefix(b))
    ta, tb = _sig_tokens(na), _sig_tokens(nb)
    if not ta or not tb:
        return False
    return _numeric_tokens(ta) == _numeric_tokens(tb) and ta == tb


# --- 一覧の取得 --------------------------------------------------------------

def fetch_provider_lists(providers=DEFAULT_PROVIDERS) -> tuple[dict[str, list[str]],
                                                               dict[str, str]]:
    """各プロバイダーの実モデル一覧（VLM のみ）を取得する。

    戻り値は `(lists, errors)`。取得できなかったプロバイダーは errors に理由が入り、
    lists には現れない（検証では「一覧が無い」= 失敗として扱う）。
    """
    from vlm_connections import default_builtin_connections
    from vlm_model_list import fetch_model_catalog, filter_vlm_catalog
    from vlm_secrets import get_secret

    by_provider = {c.provider_id: c for c in default_builtin_connections()}
    lists: dict[str, list[str]] = {}
    errors: dict[str, str] = {}
    for provider in providers:
        conn = by_provider.get(provider)
        if conn is None:
            errors[provider] = "no built-in connection for this provider"
            continue
        if "{account_id}" in conn.base_url:
            account_id = os.environ.get("CLOUDFLARE_ACCOUNT_ID", "").strip()
            if not account_id:
                errors[provider] = (
                    "cloudflare account id is not set (CLOUDFLARE_ACCOUNT_ID)")
                continue
            conn.base_url = conn.base_url.replace("{account_id}", account_id)
        key = get_secret(conn.auth.secret_ref) if conn.auth.type != "none" else None
        if conn.auth.type != "none" and not key:
            errors[provider] = "no API key"
            continue
        result = fetch_model_catalog(conn, key)
        if not isinstance(result, list):
            errors[provider] = str(getattr(result, "message", "") or result)
            continue
        lists[provider] = [e.model_id for e in filter_vlm_catalog(result)]
    return lists, errors


# --- binding 実在確認（REQ-27 / K-2） ---------------------------------------

def verify_bindings(catalog: dict, provider_lists: dict[str, list[str]]
                    ) -> list[str]:
    """全 binding の model_id が各プロバイダーの実一覧に存在するか確認する。

    1件でも欠ければエラー文字列の一覧を返す（自動で除去はしない）。一覧そのものが
    無いプロバイダーも「確認できない」としてエラーにする（fail closed）。
    """
    problems: list[str] = []
    profiles = catalog.get("profiles")
    if not isinstance(profiles, list):
        return ["catalog.profiles is not a list"]
    for entry in profiles:
        if not isinstance(entry, dict):
            problems.append("profile entry is not an object")
            continue
        profile_id = str(entry.get("profile_id", "?"))
        bindings = entry.get("bindings")
        if not isinstance(bindings, dict):
            problems.append(f"{profile_id}: bindings is not an object")
            continue
        for provider, binding in bindings.items():
            model_id = str((binding or {}).get("model_id", "") if isinstance(binding, dict) else "")
            if not model_id:
                problems.append(f"{profile_id}/{provider}: empty model_id")
                continue
            ids = provider_lists.get(str(provider))
            if ids is None:
                problems.append(
                    f"{profile_id}/{provider}: no model list for provider {provider!r}")
                continue
            if not isinstance(ids, list) or not all(isinstance(i, str) for i in ids):
                # 文字列に対する部分一致で検証が通らないようにする。
                problems.append(
                    f"{profile_id}/{provider}: the model list for {provider!r} "
                    "is not an array of strings")
                continue
            if model_id not in ids:
                problems.append(
                    f"{profile_id}/{provider}: {model_id!r} is not in the provider list")
    return problems


# --- 下書き生成 --------------------------------------------------------------

def _base_binding_ids(base: dict) -> dict[str, set[str]]:
    """ベースカタログが既に収録している provider 別 model_id。"""
    registered: dict[str, set[str]] = {}
    for entry in base.get("profiles") or ():
        if not isinstance(entry, dict):
            continue
        bindings = entry.get("bindings")
        if not isinstance(bindings, dict):
            continue
        for provider, binding in bindings.items():
            model_id = str((binding or {}).get("model_id", "")
                           if isinstance(binding, dict) else "")
            if provider and model_id:
                registered.setdefault(str(provider), set()).add(model_id)
    return registered


def draft_catalog(base: dict, provider_lists: dict[str, list[str]], *,
                  catalog_version: str, updated_at: str = "",
                  min_app_version: str = "") -> dict:
    """未収録の VLM ID からエントリ下書きを作り、既存カタログへ足す。

    「未収録」の基準は、アプリの静的リストではなく **この `base` カタログの
    binding** とする（別のカタログを対象にする運用でも正しく差分を取るため）。
    """
    from vlm_config import draft_profile_from_model_id

    profiles = list(base.get("profiles") or [])
    existing_ids = {str(p.get("profile_id", "")) for p in profiles if isinstance(p, dict)}
    canonical_ids = {
        str(p.get("canonical_model_id", "")).lower()
        for p in profiles if isinstance(p, dict)
    }
    registered = _base_binding_ids(base)
    # 同じ ID が複数の起点プロバイダーに現れても、一度下書きに使った binding は
    # 再度起点にしない（表記違いの重複下書きを防ぐ）。
    used: set[tuple[str, str]] = set()
    added = 0
    for provider, ids in provider_lists.items():
        if not isinstance(ids, list) or not all(isinstance(i, str) for i in ids):
            raise ValueError(
                f"the model list for {provider!r} is not an array of strings")
        for model_id in ids:
            if model_id in registered.get(provider, set()):
                continue
            if (provider, model_id) in used:
                continue
            draft = draft_profile_from_model_id(model_id, provider, provider_lists)
            if draft["profile_id"] in existing_ids:
                continue
            if draft["canonical_model_id"].lower() in canonical_ids:
                continue
            profiles.append({
                **draft,
                "status": "active",
            })
            existing_ids.add(draft["profile_id"])
            canonical_ids.add(draft["canonical_model_id"].lower())
            used.add((provider, model_id))
            used.update((prov, str(b.get("model_id", "")))
                        for prov, b in draft["bindings"].items())
            added += 1
    out = dict(base)
    out.update({
        "version": 2,
        "catalog_version": catalog_version,
        "profiles": profiles,
    })
    if updated_at:
        out["updated_at"] = updated_at
    if min_app_version:
        out["min_app_version"] = min_app_version
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    fetch = sub.add_parser("fetch-lists", help="fetch every provider's model list")
    fetch.add_argument("--out", required=True)
    fetch.add_argument("--providers", default=",".join(DEFAULT_PROVIDERS))

    draft = sub.add_parser("draft", help="draft entries for unlisted VLM ids")
    draft.add_argument("--lists", required=True)
    draft.add_argument("--base", default=str(ROOT / "catalog" / "vlm_model_catalog.json"))
    draft.add_argument("--out", required=True)
    draft.add_argument("--catalog-version", required=True)
    draft.add_argument("--updated-at", default="")
    draft.add_argument("--min-app-version", default="")

    verify = sub.add_parser("verify", help="check that every binding model_id exists")
    verify.add_argument("--lists", default="")
    verify.add_argument("--catalog", default=str(ROOT / "catalog" / "vlm_model_catalog.json"))
    verify.add_argument("--providers", default=",".join(DEFAULT_PROVIDERS))

    args = parser.parse_args(argv)

    if args.command == "fetch-lists":
        providers = [p.strip() for p in args.providers.split(",") if p.strip()]
        lists, errors = fetch_provider_lists(providers)
        Path(args.out).write_text(json.dumps(lists, ensure_ascii=False, indent=2) + "\n",
                                  encoding="utf-8")
        for provider, reason in errors.items():
            print(f"warning: {provider}: {reason}", file=sys.stderr)
        print(f"fetched {sum(len(v) for v in lists.values())} ids from "
              f"{len(lists)} provider(s) -> {args.out}")
        return 0

    if args.command == "draft":
        lists = json.loads(Path(args.lists).read_text(encoding="utf-8"))
        base = json.loads(Path(args.base).read_text(encoding="utf-8"))
        try:
            candidate = draft_catalog(base, lists,
                                      catalog_version=args.catalog_version,
                                      updated_at=args.updated_at,
                                      min_app_version=args.min_app_version)
        except ValueError as exc:
            print(f"draft failed: {exc}", file=sys.stderr)
            return 1
        Path(args.out).write_text(
            json.dumps(candidate, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(f"wrote {len(candidate['profiles'])} profiles -> {args.out}")
        return 0

    # verify
    if args.lists:
        lists = json.loads(Path(args.lists).read_text(encoding="utf-8"))
    else:
        providers = [p.strip() for p in args.providers.split(",") if p.strip()]
        lists, errors = fetch_provider_lists(providers)
        for provider, reason in errors.items():
            print(f"warning: {provider}: {reason}", file=sys.stderr)
    catalog = json.loads(Path(args.catalog).read_text(encoding="utf-8"))
    problems = verify_bindings(catalog, lists)
    if problems:
        print(f"VERIFY FAILED ({len(problems)}):", file=sys.stderr)
        for problem in problems:
            print(f"  - {problem}", file=sys.stderr)
        return 1
    print(f"OK: every binding exists ({len(catalog.get('profiles') or [])} profiles)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
