"""Phase 0 equivalence check: bundled catalog JSON vs the legacy Python constants.

Run this before `vlm_models._ALL_PROFILES` is removed:

    python tools/verify_vlm_catalog_equivalence.py

It compares every field that participates in behavior — profile order, ids,
display names, canonical/base ids, family, revision, quantization, aliases and
binding keys *including their order* — and checks `vlm_capable` separately:
the legacy constants carry no equivalent value (all bindings were False in the
dataclass default), so every binding written by the exporter must be `true`.

The script exits 1 on any mismatch, so it can gate the Phase 0 commit.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

# Fields copied verbatim by the exporter. `status` is introduced by the catalog
# schema (the legacy constants have no such field and default to "active").
_COMPARED_FIELDS = ("profile_id", "display_name", "canonical_model_id", "family",
                    "base_model", "revision", "quantization")


def compare(catalog: dict, profiles: list) -> list[str]:
    problems: list[str] = []
    entries = catalog.get("profiles")
    if not isinstance(entries, list):
        return ["catalog.profiles is not a list"]
    if len(entries) != len(profiles):
        problems.append(f"profile count: json={len(entries)} constants={len(profiles)}")
    for index, (entry, profile) in enumerate(zip(entries, profiles)):
        where = f"profiles[{index}] {entry.get('profile_id', '?')}"
        for key in _COMPARED_FIELDS:
            expected = getattr(profile, key, "")
            actual = entry.get(key, "")
            if (expected or "") != (actual or ""):
                problems.append(f"{where}: {key} json={actual!r} constants={expected!r}")
        if entry.get("status") != "active":
            problems.append(f"{where}: status={entry.get('status')!r} expected 'active'")
        if list(entry.get("aliases") or []) != list(profile.aliases):
            problems.append(
                f"{where}: aliases json={entry.get('aliases')!r} constants={list(profile.aliases)!r}")
        json_bindings = entry.get("bindings") or {}
        if not isinstance(json_bindings, dict):
            problems.append(f"{where}: bindings is not an object")
            continue
        if list(json_bindings) != list(profile.bindings):
            problems.append(
                f"{where}: binding order json={list(json_bindings)!r} "
                f"constants={list(profile.bindings)!r}")
        for provider_id, binding in profile.bindings.items():
            item = json_bindings.get(provider_id)
            if not isinstance(item, dict):
                problems.append(f"{where}: missing binding {provider_id!r}")
                continue
            if item.get("model_id") != binding.model_id:
                problems.append(
                    f"{where}.{provider_id}: model_id json={item.get('model_id')!r} "
                    f"constants={binding.model_id!r}")
            if item.get("vlm_capable") is not True:
                problems.append(
                    f"{where}.{provider_id}: vlm_capable={item.get('vlm_capable')!r} "
                    "expected literal true")
    return problems


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--catalog", default=str(ROOT / "catalog" / "vlm_model_catalog.json"))
    args = parser.parse_args(argv)

    try:
        import vlm_models
    except Exception as exc:  # noqa: BLE001
        print(f"could not import vlm_models: {exc}", file=sys.stderr)
        return 2

    profiles = getattr(vlm_models, "_ALL_PROFILES", None)
    if not profiles:
        print(
            "vlm_models._ALL_PROFILES is gone: the Phase 0 equivalence check has "
            "already been completed and cannot be re-run.",
            file=sys.stderr,
        )
        return 1

    catalog = json.loads(Path(args.catalog).read_text(encoding="utf-8"))
    problems = compare(catalog, profiles)
    if problems:
        print(f"MISMATCH ({len(problems)}):")
        for problem in problems:
            print(f"  - {problem}")
        return 1
    print(f"OK: {len(profiles)} profiles equivalent (all bindings vlm_capable=true)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
