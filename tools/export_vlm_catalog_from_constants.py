"""Migrate the shipped VLM profiles from Python constants to catalog JSON.

This is the one-time Phase 0 exporter described by the VLM model profile catalog
spec (REQ-5). It must be run *before* `vlm_models._ALL_PROFILES` is removed:

    python tools/export_vlm_catalog_from_constants.py

After the constants are gone the script exits with a clear message; the ongoing
catalog tooling lives in `tools/build_vlm_catalog.py` instead.

`vlm_capable` is written as `true` for every shipped binding, because the
pre-migration code treats "listed as a shipped binding" itself as evidence that
the binding can accept an image. Static knowledge alone does not cover the
openrouter / vercel / huggingface bindings, so it must not be used as the
source (spec REQ-5).
"""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))


def profile_to_dict(profile) -> dict:
    """Serialize one VlmModelProfile into the catalog schema (version 2)."""
    bindings: dict[str, dict] = {}
    for provider_id, binding in profile.bindings.items():
        if not (binding.model_id or "").strip():
            continue
        bindings[provider_id] = {
            "model_id": binding.model_id,
            "vlm_capable": True,
        }
    entry = {
        "profile_id": profile.profile_id,
        "display_name": profile.display_name,
        "canonical_model_id": profile.canonical_model_id,
    }
    for key in ("family", "base_model", "revision", "quantization"):
        value = getattr(profile, key, "")
        if value:
            entry[key] = value
    entry["status"] = getattr(profile, "status", "active") or "active"
    if profile.aliases:
        entry["aliases"] = list(profile.aliases)
    entry["bindings"] = bindings
    return entry


def build_catalog(profiles, *, catalog_version: str, updated_at: str,
                  min_app_version: str) -> dict:
    return {
        "version": 2,
        "catalog_version": catalog_version,
        "updated_at": updated_at,
        "min_app_version": min_app_version,
        "profiles": [profile_to_dict(p) for p in profiles],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out", default=str(ROOT / "catalog" / "vlm_model_catalog.json"),
        help="output path (default: catalog/vlm_model_catalog.json)")
    parser.add_argument("--catalog-version", default="2026.12.1")
    parser.add_argument("--updated-at", default="2026-12-06")
    parser.add_argument("--min-app-version", default="2.1.0")
    args = parser.parse_args(argv)

    try:
        import vlm_models
    except Exception as exc:  # noqa: BLE001 - report, do not traceback at users
        print(f"could not import vlm_models: {exc}", file=sys.stderr)
        return 2

    profiles = getattr(vlm_models, "_ALL_PROFILES", None)
    if not profiles:
        print(
            "vlm_models._ALL_PROFILES is gone; this one-time exporter has already "
            "been applied. Use tools/build_vlm_catalog.py to maintain the catalog.",
            file=sys.stderr,
        )
        return 1

    catalog = build_catalog(
        profiles,
        catalog_version=args.catalog_version,
        updated_at=args.updated_at,
        min_app_version=args.min_app_version,
    )
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(catalog, ensure_ascii=False, indent=2) + "\n",
                   encoding="utf-8")
    print(f"wrote {len(catalog['profiles'])} profiles to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
