"""Build-time dependency gate helpers used by ImageTaggerGUI.spec."""
from __future__ import annotations

import re

_REQUIRED_GPU_EXTRAS = ("gpu", "captioner")


def parse_engine_pin(requirements_text: str, required_extras=_REQUIRED_GPU_EXTRAS) -> str:
    match = re.search(
        r"tagger_engine\[([^\]]+)\]\s*@\s*git\+[^@\s]+@v([0-9][^#\s]*)",
        requirements_text)
    if not match:
        raise SystemExit(
            "ImageTaggerGUI.spec: requirements.txt has no tag-pinned tagger_engine[...]")
    extras = {part.strip() for part in match.group(1).split(",") if part.strip()}
    missing = sorted(set(required_extras) - extras)
    if missing:
        raise SystemExit(
            "ImageTaggerGUI.spec: tagger_engine pin is missing required extras: "
            + ", ".join(missing))
    return match.group(2)


def parse_tokenizers_pin(engine_requires) -> str:
    for requirement in engine_requires or []:
        base, _, marker = str(requirement).partition(";")
        name = base.split("=", 1)[0].split("<", 1)[0].split(">", 1)[0].strip().lower()
        if name != "tokenizers" or "captioner" not in marker:
            continue
        match = re.search(r"==\s*([0-9][^\s,;]*)", base)
        if match:
            return match.group(1)
    raise SystemExit(
        "ImageTaggerGUI.spec: installed tagger_engine does not declare a pinned "
        "tokenizers dependency for the captioner extra")


def validate_build_requirements(requirements_text: str, *, engine_version,
                                engine_requires, tokenizers_available,
                                tokenizers_version) -> None:
    expected_engine = parse_engine_pin(requirements_text)
    if engine_version != expected_engine:
        raise SystemExit(
            "ImageTaggerGUI.spec: installed tagger_engine "
            f"{engine_version!r} != pinned {expected_engine!r}")
    expected_tokenizers = parse_tokenizers_pin(engine_requires)
    if not tokenizers_available:
        raise SystemExit(
            "ImageTaggerGUI.spec: tokenizers is not importable; "
            "install requirements.txt with tagger_engine[gpu,captioner]")
    if tokenizers_version != expected_tokenizers:
        raise SystemExit(
            "ImageTaggerGUI.spec: installed tokenizers "
            f"{tokenizers_version!r} != pinned {expected_tokenizers!r}")
