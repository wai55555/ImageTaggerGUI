"""Frozen model-equivalence table used only for failure fallback candidates.

This is the binding data formerly held by the bundled model profiles. It is not
used for model selection or picker display; REQ-11 uses it only to find another
connection that can serve the selected model. Do not add or maintain entries here.
"""
from __future__ import annotations

MODEL_EQUIVALENT_GROUPS: tuple[tuple[tuple[str, str], ...], ...] = (
    (
        ('cloudflare', '@cf/google/gemma-4-26b-a4b-it'),
        ('gemini', 'gemma-4-26b-a4b-it'),
        ('huggingface', 'google/gemma-4-26B-A4B-it'),
        ('openrouter', 'google/gemma-4-26b-a4b-it:free'),
        ('vercel', 'google/gemma-4-26b-a4b-it'),
    ),
    (
        ('gemini', 'gemma-4-31b-it'),
        ('huggingface', 'google/gemma-4-31B-it'),
        ('nvidia', 'google/gemma-4-31b-it'),
        ('openrouter', 'google/gemma-4-31b-it:free'),
        ('vercel', 'google/gemma-4-31b-it'),
    ),
    (
        ('groq', 'qwen/qwen3.8-27b'),
        ('openrouter', 'qwen/qwen3.8-27b'),
    ),
    (
        ('openrouter', 'qwen/qwen3.6-27b'),
    ),
    (
        ('openai', 'gpt-5.6-sol'),
        ('openrouter', 'openai/gpt-5.6-sol'),
        ('vercel', 'openai/gpt-5.6-sol'),
    ),
    (
        ('openai', 'gpt-5.6-terra'),
        ('openrouter', 'openai/gpt-5.6-terra'),
        ('vercel', 'openai/gpt-5.6-terra'),
    ),
    (
        ('openai', 'gpt-5.6-luna'),
        ('openrouter', 'openai/gpt-5.6-luna'),
        ('vercel', 'openai/gpt-5.6-luna'),
    ),
    (
        ('anthropic', 'claude-fable-5-1'),
        ('openrouter', 'anthropic/claude-fable-5.1'),
        ('vercel', 'anthropic/claude-fable-5.1'),
    ),
    (
        ('anthropic', 'claude-fable-5'),
        ('openrouter', 'anthropic/claude-fable-5'),
        ('vercel', 'anthropic/claude-fable-5'),
    ),
    (
        ('anthropic', 'claude-opus-5'),
        ('openrouter', 'anthropic/claude-opus-5'),
        ('vercel', 'anthropic/claude-opus-5'),
    ),
    (
        ('anthropic', 'claude-opus-4-8'),
        ('openrouter', 'anthropic/claude-opus-4.8'),
        ('vercel', 'anthropic/claude-opus-4.8'),
    ),
    (
        ('anthropic', 'claude-opus-4-7'),
        ('openrouter', 'anthropic/claude-opus-4.7'),
        ('vercel', 'anthropic/claude-opus-4.7'),
    ),
    (
        ('anthropic', 'claude-opus-4-6'),
        ('openrouter', 'anthropic/claude-opus-4.6'),
        ('vercel', 'anthropic/claude-opus-4.6'),
    ),
    (
        ('anthropic', 'claude-opus-4-5-20251101'),
        ('openrouter', 'anthropic/claude-opus-4.5'),
        ('vercel', 'anthropic/claude-opus-4.5'),
    ),
    (
        ('anthropic', 'claude-sonnet-5'),
        ('openrouter', 'anthropic/claude-sonnet-5'),
        ('vercel', 'anthropic/claude-sonnet-5'),
    ),
    (
        ('anthropic', 'claude-sonnet-4-6'),
        ('openrouter', 'anthropic/claude-sonnet-4.6'),
        ('vercel', 'anthropic/claude-sonnet-4.6'),
    ),
    (
        ('anthropic', 'claude-sonnet-4-5-20250929'),
        ('openrouter', 'anthropic/claude-sonnet-4.5'),
        ('vercel', 'anthropic/claude-sonnet-4.5'),
    ),
    (
        ('anthropic', 'claude-haiku-4-5-20251001'),
        ('openrouter', 'anthropic/claude-haiku-4.5'),
        ('vercel', 'anthropic/claude-haiku-4.5'),
    ),
    (
        ('openrouter', 'x-ai/grok-4.6'),
        ('xai', 'grok-4.6'),
    ),
)


def equivalent_models(provider_id: str, model_id: str) -> dict[str, str]:
    """Return provider -> model id for the frozen group containing this ID."""
    target = str(model_id or "").strip().lower()
    provider = str(provider_id or "").strip().lower()
    if not target:
        return {}
    for group in MODEL_EQUIVALENT_GROUPS:
        if any(p == provider and m.strip().lower() == target for p, m in group):
            return {p: m for p, m in group}
    return {}

# Legacy profile id -> binding rows, used only for the one-time migration in REQ-8.
LEGACY_PROFILE_BINDINGS: dict[str, tuple[tuple[str, str], ...]] = {
    'gemma-4-26b-a4b-it': (
        ('gemini', 'gemma-4-26b-a4b-it'),
        ('openrouter', 'google/gemma-4-26b-a4b-it:free'),
        ('cloudflare', '@cf/google/gemma-4-26b-a4b-it'),
        ('huggingface', 'google/gemma-4-26B-A4B-it'),
        ('vercel', 'google/gemma-4-26b-a4b-it'),
    ),
    'gemma-4-31b-it': (
        ('gemini', 'gemma-4-31b-it'),
        ('openrouter', 'google/gemma-4-31b-it:free'),
        ('nvidia', 'google/gemma-4-31b-it'),
        ('huggingface', 'google/gemma-4-31B-it'),
        ('vercel', 'google/gemma-4-31b-it'),
    ),
    'qwen3.8-27b': (
        ('openrouter', 'qwen/qwen3.8-27b'),
        ('groq', 'qwen/qwen3.8-27b'),
    ),
    'qwen3.6-27b': (
        ('openrouter', 'qwen/qwen3.6-27b'),
    ),
    'openai-gpt-5.6-sol': (
        ('openai', 'gpt-5.6-sol'),
        ('openrouter', 'openai/gpt-5.6-sol'),
        ('vercel', 'openai/gpt-5.6-sol'),
    ),
    'openai-gpt-5.6-terra': (
        ('openai', 'gpt-5.6-terra'),
        ('openrouter', 'openai/gpt-5.6-terra'),
        ('vercel', 'openai/gpt-5.6-terra'),
    ),
    'openai-gpt-5.6-luna': (
        ('openai', 'gpt-5.6-luna'),
        ('openrouter', 'openai/gpt-5.6-luna'),
        ('vercel', 'openai/gpt-5.6-luna'),
    ),
    'claude-fable-5-1': (
        ('anthropic', 'claude-fable-5-1'),
        ('openrouter', 'anthropic/claude-fable-5.1'),
        ('vercel', 'anthropic/claude-fable-5.1'),
    ),
    'claude-fable-5': (
        ('anthropic', 'claude-fable-5'),
        ('openrouter', 'anthropic/claude-fable-5'),
        ('vercel', 'anthropic/claude-fable-5'),
    ),
    'claude-opus-5': (
        ('anthropic', 'claude-opus-5'),
        ('openrouter', 'anthropic/claude-opus-5'),
        ('vercel', 'anthropic/claude-opus-5'),
    ),
    'claude-opus-4-8': (
        ('anthropic', 'claude-opus-4-8'),
        ('openrouter', 'anthropic/claude-opus-4.8'),
        ('vercel', 'anthropic/claude-opus-4.8'),
    ),
    'claude-opus-4-7': (
        ('anthropic', 'claude-opus-4-7'),
        ('openrouter', 'anthropic/claude-opus-4.7'),
        ('vercel', 'anthropic/claude-opus-4.7'),
    ),
    'claude-opus-4-6': (
        ('anthropic', 'claude-opus-4-6'),
        ('openrouter', 'anthropic/claude-opus-4.6'),
        ('vercel', 'anthropic/claude-opus-4.6'),
    ),
    'claude-opus-4-5': (
        ('anthropic', 'claude-opus-4-5-20251101'),
        ('openrouter', 'anthropic/claude-opus-4.5'),
        ('vercel', 'anthropic/claude-opus-4.5'),
    ),
    'claude-sonnet-5': (
        ('anthropic', 'claude-sonnet-5'),
        ('openrouter', 'anthropic/claude-sonnet-5'),
        ('vercel', 'anthropic/claude-sonnet-5'),
    ),
    'claude-sonnet-4-6': (
        ('anthropic', 'claude-sonnet-4-6'),
        ('openrouter', 'anthropic/claude-sonnet-4.6'),
        ('vercel', 'anthropic/claude-sonnet-4.6'),
    ),
    'claude-sonnet-4-5': (
        ('anthropic', 'claude-sonnet-4-5-20250929'),
        ('openrouter', 'anthropic/claude-sonnet-4.5'),
        ('vercel', 'anthropic/claude-sonnet-4.5'),
    ),
    'claude-haiku-4-5': (
        ('anthropic', 'claude-haiku-4-5-20251001'),
        ('openrouter', 'anthropic/claude-haiku-4.5'),
        ('vercel', 'anthropic/claude-haiku-4.5'),
    ),
    'grok-4-6': (
        ('xai', 'grok-4.6'),
        ('openrouter', 'x-ai/grok-4.6'),
    ),
}
