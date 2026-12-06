# VLM model catalog (bundled metadata)

This directory contains the **bundled** VLM model catalog. It is a metadata helper:
display names, families, aliases and provider-specific model IDs for bundling the same
model across providers. It is not the source of truth for which models exist.

- Model availability comes from each provider's live model-list API (see
  `vlm_model_list.py`). A model that is not in the live list is not selectable.
- A model that is in a live list but absent from this catalog is still selectable as a
  single-provider model. Its display name is derived mechanically from the model ID.
- This file is shipped with the application. It is not downloaded, versioned or
  merged at runtime, and a missing/corrupt file does not prevent generation.
- `status` and `successor_profile_id` are display hints only. They do not decide whether
  a model can be selected.
- `vlm_capable` is a hint used after live metadata and static capability knowledge.
  The live list's metadata is authoritative when present.

There is no catalog import UI, catalog creation tool or remote catalog update.
