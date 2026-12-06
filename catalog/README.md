# VLM model catalog

`vlm_model_catalog.json` is the shipped VLM model catalog (schema version 2).
The app reads it at startup and can refresh it from this repository; it is the
source of truth for "which model, and which provider-specific model IDs".

The catalog is data, not code: adding, renaming or retiring a model is a JSON
change reviewed as a normal pull request, not an application release.

## Schema

See the specification (`VLM モデルプロファイル JSON 化仕様`, §3). In short:

- top level: `version` (2), `catalog_version` (monotonic, numeric dot-separated),
  `updated_at`, `min_app_version`, `profiles`
- per profile: `profile_id` (stable across versions), `display_name`,
  `canonical_model_id`, optional `family` / `base_model` / `revision` /
  `quantization` / `status` / `successor_profile_id` / `aliases`, and `bindings`
- per binding: `model_id` and `vlm_capable` (literal `true` only when image
  input + text output is confirmed)

`catalog_version` is compared as numeric tuples, never as strings
(`2026.9.1 < 2026.12.1`). The app adopts a downloaded catalog only when it is
strictly newer than everything already on hand. Rollback is a normal
re-publication with a higher `catalog_version`.

## Inclusion criteria (REQ-26)

Add a model only when **all** of the following hold:

1. image input + text output is confirmed;
2. at least one built-in provider actually serves it (a real entry in that
   provider's model list);
3. it is not judged unsuitable for captions (the app's existing decision to
   exclude Pixtral-family models for quality reasons is the precedent).

## Authoring flow (REQ-27 / K-3)

`tools/build_vlm_catalog.py` covers only: fetch provider lists → draft entries
for unlisted models → verify that every binding's `model_id` exists in the
provider's real list. It never auto-removes entries, and family-specific ID
conventions (vendor dash notation vs gateway dot notation) live in the tool, not
in the app. Confirmation happens in pull-request review (K-2).

```bash
# needs API keys (keyring / .env / environment, as the app uses)
python tools/build_vlm_catalog.py fetch-lists --out catalog/model_lists.json
python tools/build_vlm_catalog.py draft --lists catalog/model_lists.json \
    --base catalog/vlm_model_catalog.json --out catalog/candidate.json \
    --catalog-version 2026.12.2 --updated-at 2026-12-06 --min-app-version 2.1.0
python tools/build_vlm_catalog.py verify --lists catalog/model_lists.json \
    --catalog catalog/candidate.json
```

`verify` fails (exit code 1) when a binding's `model_id` is absent from the real
list, or when a provider list could not be fetched at all. A typo therefore
fails before the pull request, not on a user's machine.

## Status and retirement (REQ-15 / REQ-17 / REQ-28)

- `deprecated`: keep the entry, show it grayed in the picker, optionally name a
  `successor_profile_id` (only shown when the successor exists, is `active`, and
  has a capable binding). Users can keep using their selection.
- `archived`: hide from new selections; an existing selection keeps working.
- Use `status` instead of deleting: a selected profile is preserved by copying
  it into the user's `vlm_profiles.json` (marked `origin: "catalog-copy"`) when
  it disappears from the merged catalog. The copy is expired automatically when
  the profile is listed again.

For now, status changes are made in bulk during pull-request review: the target
is "the model disappeared from **all** providers' lists". A single provider's
omission is not enough. Automatic candidate detection is a future extension once
the catalog grows to dozens of entries.

## Freshness

- The app fetches this file at startup when the cached copy is older than 24
  hours, or when no adopted cache exists (manual "check now" ignores the TTL).
- Requests are conditional (`ETag` / `Last-Modified`); a `304 Not Modified` also
  counts as a successful check.
- Downloads are validated as a whole (schema/version/min app version) and adopted
  only if strictly newer; otherwise the existing cache (or the bundled catalog)
  keeps being used. There are no popups: the result is shown in the VLM settings'
  catalog section.
- The catalog URL can be overridden in settings for forks/mirrors. There is
  intentionally no file-import UI (D-5).
