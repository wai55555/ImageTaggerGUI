# tagger-engine

ONNX tagger engine extracted from ImageTaggerGUI: model registry, inference
config validation, preprocessing, batched inference pipeline, provider
resolution, and tag postprocessing. Qt-free; no import-time side effects
(no file writes, no config reads, no probes at import).

## Installing (git dependency, pinned by commit)

The engine ships no model assets. Consumers depend on it by git subdirectory
with an exact commit pin, and select the ONNX Runtime flavour via extras:

```toml
[project]
dependencies = [
    "tagger-engine[gpu] @ git+https://github.com/wai55555/ImageTaggerGUI.git@<commit-sha>#subdirectory=tagger_engine",
]
```

Extras: `cpu` (onnxruntime), `gpu` (onnxruntime-gpu), `directml`
(onnxruntime-directml), all pinned to the same ORT version (1.23.0;
onnxruntime-directml has no 1.23.2 on PyPI, measured 2026-12-13).

## Model layout (injected by the caller)

The engine never reads an application config file. Base paths are injected:

```
<models_root>/<model_id>/
    model.onnx            (or the file named in model_config.json network.files)
    model_config.json     (model_id, model_type, inference, tags_csv, ui, network.files)
    selected_tags.csv     (or the tags_csv.file_name from the manifest)
```

- `build_tagger(model_id, models_root, resource_root=...)` discovers entries
  under `models_root` (user-writable, downloaded models land here) and an
  optional bundled `resource_root` (config-only copies).
- PixAI Tagger v0.9 has no `model_config.json` on disk; its synthesized
  pseudo-entry config lives in `tagger_engine/registry.py`. Its files are
  expected at `<models_root>/pixai-tagger-v0.9/`; pass
  `fallback_model_path` to point at a legacy download location instead.
- Tag CSVs / translation data are read from the model directory (or the
  manifest's `tags_csv.file_name`); nothing else is bundled.

## Public API (summary)

```python
import tagger_engine

built = tagger_engine.build_tagger(
    "pixai-tagger-v1.0", models_root, device="auto", onnx_threads=0,
    resource_root=bundled_models_root, base_dir=app_base_dir,
)
if built.tagger is None:
    raise RuntimeError(built.reason)  # kind: missing / unknown_model / error
if built.kind == "unsupported":
    ...  # tagger exists but must not be used for inference

results = tagger_engine.collect_tag_results(
    built.tagger, image_paths,
    thresholds=thresholds, max_tags=max_tags,
    batch_setting=0, workers_setting=0, onnx_threads_setting=0,
    progress_cb=lambda done, total: ..., stop_checker=is_stopped,
)
# results.results[i]: TagResult | None, results.statuses[i]: ItemStatus
print(tagger_engine.tagger_identity(built.tagger))
```

- Hooks (`PipelineHooks`) are called on the coordinator thread. `write_fn`
  must return `("written" | "unchanged" | "error", change)` and may call the
  `account(change)` callback at most once per item, immediately after a
  successful write. Unknown kinds and ordinary exceptions from `write_fn`
  are accounted as that item's error; `MemoryError` and `BaseException`
  propagate into the fatal path.
- Progress callbacks are throttled (same budget as the app) and run on the
  coordinator thread after each item is finalized.
- `tagger_engine.__version__`, `ort_version()`, `preprocess_version()`, and
  per-tagger `tagger_identity()` (model id, tags fingerprint, effective
  provider, fixed batch dim, unsupported reason) provide separation-key
  material; defining equivalence classes is the caller's job.

## GPU / DirectML routing

- `onnx_device` values: `auto` / `cpu` / `cuda` / `directml`. `auto` first
  tries the detected route (NVIDIA vendor id -> CUDA, everything else
  including enumeration failure -> DirectML), then the other GPU route,
  then CPU. Explicit `cuda` / `directml` requests try that provider and
  fall back to CPU with a logged reason when unavailable.
- The app entry calls `tagger_engine.providers.preload_gpu_dlls()` before
  creating inference sessions so downloaded provider DLLs can be mirrored into
  `capi/`. `tagger_engine` itself imports onnxruntime at import time; a source
  launcher cannot guarantee a pre-import step, so treat runtime swapping after
  import as unsupported and report it as a failure.
- The `gpu` extra alone is not enough for CUDA: the CUDA provider DLL and
  NVIDIA runtime libraries must also be present (pip `nvidia-*-cu12`
  wheels in a source environment, or the downloadable `gpu_runtime/`
  components in the frozen app). Without a valid `gpu_runtime/`
  manifest, `auto` falls back to CPU.
