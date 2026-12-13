"""互換シム（正本は tagger_engine.providers）。

実行時はモジュール自体をエンジン側へ差し替えるため、シム側への
モンキーパッチがエンジン内部の参照にも効く。明示importは型検査用。
"""

import sys as _sys
from pathlib import Path as _Path

_ROOT = str(_Path(__file__).resolve().parent.parent)
if _ROOT not in _sys.path:
    _sys.path.insert(0, _ROOT)

import os
import sys
import sys as _sys

from tagger_engine import providers as _impl
from tagger_engine.providers import (
    _ORT_DEFAULT,
    _backup_usable,
    CPU_ONLY,
    CUDA_THEN_CPU,
    GPU_PROVIDER_NAMES,
    GPU_RUNTIME_DIRNAME,
    _mirror_capi_files,
    _pip_nvidia_bin_dirs,
    _prepend_dll_search,
    capi_dir,
    classify_provider,
    gpu_runtime_partial,
    last_runtime_fallback_reason,
    prepare_failure_reason,
    prepare_runtime,
    prepared_kind,
    record_prepare_failure,
    route_from_vendor_ids,
    resolve_runtime_route,
    prompt_kind_for_device,
    enumerate_gpu_vendor_ids,
    gpu_runtime_dir,
    gpu_runtime_ready,
    has_nvidia_gpu,
    make_session,
    preload_gpu_dlls,
    resolve_providers,
)

__all__ = [
    "_ORT_DEFAULT",
    "_backup_usable",
    "CPU_ONLY",
    "CUDA_THEN_CPU",
    "GPU_PROVIDER_NAMES",
    "GPU_RUNTIME_DIRNAME",
    "_mirror_capi_files",
    "_pip_nvidia_bin_dirs",
    "_prepend_dll_search",
    "capi_dir",
    "classify_provider",
    "gpu_runtime_dir",
    "gpu_runtime_partial",
    "gpu_runtime_ready",
    "has_nvidia_gpu",
    "last_runtime_fallback_reason",
    "make_session",
    "os",
    "preload_gpu_dlls",
    "prepare_failure_reason",
    "prepare_runtime",
    "prepared_kind",
    "record_prepare_failure",
    "resolve_providers",
    "sys",
]

_sys.modules[__name__] = _impl
_impl.__file__ = __file__  # ソースピン系テストが src/ 兄弟を参照するため

from utils import log_dbg as _app_log_dbg

_impl.set_log_fn(_app_log_dbg)
try:
    from constants import WRITABLE_BASE_DIR as _WRITABLE_BASE_DIR
    _impl.set_default_base_dir(lambda: _WRITABLE_BASE_DIR)
except Exception:
    pass
