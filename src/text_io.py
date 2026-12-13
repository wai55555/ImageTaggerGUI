"""互換シム（正本は tagger_engine.text_io）。

実行時はモジュール自体をエンジン側へ差し替えるため、シム側への
モンキーパッチがエンジン内部の参照にも効く。明示importは型検査用。
"""

import sys as _sys
from pathlib import Path as _Path

_ROOT = str(_Path(__file__).resolve().parent.parent)
if _ROOT not in _sys.path:
    _sys.path.insert(0, _ROOT)

import sys as _sys

from tagger_engine import text_io as _impl
from tagger_engine.text_io import (
    _apply_mode,
    _existing_mode,
    atomic_write_text,
    is_file,
    is_link_target,
    long_path_str,
    read_text,
)

__all__ = [
    "_apply_mode",
    "_existing_mode",
    "atomic_write_text",
    "is_file",
    "is_link_target",
    "long_path_str",
    "read_text",
]

_sys.modules[__name__] = _impl
_impl.__file__ = __file__  # ソースピン系テストが src/ 兄弟を参照するため
