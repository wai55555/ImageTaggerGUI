import contextlib
import sys
from pathlib import Path as _Path

# ソース起動（python src/image_tagger_gui.py）でもリポジトリ直下の
# tagger_engine を解決できるよう、ルートをパスへ足す（cwd 非依存）。
_ROOT = str(_Path(__file__).resolve().parent.parent)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

# onnxruntime を import する前に、DirectML コア差し替えを含む
# ランタイム準備（capi/ へのミラー）だけを先に済ませる。
# 基底パスはインストール先と同じ解決順（exe隣が書けなければ %LOCALAPPDATA% 等の
# 退避先）で明示注入する。引数なしの既定（cwd）だとショートカットの作業フォルダ
# 違いで gpu_runtime/ を見失う。設定値もここで読み、差し替え対象を振り分けと連動させる。
_PREPARE_FAILURE_REASON: str | None = None
try:
    import configparser as _configparser

    _SRC_DIR = str(_Path(__file__).resolve().parent)
    if _SRC_DIR not in sys.path:
        sys.path.insert(0, _SRC_DIR)
    from constants import WRITABLE_BASE_DIR as _WRITABLE_BASE_DIR

    _prepare_device = "auto"
    _raw_device = "auto"
    try:
        _cp = _configparser.ConfigParser()
        if _cp.read(_WRITABLE_BASE_DIR / "config.ini", encoding="utf-8"):
            _raw_device = _cp.get("Behavior", "onnx_device", fallback="auto")
    except (OSError, _configparser.Error):
        _raw_device = "auto"
    if _raw_device.strip().lower() in ("auto", "cpu", "cuda", "directml"):
        _prepare_device = _raw_device.strip().lower()
    from tagger_engine.providers import (
        prepare_failure_reason as _prepare_failure_reason_fn,
    )
    from tagger_engine.providers import prepare_runtime as _prepare_runtime
    from tagger_engine.providers import (
        record_prepare_failure as _record_prepare_failure,
    )
    from tagger_engine.providers import set_default_base_dir as _set_default_base_dir

    _set_default_base_dir(lambda: _WRITABLE_BASE_DIR)
    _prepare_runtime(_WRITABLE_BASE_DIR, device=_prepare_device)
    _PREPARE_FAILURE_REASON = _prepare_failure_reason_fn()
except Exception as _prepare_error:  # noqa: BLE001 - 起動は止めない（CPUへ落ちる）
    _PREPARE_FAILURE_REASON = f"prepare_runtime unavailable: {_prepare_error!r}"
    with contextlib.suppress(Exception):
        _record_prepare_failure(_PREPARE_FAILURE_REASON)
    if sys.stderr is not None:
        print(f"prepare_runtime unavailable: {_prepare_error!r}", file=sys.stderr)

from PySide6.QtCore import Qt
from PySide6.QtGui import QColor, QPalette
from PySide6.QtWidgets import QApplication, QProxyStyle, QStyle

from main_window import MainWindow


class _FastTooltipStyle(QProxyStyle):
    """Shortens the tooltip hover delay app-wide.

    Fusion's default SH_ToolTip_WakeUpDelay is 700 ms, which feels sluggish for the
    model-picker dropdown where the tooltips carry the per-model descriptions the user
    is deliberately hovering to read. 300 ms stays clear of accidental flicker while
    dragging the pointer across items.
    """

    WAKE_UP_DELAY_MS = 300

    def styleHint(self, hint, option=None, widget=None, return_data=None):
        if hint == QStyle.StyleHint.SH_ToolTip_WakeUpDelay:
            return self.WAKE_UP_DELAY_MS
        return super().styleHint(hint, option, widget, return_data)


def os_prefers_dark(app: QApplication, fallback_palette: QPalette | None = None) -> bool:
    """OS のカラースキームがダークかどうかを返す。

    アプリは Fusion スタイルを強制しており、Fusion は OS のテーマに追随しない固定
    パレットを持つ。そのため `QApplication.palette()` を見てもライト判定にしかならず、
    「システムテーマ感知が働かない」状態になっていた。Qt 6.5 以降の
    `QStyleHints.colorScheme()` はスタイルに依存せず OS 設定そのものを返すので、
    そちらを一次情報として使い、取得できない環境ではパレットの明度に戻す。

    `fallback_palette` は `setStyle(Fusion)` を適用する**前**に取得したパレットを渡すこと。
    `colorScheme()` が使えない環境こそこのフォールバックが必要な環境であり、そこで
    `app.palette()`（Fusion 適用後）を見ると常に Fusion の固定ライトパレットを見てしまい、
    このフォールバック自体が無意味になる（PR#16 レビュー指摘）。省略時は互換のため
    `app.palette()` を使うが、`main()` からは必ず退避済みのものを渡す。
    """
    try:
        scheme = app.styleHints().colorScheme()
        if scheme == Qt.ColorScheme.Dark:
            return True
        if scheme == Qt.ColorScheme.Light:
            return False
    except Exception:
        pass
    palette = fallback_palette if fallback_palette is not None else app.palette()
    return palette.color(QPalette.ColorRole.Window).lightness() < 128


def apply_dark_palette(app: QApplication) -> None:
    """Fusion 用のダークパレットを適用する。

    検出だけ直してもウィンドウ自体はライトのままなので、ログ色やハイライト色だけが
    ダーク向けになってちぐはぐになる。OS がダークなら見た目もダークに揃える。
    """
    p = QPalette()
    window = QColor(53, 53, 53)
    base = QColor(35, 35, 35)
    text = QColor(220, 220, 220)
    disabled = QColor(127, 127, 127)
    p.setColor(QPalette.ColorRole.Window, window)
    p.setColor(QPalette.ColorRole.WindowText, text)
    p.setColor(QPalette.ColorRole.Base, base)
    p.setColor(QPalette.ColorRole.AlternateBase, window)
    p.setColor(QPalette.ColorRole.ToolTipBase, window)
    p.setColor(QPalette.ColorRole.ToolTipText, text)
    p.setColor(QPalette.ColorRole.Text, text)
    p.setColor(QPalette.ColorRole.Button, window)
    p.setColor(QPalette.ColorRole.ButtonText, text)
    p.setColor(QPalette.ColorRole.BrightText, QColor(255, 80, 80))
    p.setColor(QPalette.ColorRole.Link, QColor(42, 130, 218))
    p.setColor(QPalette.ColorRole.Highlight, QColor(42, 130, 218))
    p.setColor(QPalette.ColorRole.HighlightedText, QColor(0, 0, 0))
    p.setColor(QPalette.ColorRole.PlaceholderText, disabled)
    for role in (QPalette.ColorRole.WindowText, QPalette.ColorRole.Text,
                 QPalette.ColorRole.ButtonText, QPalette.ColorRole.HighlightedText):
        p.setColor(QPalette.ColorGroup.Disabled, role, disabled)
    app.setPalette(p)


def main():
    """main entry point."""
    # 未捕捉例外が黙って消える問題への対処。windowed ビルド（console=False）では
    # sys.stderr/sys.stdout が None になり、既定の sys.excepthook は何も出力しない
    # まま GUI だけが動き続ける。QApplication 生成より前に一番最初にインストールし、
    # 以降のどの初期化コードで例外が出ても error_log.txt に残るようにする。
    from utils import install_excepthook

    install_excepthook()

    # GPU コンポーネント（gpu_runtime/）が入っていれば、最初の InferenceSession より
    # 前に CUDA/cuDNN DLL を明示ロードしておく（順序を誤るとシステム PATH 上の別
    # バージョン cuDNN を掴む）。未整備なら無害な no-op。例外は内部で握られる。
    try:
        from onnx_providers import preload_gpu_dlls

        preload_gpu_dlls()
    except Exception as exc:
        # preload_gpu_dlls() itself already catches and logs its own failures, so
        # reaching here means something outside that (e.g. the `from onnx_providers
        # import` line itself, if the module is missing from a broken build) went
        # wrong. In practice a missing onnx_providers would already have crashed the
        # process at import time via main_window's own top-level import chain, well
        # before main() runs - this handler is really just a last-resort diagnostic
        # for anything unexpected here, not the primary place that failure surfaces
        # (cubic review, PR #21).
        try:
            from utils import write_debug_log

            write_debug_log(f"main: preload_gpu_dlls unavailable ({exc!r})")
        except Exception:
            # sys.stderr (and sys.stdout) is None in a windowed PyInstaller build
            # (console=False in the spec) - print(..., file=None) falls back to
            # sys.stdout internally, which is also None there, so an unguarded
            # print() would itself raise and crash startup (cubic review, PR #22).
            if sys.stderr is not None:
                print(f"preload_gpu_dlls unavailable: {exc!r}", file=sys.stderr)

    app = QApplication(sys.argv)

    # colorScheme() が使えない環境向けのフォールバック判定は Fusion 適用前のプラット
    # フォーム既定パレットで行う必要がある（setStyle 後の palette() は Fusion の固定
    # ライトパレットになり判定できない。PR#16 レビュー指摘）。
    platform_palette = app.palette()
    app.setStyle(_FastTooltipStyle("Fusion"))

    # スタイルを適用した後に OS のテーマへ合わせる。MainWindow はこの時点のパレットから
    # ダーク判定を行うので、ウィンドウ生成より前に済ませておく必要がある。
    if os_prefers_dark(app, platform_palette):
        apply_dark_palette(app)

    # Restore the last successfully fetched provider lists before constructing the
    # window, so the model picker starts from the previous lists (REQ-S2).
    try:
        import vlm_models
        vlm_models.load_saved_live_models()
    except Exception:
        pass

    # Add the example custom connection once. The marker is saved so deleting it
    # later does not recreate it (REQ-C1/C2).
    startup_settings = None
    try:
        import app_settings
        import vlm_config
        startup_settings = app_settings.load_settings(app_settings.load_config())
        config_was_broken = app_settings.config_load_was_broken()
        if vlm_config.ensure_seed_custom_connection(startup_settings.vlm):
            # If config.ini was unreadable, keep the seed marker in memory only;
            # do not overwrite the saved backup/defaults with a startup save.
            if not config_was_broken:
                app_settings.save_config(startup_settings)
    except Exception:
        pass

    window = MainWindow(startup_settings=startup_settings)
    window.show()

    sys.exit(app.exec())

if __name__ == "__main__":
    main()
