"""Phase 8A の計測（付録 C.3 の固定条件）。開発用。

20,000 枚の合成 PNG を作り、7 操作を「ウォームアップ 1 回 + 5 回計測の中央値」で
ミリ秒で出力する。実データ・実 config には触れない（%TEMP% の隔離環境）。
"""
from __future__ import annotations

import json
import os
import shutil
import statistics
import sys
import tempfile
import time
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

IMAGE_COUNT = 20_000


def _make_fixture(base: Path) -> None:
    base.mkdir(parents=True, exist_ok=True)
    payload = base.parent / "_bench_pixel.png"
    if not payload.is_file():
        from PIL import Image

        Image.new("RGB", (1, 1)).save(payload)
    data = payload.read_bytes()
    for i in range(IMAGE_COUNT):
        target = base / f"img_{i:05d}.png"
        if not target.is_file():
            target.write_bytes(data)
        txt = target.with_suffix(".txt")
        if not txt.is_file():
            txt.write_text("tag1, tag2, common", encoding="utf-8")


def _measure(fn, warmup: int = 1, runs: int = 5) -> float:
    for _ in range(warmup):
        fn()
    samples = []
    for _ in range(runs):
        started = time.perf_counter()
        fn()
        samples.append((time.perf_counter() - started) * 1000.0)
    return round(statistics.median(samples), 2)


def main() -> int:
    from PySide6.QtWidgets import QApplication

    app = QApplication.instance() or QApplication([])

    from tagger_engine import providers as onnx_providers

    import app_settings
    import constants
    import main_window
    import utils
    import vlm_config

    tmp = Path(tempfile.mkdtemp(prefix="phase8a_"))
    data_dir = tmp / "images"
    _make_fixture(data_dir)

    config_path = tmp / "config.ini"
    for module in (app_settings, constants, utils):
        module.CONFIG_PATH = config_path
    vlm_config.VLM_CONNECTIONS_PATH = tmp / "vlm_connections.json"
    vlm_config.VLM_PROFILES_PATH = tmp / "vlm_profiles.json"
    app_settings.BASE_DIR = tmp
    onnx_providers.has_nvidia_gpu = lambda *a, **k: False
    main_window.MainWindow._maybe_prompt_gpu_setup = lambda self: None
    main_window.MainWindow._maybe_prompt_update_check = lambda self: None

    window = main_window.MainWindow()
    window.resize(1200, 800)
    app.processEvents()
    window.settings.paths.input_dir = str(data_dir)
    window.update_log = lambda *a, **k: None
    window.reload_image_list()
    app.processEvents()

    grid = window.grid_view_widget
    grid.load_images(window._get_image_paths(data_dir), window._tag_cache, data_dir)
    app.processEvents()
    cell = grid.cells[0] if grid.cells else None
    if cell is not None:
        cell.resize(220, 180)
        cell.image_label.resize(200, 140)
        cell.load_data(data_dir / "img_00000.png", 0)

    results: dict[str, float] = {}
    results["1_tag_cache_build_ms"] = _measure(window._build_tag_cache)
    results["2_grid_search_ms"] = _measure(lambda: (grid._on_search_changed("tag"), grid._run_search()))
    results["3_resize_ms"] = _measure(window._handle_resize_debounced)
    results["4_hover_highlight_ms"] = _measure(lambda: window._highlight_files_for_tag("tag1"))
    results["5_page_turn_ms"] = _measure(grid._display_page)
    results["6_folder_scan_ms"] = _measure(lambda: window._get_image_paths(data_dir))
    if cell is not None:
        results["7_cell_rescale_ms"] = _measure(cell._rescale_image)

    print(json.dumps({"images": IMAGE_COUNT, "results": results}, ensure_ascii=False))
    window.close()
    app.processEvents()
    shutil.rmtree(tmp, ignore_errors=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
