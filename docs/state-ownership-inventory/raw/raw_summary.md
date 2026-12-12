# 生データ要約（generate_inventory_raw.py の出力）

- src/main_window.py: 2516 行（Python splitlines）
- MainWindow メソッド: 141（うち本体1文: docstringを含む数え方で 43、docstringを除くと 51）
- MainWindow 内代入属性: 65 種
- 衛星5ファイルの `self.mw` を含む行: 合計 324（{'worker_host.py': 88, 'startup_prompts.py': 84, 'settings_binding.py': 48, 'tag_panel.py': 95, 'model_mode_controller.py': 9, 'TOTAL': 324}）
- 衛星からの self.mw.<属性> への書き込み(AST): 39 件
- 衛星からの self.mw.<メソッド> 呼び出し(AST): 80 件 / 37 種
- tests/: 全ファイル 58、test_*.py 56、def test_ 989 件

## 属性一覧（代入・読み取り件数）

| 属性 | 初期化(最初) | MW内代入 | MW内読取 | 衛星書込 | 衛星読取 | テスト参照 |
|---|---|---|---|---|---|---|
| _all_tags | 331行 | 2 | 1 | 1 | 2 | 2 |
| _batch_failed_paths | 356行 | 3 | 1 | 0 | 1 | 2 |
| _bulk_tag_thread | 325行 | 2 | 7 | 1 | 4 | 4 |
| _bulk_tag_worker | 326行 | 2 | 3 | 1 | 0 | 1 |
| _caption_loaded_text | 411行 | 7 | 2 | 0 | 0 | 9 |
| _caption_save_timer | 364行 | 1 | 8 | 0 | 0 | 2 |
| _category_settings_dialog | 383行 | 1 | 2 | 1 | 8 | 0 |
| _config_load_broken | 283行 | 1 | 0 | 0 | 0 | 2 |
| _controls_enabled | 379行 | 2 | 2 | 0 | 2 | 1 |
| _current_caption_image_path | 413行 | 4 | 3 | 0 | 0 | 13 |
| _current_image_tag_page | 334行 | 6 | 2 | 0 | 2 | 1 |
| _current_image_tags | 333行 | 4 | 0 | 0 | 3 | 5 |
| _current_page | 332行 | 2 | 2 | 2 | 2 | 4 |
| _displayed_image_path | 337行 | 3 | 1 | 0 | 0 | 3 |
| _download_thread | 318行 | 2 | 5 | 1 | 5 | 1 |
| _downloader_worker | 319行 | 2 | 3 | 1 | 7 | 0 |
| _gpu_dl_progress | 322行 | 1 | 0 | 3 | 8 | 9 |
| _gpu_dl_thread | 320行 | 1 | 1 | 2 | 11 | 3 |
| _gpu_dl_worker | 321行 | 1 | 1 | 2 | 11 | 3 |
| _image_viewer_dialog | 384行 | 3 | 13 | 0 | 0 | 6 |
| _is_bulk_deleting | 347行 | 2 | 1 | 1 | 0 | 18 |
| _is_dark_theme | 308行 | 1 | 2 | 0 | 1 | 0 |
| _is_downloading | 346行 | 2 | 3 | 1 | 0 | 3 |
| _is_shutting_down | 313行 | 2 | 8 | 0 | 3 | 1 |
| _last_text_ui | 382行 | 2 | 1 | 0 | 0 | 2 |
| _loaded_input_dir | 341行 | 2 | 1 | 0 | 0 | 2 |
| _log_color_map | 309行 | 1 | 2 | 0 | 0 | 0 |
| _model_mode | 391行 | 1 | 3 | 0 | 1 | 2 |
| _original_image_pixmap | 335行 | 3 | 8 | 0 | 0 | 1 |
| _progress_last_shown_at | 352行 | 2 | 1 | 1 | 0 | 0 |
| _resize_timer | 359行 | 1 | 3 | 0 | 0 | 0 |
| _saved_bulk_page | 857行 | 2 | 0 | 1 | 0 | 0 |
| _session_mode_override | 350行 | 5 | 3 | 1 | 0 | 0 |
| _settings_binding | 397行 | 1 | 6 | 0 | 0 | 0 |
| _sliders | 370行 | 1 | 0 | 0 | 3 | 3 |
| _startup | 393行 | 1 | 9 | 0 | 0 | 0 |
| _startup_settings | 252行 | 1 | 2 | 0 | 0 | 0 |
| _suppress_slider_save | 376行 | 1 | 0 | 2 | 1 | 0 |
| _suppress_slider_touch | 373行 | 1 | 0 | 2 | 1 | 0 |
| _tag_button_min_height | 420行 | 1 | 0 | 0 | 2 | 1 |
| _tag_button_min_width | 419行 | 1 | 0 | 0 | 2 | 1 |
| _tag_cache | 416行 | 3 | 7 | 0 | 1 | 11 |
| _tag_display_language | 412行 | 1 | 1 | 1 | 3 | 1 |
| _tag_map_abandoned_at | 409行 | 3 | 2 | 0 | 0 | 2 |
| _tag_map_abandoned_stamp | 407行 | 3 | 2 | 0 | 0 | 0 |
| _tag_map_retry_stamp | 405行 | 4 | 2 | 0 | 0 | 0 |
| _tag_map_stamp | 403行 | 5 | 2 | 0 | 0 | 11 |
| _tag_panel | 395行 | 1 | 17 | 0 | 0 | 0 |
| _tagger_thread | 315行 | 2 | 9 | 3 | 11 | 17 |
| _tagger_worker | 316行 | 2 | 8 | 6 | 16 | 9 |
| _update_check_thread | 323行 | 1 | 1 | 2 | 8 | 10 |
| _update_check_worker | 324行 | 1 | 1 | 2 | 5 | 1 |
| _vlm_settings_dialog | 317行 | 2 | 5 | 0 | 0 | 0 |
| _workers | 399行 | 1 | 7 | 0 | 0 | 0 |
| loading_state | 369行 | 2 | 2 | 0 | 0 | 0 |
| loading_timer | 368行 | 2 | 3 | 0 | 2 | 0 |
| locale_manager | 304行 | 1 | 75 | 0 | 51 | 4 |
| settings | 282行 | 1 | 49 | 0 | 23 | 84 |
| tag_buttons | 342行 | 1 | 1 | 0 | 4 | 1 |
| tag_buttons_for_image | 343行 | 1 | 1 | 0 | 4 | 4 |
| tag_thread | 327行 | 4 | 11 | 0 | 0 | 0 |
| tag_translation_map | 401行 | 3 | 2 | 0 | 3 | 11 |
| tag_worker | 328行 | 4 | 8 | 0 | 0 | 0 |
| ui | 257行 | 1 | 1 | 0 | 0 | 0 |
| undo_manager | 388行 | 1 | 24 | 0 | 2 | 15 |

## 衛星からの書き込み全件

| ファイル:行 | 衛星メソッド | 対象 | 行内容 |
|---|---|---|---|
| tag_panel.py:171 | _update_bulk_tag_buttons | mw._all_tags | self.mw._all_tags = all_tags |
| worker_host.py:332 | _start_bulk_tag_worker | mw._bulk_tag_thread | self.mw._bulk_tag_thread = new_qthread() |
| worker_host.py:334 | _start_bulk_tag_worker | mw._bulk_tag_worker | self.mw._bulk_tag_worker = worker |
| settings_binding.py:141 | _open_category_settings_dialog | mw._category_settings_dialog | self.mw._category_settings_dialog = CategoryTagSettingsDialog( |
| tag_panel.py:176 | _update_bulk_tag_buttons | mw._current_page | self.mw._current_page = min(saved_page, total_pages - 1) |
| tag_panel.py:178 | _update_bulk_tag_buttons | mw._current_page | self.mw._current_page = 0 |
| worker_host.py:300 | _start_download_thread | mw._download_thread | self.mw._download_thread = new_qthread() |
| worker_host.py:301 | _start_download_thread | mw._downloader_worker | self.mw._downloader_worker = _ui("DownloaderWorker")(self.mw.locale_manager.get_string, model_id=self.mw.settings.model.model_id) |
| startup_prompts.py:253 | _start_gpu_runtime_download | mw._gpu_dl_progress | self.mw._gpu_dl_progress = progress |
| startup_prompts.py:271 | _on_gpu_dl_progress_destroyed | mw._gpu_dl_progress | self.mw._gpu_dl_progress = None |
| startup_prompts.py:308 | _on_gpu_runtime_finished | mw._gpu_dl_progress | self.mw._gpu_dl_progress = None |
| startup_prompts.py:255 | _start_gpu_runtime_download | mw._gpu_dl_thread | self.mw._gpu_dl_thread = _ui("QThread")() |
| startup_prompts.py:315 | _on_gpu_runtime_finished | mw._gpu_dl_thread | self.mw._gpu_dl_thread = self.mw._gpu_dl_worker = None |
| startup_prompts.py:256 | _start_gpu_runtime_download | mw._gpu_dl_worker | self.mw._gpu_dl_worker = GpuRuntimeDownloadWorker(self.mw.locale_manager.get_string) |
| startup_prompts.py:315 | _on_gpu_runtime_finished | mw._gpu_dl_worker | self.mw._gpu_dl_thread = self.mw._gpu_dl_worker = None |
| worker_host.py:329 | _start_bulk_tag_worker | mw._is_bulk_deleting | self.mw._is_bulk_deleting = True |
| worker_host.py:296 | _start_download_thread | mw._is_downloading | self.mw._is_downloading = True |
| worker_host.py:176 | _start_tagging_thread | mw._progress_last_shown_at | self.mw._progress_last_shown_at = 0.0 |
| tag_panel.py:179 | _update_bulk_tag_buttons | mw._saved_bulk_page | self.mw._saved_bulk_page = None |
| worker_host.py:175 | _start_tagging_thread | mw._session_mode_override | self.mw._session_mode_override = None |
| settings_binding.py:102 | _sync_settings_sliders | mw._suppress_slider_save | self.mw._suppress_slider_save = True |
| settings_binding.py:113 | _sync_settings_sliders | mw._suppress_slider_save | self.mw._suppress_slider_save = False |
| settings_binding.py:101 | _sync_settings_sliders | mw._suppress_slider_touch | self.mw._suppress_slider_touch = True |
| settings_binding.py:112 | _sync_settings_sliders | mw._suppress_slider_touch | self.mw._suppress_slider_touch = False |
| tag_panel.py:130 | toggle_tag_language | mw._tag_display_language | self.mw._tag_display_language = self.mw.language_combo.currentText() |
| worker_host.py:198 | _start_tagging_thread | mw._tagger_thread | self.mw._tagger_thread = new_qthread() |
| worker_host.py:274 | _cleanup_tagger_thread | mw._tagger_thread | self.mw._tagger_thread = None |
| worker_host.py:279 | _cleanup_tagger_thread | mw._tagger_thread | self.mw._tagger_thread = None |
| worker_host.py:201 | _start_tagging_thread | mw._tagger_worker | self.mw._tagger_worker = _ui("VlmCaptionWorker")( |
| worker_host.py:207 | _start_tagging_thread | mw._tagger_worker | self.mw._tagger_worker = _ui("CaptionerThreadWorker")(snapshot, self.mw._make_decision_requester(), self.mw.locale_manager.get_string, selected_file_path=select |
| worker_host.py:210 | _start_tagging_thread | mw._tagger_worker | self.mw._tagger_worker = _ui("TaggerThreadWorker")(snapshot, self.mw._make_decision_requester(), self.mw.locale_manager.get_string, selected_file_path=selected_ |
| worker_host.py:243 | _cleanup_tagger_thread | mw._tagger_worker | self.mw._tagger_worker = None |
| worker_host.py:275 | _cleanup_tagger_thread | mw._tagger_worker | self.mw._tagger_worker = None |
| worker_host.py:283 | _cleanup_tagger_thread | mw._tagger_worker | self.mw._tagger_worker = None |
| startup_prompts.py:164 | _maybe_prompt_update_check | mw._update_check_thread | self.mw._update_check_thread = _ui("QThread")() |
| startup_prompts.py:182 | _on_update_check_finished | mw._update_check_thread | self.mw._update_check_thread = self.mw._update_check_worker = None |
| startup_prompts.py:165 | _maybe_prompt_update_check | mw._update_check_worker | self.mw._update_check_worker = UpdateCheckWorker(constants.APP_VERSION) |
| startup_prompts.py:182 | _on_update_check_finished | mw._update_check_worker | self.mw._update_check_thread = self.mw._update_check_worker = None |

## 衛星からのネスト書き込み（self.mw.<root>.<sub> への代入）

| ファイル:行 | 衛星メソッド | ルート | 行内容 |
|---|---|---|---|
| settings_binding.py:40 | save_current_config | mw.settings | self.mw.settings.window.geometry = f"{self.mw.width()}x{self.mw.height()}+{self.mw.x()}+{self.mw.y()}" |

## 衛星からのメソッド呼び出し集約

| メソッド | MainWindow定義 | 件数 | ファイル |
|---|---|---|---|
| update_log | ○ | 15 | startup_prompts.py, tag_panel.py, worker_host.py |
| _is_processing | ○ | 6 | tag_panel.py, worker_host.py |
| save_current_config | ○ | 6 | model_mode_controller.py, settings_binding.py, startup_prompts.py |
| _current_model_entry | ○ | 3 | settings_binding.py, worker_host.py |
| _make_decision_requester | ○ | 3 | worker_host.py |
| _sync_settings_sliders | ○ | 3 | model_mode_controller.py, settings_binding.py |
| _current_model_categories | ○ | 2 | settings_binding.py |
| _get_image_tags_per_page | ○ | 2 | tag_panel.py |
| _get_translation_index | ○ | 2 | tag_panel.py |
| _load_image_tags | ○ | 2 | tag_panel.py |
| _show_update_prompt | ○ | 2 | startup_prompts.py |
| _start_bulk_tag_worker | ○ | 2 | tag_panel.py |
| _tag_display_grid_dims | ○ | 2 | tag_panel.py |
| _update_tag_cache_entry | ○ | 2 | tag_panel.py |
| _update_ui_for_processing | ○ | 2 | worker_host.py |
| _update_undo_redo_buttons | ○ | 2 | tag_panel.py |
| display_current_tag_page | ○ | 2 | tag_panel.py |
| reload_tags_only | ○ | 2 | tag_panel.py |
| update_button_text_alignment | ○ | 2 | tag_panel.py |
| _build_tag_cache | ○ | 1 | tag_panel.py |
| _check_model_status_and_update_ui | ○ | 1 | model_mode_controller.py |
| _cleanup_tagger_thread | ○ | 1 | worker_host.py |
| _detach_running_thread | ○ | 1 | worker_host.py |
| _display_image_tag_page | ○ | 1 | tag_panel.py |
| _refresh_shared_tag_translation_map | ○ | 1 | model_mode_controller.py |
| _save_config_soon | ○ | 1 | settings_binding.py |
| _set_bulk_controls_enabled | ○ | 1 | tag_panel.py |
| _set_main_controls_enabled | ○ | 1 | worker_host.py |
| _settings_snapshot | ○ | 1 | worker_host.py |
| _start_gpu_runtime_download | ○ | 1 | startup_prompts.py |
| _wait_for_tagger_thread_stop | ○ | 1 | worker_host.py |
| height | × | 1 | settings_binding.py |
| isMaximized | × | 1 | settings_binding.py |
| isMinimized | × | 1 | settings_binding.py |
| width | × | 1 | settings_binding.py |
| x | × | 1 | settings_binding.py |
| y | × | 1 | settings_binding.py |

## 衛星だけが MW に作る属性（MainWindow 内代入65種の外）

| 属性 | 書き込み | 経路 |
|---|---|---|
| _config_save_timer | settings_binding.py:92 (_save_config_soon) | self.mw._config_save_timer = _ui("QTimer")(self.mw) |

## 衛星側の自前状態（self.<属性> への代入）

| ファイル:行 | クラス.メソッド | 属性 | 行内容 |
|---|---|---|---|
| tag_panel.py:338 | TagPanel._highlight_files_for_tag | _highlighted_items | self._highlighted_items = highlighted |
| tag_panel.py:339 | TagPanel._highlight_files_for_tag | _highlighted_tag | self._highlighted_tag = tag_name |
| tag_panel.py:352 | TagPanel._clear_highlight | _highlighted_items | self._highlighted_items = [] |

## モジュール変数（衛星5ファイル + main_window）

| ファイル:行 | 名前 | 行内容 |
|---|---|---|
| worker_host.py:35 | _detached_threads | _detached_threads: list = []  # QThread（main_window の import を遅延解決するため型は付けない） |
| main_window.py:112 | _WIN_PRIMARY_LANGID_TO_CODE | _WIN_PRIMARY_LANGID_TO_CODE = { |
| main_window.py:118 | _WIN_CHINESE_SUBLANG_TO_CODE | _WIN_CHINESE_SUBLANG_TO_CODE = { |
| main_window.py:126 | _TAG_MAP_RETRY_COOLDOWN_SECONDS | _TAG_MAP_RETRY_COOLDOWN_SECONDS = 60.0 |
