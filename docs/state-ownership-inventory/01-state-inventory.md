# 状態インベントリ

基準ツリー: `main` 6fc6aff（`dev` 7829ba8 とツリー同一、ba44917）。
数え方: `scripts/generate_inventory_raw.py`（AST）の出力 `raw/raw_data.json` / `raw/raw_summary.md`。
行番号は基準ツリーの `src/main_window.py` 基準（他ファイルはファイル名併記）。

## 分類の定義（この文書の使い方）

| 分類 | 意味 |
|---|---|
| 中核状態 | 業務データそのもの。失うと内容が壊れる／他状態と不整合になる |
| 表示状態 | 画面の見え方・選択・ページだけを決める |
| 処理制御 | 実行中かどうか、スレッド参照、ロック、抑止フラグ |
| キャッシュ | 再計算・再読込できる派生データ |
| 結線用参照 | 共有オブジェクト・衛星インスタンス・ウィジェットへの参照（値そのものは他所が持つ） |

スレッド列の凡例: 「GUI」= GUI スレッドだけが触る（衛星メソッドも GUI スロット経由で呼ばれるため）。
例外だけ本文に明記する。

## 65属性の一覧

「MW代入」は `main_window.py` 内 MainWindow の代入件数（AST、`_initialize_state` の初期代入を含む）。
「衛星書込」は衛星5ファイルからの `self.mw.<属性> =` 直接代入の全件（§「衛星からの書き込み全件」参照）。
「永続化」は config.ini への保存（`save_current_config` → `save_config(settings)`、debounce は `_config_save_timer` 400ms、settings_binding.py:89-96）との関係。

| 属性 | 初期化 | 意味・ライフサイクル | MW代入 | 衛星書込 | スレッド | 永続化 | 分類 |
|---|---|---|---|---|---|---|---|
| `_startup_settings` | main_window.py:252 (`__init__`) | 起動時の引数で受けた設定シード。起動直後だけ意味を持つ | 1 | 0 | GUI | 起動時の既定値 seed に使うのみ | 結線用参照 |
| `ui` | main_window.py:257 | `Ui_MainWindow` インスタンス。ウィジェット実体は `ui.setup_ui(self)` が MainWindow 属性へ張る（下記） | 1 | 0 | GUI | なし | 結線用参照 |
| `settings` | main_window.py:282 | `AppSettings`。config.ini の写しで、全設定の正本。起動時生成、以降は実行中ずっと生きる（スライダー操作でその場で書き換わり debounce 保存される） | 1 | 0（ネスト書込1件: settings_binding.py:40 の `settings.window.geometry =` のみ。多くは `save_config(settings)` 経由） | GUI（ただし開始時に deepcopy した snapshot がワーカーへ渡る。worker_host.py:158） | あり（正本そのもの） | 中核状態 |
| `_config_load_broken` | main_window.py:283 | config.ini が読めず壊れているか。起動時に一度だけ決まる | 1 | 0（衛星は `getattr(self.mw, "_config_load_broken", False)` で読む。settings_binding.py:32） | GUI | なし（保存を止めるための抑止フラグとして効く） | 中核状態 |
| `locale_manager` | main_window.py:304 | `LocaleManager`。翻訳文字列の供給源。起動時固定 | 1 | 0（衛星読取51件が最大の参照源） | GUI（`get_string` はワーカー生成時にも渡され、ワーカー内で呼ばれる。参照自体は共有） | なし（`language_code` は settings 側） | 結線用参照 |
| `_is_dark_theme` | main_window.py:308 | 起動時の OS テーマ明暗。ログ色選択用に起動時固定 | 1 | 0 | GUI | なし | 表示状態 |
| `_log_color_map` | main_window.py:309 | ログ色名→色の対応表。起動時固定 | 1 | 0 | GUI | なし | キャッシュ |
| `_is_shutting_down` | main_window.py:313 | 終了処理中フラグ。closeEvent で True になり以後戻らない | 2 | 0 | **ワーカーからも読まれる**（上書き決定ブリッジ `resolve` 内、main_window.py:2430） | なし | 処理制御 |
| `_tagger_thread` | main_window.py:315 | タギング系（tagger/captioner/VLM）の QThread 参照。実行中だけ非 None を期待するが、後始末完了まで保持される | 2 | 3 | GUI（`isRunning()` は GUI から）。ワーカー実体は別スレッドだが属性へは触らない | なし | 処理制御 |
| `_tagger_worker` | main_window.py:316 | 上記スレッド上のワーカー実体（3種のいずれか） | 2 | 6（生成 worker_host.py:201/207/210、後始末 None が3件） | GUI のみが代入。実体メソッドはワーカースレッドで動く | なし | 処理制御 |
| `_vlm_settings_dialog` | main_window.py:317 | VLM 設定ダイアログの保持参照（再表示・raise_ 用）。表示中だけ非 None | 2 | 0 | GUI | なし（中身の保存はダイアログ側） | 表示状態 |
| `_download_thread` | main_window.py:318 | モデルダウンロード用 QThread | 2 | 1 | GUI | なし | 処理制御 |
| `_downloader_worker` | main_window.py:319 | ダウンロード用ワーカー | 2 | 1 | GUI | なし | 処理制御 |
| `_gpu_dl_thread` | main_window.py:320 | GPU ランタイムダウンロード用 QThread。実体生成は衛星側（startup_prompts） | 1 | 2 | GUI | なし | 処理制御 |
| `_gpu_dl_worker` | main_window.py:321 | GPU ダウンロード用ワーカー | 1 | 2 | GUI | なし | 処理制御 |
| `_gpu_dl_progress` | main_window.py:322 | GPU 進捗ダイアログ（QProgressDialog）の参照。`WA_DeleteOnClose` のため `destroyed` で None へ戻す必要がある | 1 | 3 | GUI | なし | 表示状態 |
| `_update_check_thread` | main_window.py:323 | 更新チェック用 QThread（生成は衛星側） | 1 | 2 | GUI | なし | 処理制御 |
| `_update_check_worker` | main_window.py:324 | 更新チェック用ワーカー | 1 | 2 | GUI | なし | 処理制御 |
| `_bulk_tag_thread` | main_window.py:325 | 一括タグ追加/削除用 QThread | 2 | 1 | GUI | なし | 処理制御 |
| `_bulk_tag_worker` | main_window.py:326 | 一括タグ用ワーカー | 2 | 1 | GUI | なし | 処理制御 |
| `tag_thread` | main_window.py:327 | タグ一覧読み込み（TagLoader）用 QThread。`_tagger_*` とは別系統 | 4 | 0 | GUI | なし | 処理制御 |
| `tag_worker` | main_window.py:328 | TagLoader 実体 | 4 | 0 | GUI | なし | 処理制御 |
| `_all_tags` | main_window.py:331 | 一括表示用タグ一覧（(tag, count)）。フォルダ単位。TagLoader 完了で差し替わる | 2 | 1（tag_panel.py:171） | GUI | なし | 表示状態 |
| `_current_page` | main_window.py:332 | 一括タグ表示の現在ページ。フォルダ単位 | 2 | 2（tag_panel.py:176/178、範囲クランプを衛星側が持つ） | GUI | なし | 表示状態 |
| `_current_image_tags` | main_window.py:333 | 表示中画像のタグ一覧。画像単位 | 4 | 0（衛星読取3件） | GUI | なし（正本は画像の .txt ファイル） | 中核状態 |
| `_current_image_tag_page` | main_window.py:334 | 表示中画像タグの現在ページ。画像単位 | 6 | 0 | GUI | なし | 表示状態 |
| `_original_image_pixmap` | main_window.py:335 | デコード済み元画像。画像単位。リサイズ時に再デコードせず再利用される（main_window.py:1646 付近） | 3 | 0 | GUI | なし | キャッシュ |
| `_displayed_image_path` | main_window.py:337 | 表示中画像のパス。画像単位。同一画像の二重読み込み回避が目的（コメント main_window.py:336） | 3 | 0 | GUI | なし | 中核状態 |
| `_loaded_input_dir` | main_window.py:341 | 画像一覧が実際に反映しているフォルダ。フォルダ単位。入力欄と一覧の不整合時に戻す先として単一の正本にしている | 2 | 0 | GUI | なし | 中核状態 |
| `tag_buttons` | main_window.py:342 | 一括タグページのボタン列（生成・破棄されるウィジェット参照リスト）。ページ表示単位 | 1（要素の生成/破棄は tag_panel 側が多い） | 0（衛星読取4件） | GUI | なし | 表示状態 |
| `tag_buttons_for_image` | main_window.py:343 | 表示中画像タグのボタン列 | 1 | 0（衛星読取4件） | GUI | なし | 表示状態 |
| `_is_downloading` | main_window.py:346 | ダウンロード中フラグ（処理ロック判定の一部）。処理中のみ | 2 | 1（worker_host.py:296） | GUI | なし | 処理制御 |
| `_is_bulk_deleting` | main_window.py:347 | 一括処理中フラグ（処理ロック判定の一部）。処理中のみ | 2 | 1（worker_host.py:329） | GUI | なし | 処理制御 |
| `_session_mode_override` | main_window.py:350 | ASK 上書き確認の「常に〜」決定をタギング1回分保持する。開始ごとに None リセット（worker_host.py:175）。config.ini の保存値は変えない | 5 | 1 | **ワーカーから直接読まれる**（決定ブリッジ内、GIL 原子的単一参照として明記。main_window.py:2432） | なし（意図的に非永続） | 処理制御 |
| `_progress_last_shown_at` | main_window.py:352 | 進捗表示の間引き時刻（単調時計）。処理中のみ | 2 | 1（worker_host.py:176 で 0.0 へ戻す） | GUI | なし | 処理制御 |
| `_batch_failed_paths` | main_window.py:356 | 直近バッチの失敗画像パス。「失敗のみ」再実行用。フォルダ変更で破棄、再起動は跨がない（コメント main_window.py:355-357） | 3 | 0（衛星読取1件: 開始時に worker へ渡す） | GUI | なし | 中核状態 |
| `_resize_timer` | main_window.py:359 | リサイズ後の再フィット用 debounce（100ms、singleShot） | 1 | 0 | GUI | なし | 処理制御 |
| `_caption_save_timer` | main_window.py:364 | キャプション自動保存 debounce（`CAPTION_AUTOSAVE_DELAY_MS`、singleShot）。textChanged で start、timeout で保存 | 1 | 0 | GUI | 保存先は画像 .txt（config ではない） | 処理制御 |
| `loading_timer` | main_window.py:368 | タグ読み込み中のローディング表示タイマー。`reload_tags_only` が遅延生成する | 2 | 0（衛星は stop だけ呼ぶ。tag_panel.py:167-168） | GUI | なし | 処理制御 |
| `loading_state` | main_window.py:369 | ローディング点滅の段階（0-3） | 2 | 0 | GUI | なし | 表示状態 |
| `_sliders` | main_window.py:370 | スライダーウィジェット辞書 `key -> (QSlider, QLabel)`。値の正本は settings で、これはウィジェット参照 | 1（要素追加は settings_binding.create_slider_group） | 0（衛星読取3件） | GUI | なし（値は settings 経由） | 結線用参照 |
| `_suppress_slider_touch` | main_window.py:373 | プログラム的同期中は touched を付けない抑止フラグ。同期の瞬間だけ True | 1 | 2（settings_binding.py:101/112） | GUI | なし | 処理制御 |
| `_suppress_slider_save` | main_window.py:376 | プログラム的同期中は保存しない抑止フラグ。同期の瞬間だけ True | 1 | 2（settings_binding.py:102/113） | GUI | 間接あり（保存抑止） | 処理制御 |
| `_controls_enabled` | main_window.py:379 | 全体ロック中かどうか。Undo ボタンの再有効化判定にも使われる | 2 | 0（衛星読取2件） | GUI | なし | 処理制御 |
| `_last_text_ui` | main_window.py:382 | 直近に適用した text_ui（captioner/VLM）表示状態。分割器の再配分の差分基準 | 2 | 0 | GUI | なし | 表示状態 |
| `_category_settings_dialog` | main_window.py:383 | カテゴリ設定ダイアログの保持参照。生成は衛星側（settings_binding.py:141） | 1 | 1 | GUI | なし（保存はダイアログ確定時に settings へ） | 表示状態 |
| `_image_viewer_dialog` | main_window.py:384 | 画像ビューアダイアログの保持参照（単一インスタンスを使い回す） | 3 | 0 | GUI | なし | 表示状態 |
| `undo_manager` | main_window.py:388 | `UndoManager(max_history=50)`。セッション全体で生きる履歴スタック | 1 | 0（衛星読取2件） | GUI（ワーカー完了はシグナル経由で GUI が push する） | なし | 中核状態 |
| `_model_mode` | main_window.py:391 | `ModelModeController` インスタンス（結線用） | 1 | 0 | GUI | なし | 結線用参照 |
| `_startup` | main_window.py:393 | `StartupPrompts` インスタンス | 1 | 0 | GUI | なし | 結線用参照 |
| `_tag_panel` | main_window.py:395 | `TagPanel` インスタンス | 1 | 0 | GUI | なし | 結線用参照 |
| `_settings_binding` | main_window.py:397 | `SettingsBinding` インスタンス | 1 | 0 | GUI | なし | 結線用参照 |
| `_workers` | main_window.py:399 | `WorkerHost` インスタンス | 1 | 0 | GUI | なし | 結線用参照 |
| `tag_translation_map` | main_window.py:401 | タグ翻訳マップ（v0.9 base + v1.0 override で合成）。起動時＋再読込で更新 | 3 | 0（衛星読取3件） | GUI | なし（正本は翻訳 CSV） | キャッシュ |
| `_tag_map_stamp` | main_window.py:403 | 翻訳 CSV の「正本が現れた」判定スタンプ（存在＋mtime 組） | 5 | 0 | GUI | なし | キャッシュ |
| `_tag_map_retry_stamp` | main_window.py:405 | 空マップが返ったスタンプ（無限再試行の抑止） | 4 | 0 | GUI | なし | キャッシュ |
| `_tag_map_abandoned_stamp` | main_window.py:407 | 再試行を打ち切ったスタンプ | 3 | 0 | GUI | なし | キャッシュ |
| `_tag_map_abandoned_at` | main_window.py:409 | 打ち切り時刻（monotonic）。クールダウン後に1回だけ再試行 | 3 | 0 | GUI | なし | キャッシュ |
| `_caption_loaded_text` | main_window.py:411 | キャプション欄が最後にロード／保存した内容（dirty 判定の基準）。画像単位 | 7 | 0 | GUI | なし（保存内容そのものは .txt） | 中核状態 |
| `_tag_display_language` | main_window.py:412 | タグ表示言語（"English" 既定）。言語コンボ変更で更新 | 1 | 1（tag_panel.py:130） | GUI | なし（`settings.language_code` とは別物） | 表示状態 |
| `_current_caption_image_path` | main_window.py:413 | キャプション保存先の画像パス。画像単位 | 4 | 0 | GUI | 保存先の特定に使う | 中核状態 |
| `_tag_cache` | main_window.py:416 | ホバー・ハイライト用の `path -> tags set` キャッシュ。フォルダ単位（`_build_tag_cache` で構築、`_reset_folder_state` で破棄） | 3 | 0（衛星読取1件） | GUI | なし | キャッシュ |
| `_tag_button_min_width` | main_window.py:419 | タグボタンの最小幅（定数相当） | 1 | 0（衛星読取2件） | GUI | なし | 表示状態 |
| `_tag_button_min_height` | main_window.py:420 | タグボタンの最小高さ（定数相当） | 1 | 0（衛星読取2件） | GUI | なし | 表示状態 |
| `_saved_bulk_page` | main_window.py:857（`reload_tags_only` 内。初期化は遅延） | タグ再読込前の `_current_page` 退避。TagPanel が `getattr(self.mw, '_saved_bulk_page', None)` で読み、消費後に None へ戻す（tag_panel.py:173/179） | 2 | 1（tag_panel.py:179） | GUI | なし | 表示状態 |

### 65属性の外にあるもの（母集団の差分として記録）

1. **`_config_save_timer`** — MainWindow 内に代入がなく、衛星（settings_binding.py:91-96）が `self.mw` へ動的生成する唯一の属性（400ms debounce タイマー、親は mw）。テストも存在を前提にする（tests/test_phase5_settings_integrity.py:272/287）。65属性の数え方（MainWindow 内代入）からは漏れるが、所有権の観点では衛星が MW を借りて作った状態であり、移譲時に最初に問題になる形の典型例。
2. **ウィジェット参照 42件** — MainWindow クラスのクラスレベル注釈（main_window.py:180-245）と `ui_main_window.setup_ui(main_window)` が `main_window.<widget> = ...` と張る参照群（`central_widget`, `image_list`, `caption_text_edit`, `run_button`, `model_combo`, `language_combo` 等42件）。`self.ui` はこの生成器への参照でしかなく、値の状態は持たない。65属性には含めない（代入場所が ui_main_window.py 側のため）。移譲で問題になるのは「表示状態をウィジェットから逆読みする経路」（例: 言語を `language_combo.currentText()` から読む tag_panel.py:130）だけであり、参照そのものは結線用参照として一括で扱える。
3. **`getattr` 経由の読み取り** — AST の通常読み取りに現れない。実測は2件のみ: `_config_load_broken`（settings_binding.py:32）と `_saved_bulk_page`（tag_panel.py:173）。どちらも「属性があるとは限らない」前提の防御であり、所有権移譲時に検索で漏れやすい箇所。

## 衛星からの書き込み全件（AST確定 39件）

数え方: 衛星5ファイルの AST で `self.mw.<属性>` への直接代入（Assign/AugAssign/AnnAssign ターゲット）。複合代入 `self.mw._gpu_dl_thread = self.mw._gpu_dl_worker = None` は2件に数える。grep 概数の約37件との差はこの数え方と、settings_binding.py:92 の `_config_save_timer` を含むため（grep 側は属性名を拾う形で近似していた）。

| ファイル:行 | 衛星メソッド | 対象属性 |
|---|---|---|
| worker_host.py:175 | `_start_tagging_thread` | `_session_mode_override` |
| worker_host.py:176 | `_start_tagging_thread` | `_progress_last_shown_at` |
| worker_host.py:198 | `_start_tagging_thread` | `_tagger_thread` |
| worker_host.py:201 | `_start_tagging_thread` | `_tagger_worker` |
| worker_host.py:207 | `_start_tagging_thread` | `_tagger_worker` |
| worker_host.py:210 | `_start_tagging_thread` | `_tagger_worker` |
| worker_host.py:243 | `_cleanup_tagger_thread` | `_tagger_worker` |
| worker_host.py:274 | `_cleanup_tagger_thread` | `_tagger_thread` |
| worker_host.py:275 | `_cleanup_tagger_thread` | `_tagger_worker` |
| worker_host.py:279 | `_cleanup_tagger_thread` | `_tagger_thread` |
| worker_host.py:283 | `_cleanup_tagger_thread` | `_tagger_worker` |
| worker_host.py:296 | `_start_download_thread` | `_is_downloading` |
| worker_host.py:300 | `_start_download_thread` | `_download_thread` |
| worker_host.py:301 | `_start_download_thread` | `_downloader_worker` |
| worker_host.py:329 | `_start_bulk_tag_worker` | `_is_bulk_deleting` |
| worker_host.py:332 | `_start_bulk_tag_worker` | `_bulk_tag_thread` |
| worker_host.py:334 | `_start_bulk_tag_worker` | `_bulk_tag_worker` |
| startup_prompts.py:164 | `_maybe_prompt_update_check` | `_update_check_thread` |
| startup_prompts.py:165 | `_maybe_prompt_update_check` | `_update_check_worker` |
| startup_prompts.py:182 | `_on_update_check_finished` | `_update_check_thread` |
| startup_prompts.py:182 | `_on_update_check_finished` | `_update_check_worker` |
| startup_prompts.py:253 | `_start_gpu_runtime_download` | `_gpu_dl_progress` |
| startup_prompts.py:255 | `_start_gpu_runtime_download` | `_gpu_dl_thread` |
| startup_prompts.py:256 | `_start_gpu_runtime_download` | `_gpu_dl_worker` |
| startup_prompts.py:271 | `_on_gpu_dl_progress_destroyed` | `_gpu_dl_progress` |
| startup_prompts.py:308 | `_on_gpu_runtime_finished` | `_gpu_dl_progress` |
| startup_prompts.py:315 | `_on_gpu_runtime_finished` | `_gpu_dl_thread` |
| startup_prompts.py:315 | `_on_gpu_runtime_finished` | `_gpu_dl_worker` |
| settings_binding.py:92 | `_save_config_soon` | `_config_save_timer`（65属性の外） |
| settings_binding.py:101 | `_sync_settings_sliders` | `_suppress_slider_touch` |
| settings_binding.py:102 | `_sync_settings_sliders` | `_suppress_slider_save` |
| settings_binding.py:112 | `_sync_settings_sliders` | `_suppress_slider_touch` |
| settings_binding.py:113 | `_sync_settings_sliders` | `_suppress_slider_save` |
| settings_binding.py:141 | `_open_category_settings_dialog` | `_category_settings_dialog` |
| tag_panel.py:130 | `toggle_tag_language` | `_tag_display_language` |
| tag_panel.py:171 | `_update_bulk_tag_buttons` | `_all_tags` |
| tag_panel.py:176 | `_update_bulk_tag_buttons` | `_current_page` |
| tag_panel.py:178 | `_update_bulk_tag_buttons` | `_current_page` |
| tag_panel.py:179 | `_update_bulk_tag_buttons` | `_saved_bulk_page` |

ネスト書き込み（`self.mw.<root>.<sub> =`）は1件のみ: settings_binding.py:40 `self.mw.settings.window.geometry = ...`。`settings` オブジェクトの内部は主に `save_config(settings)` とスライダー側 `setattr(section, key, ...)`（settings_binding.py:70 付近）で書き換わるため、直接代入としてはほぼ現れない。

衛星からのメソッド呼び出しは80件・37種（集約は `raw/raw_summary.md`）。上位は `update_log` 15件、`_is_processing` 6件、`save_current_config` 6件。衛星が MW メソッドを借りる依存は、属性書き込み（39件）より呼び出し側（80件）が大きい。

## 衛星側の自前状態（所有権が既に移っているもの）

AST で衛星5ファイルの `self.<属性> =`（`self.mw` を除く）を数えた結果は3件のみで、すべて TagPanel のホバー・ハイライト用:

| ファイル:行 | 属性 | 備考 |
|---|---|---|
| tag_panel.py:338 | `_highlighted_items` | `__init__` で初期化されず、`getattr(self, ..., [])` で防御的に読む（tag_panel.py:346） |
| tag_panel.py:339 | `_highlighted_tag` | 同上（tag_panel.py:321） |
| tag_panel.py:352 | `_highlighted_items` | `_clear_highlight` で空に戻す |

残り4衛星（WorkerHost / StartupPrompts / SettingsBinding / ModelModeController）は `self.mw` 以外のインスタンス状態を持たない（`__init__` は `self.mw = mw` のみ）。寿命については次が例外:

- `worker_host._detached_threads`（worker_host.py:35、モジュール変数）: 終了しなかった QThread の最後の参照をウィンドウ破棄後も保持するための置き場。通常は空。コメント（worker_host.py:21-34）に「インスタンス属性に置くと破棄時に参照が消え稼働中 QThread が破棄される」旨が明記されており、意図的に MW の外にある唯一の状態。

## 分類の集計（65属性）

上表の分類を行ごとに数えた実測（合計65）:

| 分類 | 件数 | 主なもの |
|---|---|---|
| 中核状態 | 9 | settings、_current_image_tags、_displayed_image_path、_loaded_input_dir、_caption_loaded_text、_current_caption_image_path、_batch_failed_paths、undo_manager、_config_load_broken |
| 表示状態 | 16 | ページ類（_current_page/_current_image_tag_page/_saved_bulk_page）、ボタン列2件、ダイアログ保持参照3件、_last_text_ui、_tag_display_language、_is_dark_theme、loading_state |
| 処理制御 | 23 | スレッド/ワーカー参照ペア7系統（14件）、ロック系フラグ（_is_downloading/_is_bulk_deleting/_is_shutting_down/_controls_enabled）、抑止フラグ2件、タイマー3件、_session_mode_override、_progress_last_shown_at |
| キャッシュ | 8 | _original_image_pixmap、tag_translation_map、stamp類4件、_tag_cache、_log_color_map |
| 結線用参照 | 9 | ui、locale_manager、_sliders、衛星インスタンス5件（_model_mode/_startup/_tag_panel/_settings_binding/_workers）、_startup_settings |

## 未確認

- `_log_color_map` の生成内容（`_get_log_color_map`）は読んでいない。分類だけ仮置きした。
- 分類の境界（`_original_image_pixmap` をキャッシュか表示状態か等）は判断材料であり、数値の正しさには影響しない。
