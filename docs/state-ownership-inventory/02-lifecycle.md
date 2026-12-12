# ライフサイクル要約

基準ツリー: `main` 6fc6aff（`dev` 7829ba8 とツリー同一）。
経路の全追跡はしていない。確認できない点は「未確認」と明記する。
属性名の意味・分類は `01-state-inventory.md` を参照。

## 1. ワーカー／QThread 系統

共通形: ワーカーは `QObject`（`moveToThread`）、生成・配線・開始は GUI スレッド、結果はシグナルで GUI へ戻る。停止要求は全系統とも `threading.Event` を立てる `stop()`（`is_stopped` を `stop_checker` として素通しする形が `workers.py` / `vlm_worker.py` に共通）。

| 系統 | 生成場所 | 終了・破棄 | MainWindow へ書き戻す状態 |
|---|---|---|---|
| タギング（tagger） | worker_host.py:198-215 `_start_tagging_thread`（`_tagger_thread`/`_tagger_worker` へ代入） | `finished` → `_on_tagger_finished` → `_cleanup_tagger_thread`（worker_host.py:228-284）: 実行中なら `quit()` して最大5秒待機（`processEvents` を挟む `wait_for_thread_stop`、worker_host.py:121-134）。終わらなければ `detach_running_thread` で参照だけ手放し、スレッドはモジュール変数 `_detached_threads` が保持。`terminate()` は使わない | シグナル経由のみ: `log_message`、`progress_update`（→`_progress_last_shown_at` 更新 main_window.py:2255 付近）、`batch_completed`/`batch_failed`（→ `_batch_failed_paths`、Undo への push）、`finished`、`reload_image_list_signal` |
| キャプション生成（captioner） | 同上（分岐は worker_host.py:209-210） | タギングと同一の後始末経路を共有 | 同上。結果テキストは `_on_*_finished` 系スロットが `_caption_loaded_text` 等へ反映（間接） |
| VLM キャプション | 同上（worker_host.py:201-206）。単体テスト実行は main_window.py:1173 付近の別経路（`_run_vlm_single_test`） | 同上。単体テスト側の後始末は未確認（この文書では経路を追っていない） | 同上 + `single_test_result`。`batch_failed` は「失敗のみ再実行」の対象集合として `_batch_failed_paths` へ |
| 一括タグ追加/削除 | worker_host.py:320-346 `_start_bulk_tag_worker` | `finished` → `_on_bulk_tag_finished`（main_window.py:1889 付近）で参照を None へ戻す。待機・detach の経路はタギングほど厚くない（未確認: タイムアウト時の扱い詳細） | `bulk_add_completed`/`bulk_delete_completed` → `_update_bulk_tag_buttons`（tag_panel.py:165）→ `_all_tags`/`_current_page` の書換えと `loading_timer.stop()` |
| タグ一覧読み込み（TagLoader） | main_window.py:895-908 `reload_tags_only`（`tag_thread`/`tag_worker`、接頭辞 `_` なし） | `finished` → `_on_tag_loader_finished`（main_window.py:1881-1891）: `quit()` + `wait()`（無制限）+ `deleteLater`、`_is_shutting_down` 時は早期 return | `tags_loaded` → `_update_bulk_tag_buttons`（`_all_tags` 差替え、ページのクランプ・復元） |
| モデルダウンロード | worker_host.py:286-311 `_start_download_thread` | `download_finished` → `_on_download_finished`（main_window.py 側で参照を None へ） | `progress_update` → `_update_download_progress`、`download_finished` の bool |
| GPU ランタイムダウンロード | startup_prompts.py:253-266 `_start_gpu_runtime_download` | `download_finished` → `_on_gpu_runtime_finished`（startup_prompts.py:284-324）: `_is_shutting_down` 時は早期 return し、closeEvent 側が後始末する二重化された形 | `progress_update` → `_gpu_dl_progress`（QProgressDialog）への反映のみ。属性書戻しは完了時の参照クリア3件 |
| 更新チェック | startup_prompts.py:164-172 `_maybe_prompt_update_check` | `check_finished` → `_on_update_check_finished`（startup_prompts.py:176-188）: `quit()` + `wait()` + `deleteLater` + 参照 None。`_is_shutting_down` 時は後始末後に return | `check_finished(info)` → 設定 `behavior.update_check_last` を更新して保存（startup_prompts.py:157-158）、必要なら `_show_update_prompt` |

補足（タギング系の後始末の要点）:

- `_cleanup_tagger_thread` は待機中に対象スレッドが差し替わった場合、その新しい実行に触らずに引き下がる（worker_host.py:250-254、REQ-2.6/R35-1 の記録）。所有権を移す場合、この「待機中に差し替わる」前提は引継ぎ条件になる。
- 終了しなかったスレッドの参照をモジュール変数に退避する設計（worker_host.py:21-35、`_detached_threads`）は、MainWindow の属性に置くとウィンドウ破棄時に参照が消えて稼働中 QThread が破棄されるため意図的に外にある。所有権移譲でこの置き場をインスタンス属性へ戻すと逆戻りになる。

## 2. タイマー類

| タイマー | 生成 | 間隔・形 | 触る状態 |
|---|---|---|---|
| `_caption_save_timer` | main_window.py:364-367（初期化時、親 = self） | singleShot、`CAPTION_AUTOSAVE_DELAY_MS`。`caption_text_edit.textChanged` で start、timeout で `_save_current_caption` | 保存時に `_caption_loaded_text` を更新、Undo スタックへ push（main_window.py:1003-1047 付近）。画像切替・終了時にも flush される（main_window.py:714/979/1112/1221、closeEvent:1382） |
| `_resize_timer` | main_window.py:359-361 | singleShot 100ms。`resizeEvent` で start（main_window.py:1642）、timeout で `_handle_resize_debounced` | `_original_image_pixmap` からフィットし直すだけ（状態の書換えは `_displayed_image_path` の再判定のみ） |
| `loading_timer` | main_window.py:903-905（`reload_tags_only` が遅延生成） | 周期 100ms（`start(100)`、main_window.py:908）。timeout で `_animate_loading_label` | `loading_state` を回し `loading_label` の点滅だけ。停止は tag_panel._update_bulk_tag_buttons（tag_panel.py:167-168） |
| `_config_save_timer`（65属性の外） | settings_binding.py:92（衛星が mw へ動的生成、親 = mw） | singleShot 400ms。スライダー操作で再 start、timeout で `save_current_config` | `settings` の内容を config.ini へ書く。属性自体は衛星が持つのが自然な形だが、現状は mw 属性として生える |
| タグマップ再読み込み | タイマーは存在しない | `_refresh_shared_tag_translation_map` が stamp を見て必要時に同期再読込する形（未確認: 呼び出し契機の全件） | `tag_translation_map` と stamp 4件（`_tag_map_stamp`、`_tag_map_retry_stamp`、`_tag_map_abandoned_stamp`、`_tag_map_abandoned_at`） |
| GridView 側タイマー | grid_view_widget.py:149（キャプション保存）、:690（検索 debounce） | MainWindow の状態には触らない（独自に保持） | なし（01 の母集団外。ただし GridView はキャプションの第二の書込み口であり、§3 のキャプション塊の境界に関わる） |
| 遅延表示の単発 | startup_prompts.py:196 の `QTimer.singleShot(1000, ...)` | モーダルが開いている間、更新ダイアログ表示を1秒間隔で再試行 | 状態は持たず、`_show_update_prompt` の再呼出しのみ |

## 3. ダイアログ

| ダイアログ | 保持方法 | 表示中に書き戻す状態 |
|---|---|---|
| VLM 設定（`_vlm_settings_dialog`） | 単一参照を保持（main_window.py:1145-1150）。再表示時は raise_、終了で `setattr(self, "_vlm_settings_dialog", None)` | 設定オブジェクト（`self.settings` の参照を渡す）を直接書き換える形。保存の確定タイミングはダイアログ側（未確認） |
| カテゴリ設定（`_category_settings_dialog`） | settings_binding.py:141 で生成し mw 参照へ保持。既表示なら raise_ | `reload_from_settings`（settings_binding.py:138-139）で settings から読み直す。確定時の書込みはダイアログ側 |
| 画像ビューア（`_image_viewer_dialog`） | main_window.py:2340-2350。単一インスタンスを使い回し、`show_image(_original_image_pixmap, ...)` | 次/前画像要求シグナル → `navigate_image_list`。ダイアログ自体が MW 状態を書く経路はない |
| GPU 進捗（`_gpu_dl_progress`） | startup_prompts.py:243-254。`WA_DeleteOnClose` + `destroyed` で参照を None へ戻す（同期通知が唯一の安全な片付け） | 閉じる操作（キャンセル）→ `_cancel_gpu_runtime_download` → `worker.stop()`。表示中はワーカー進捗の写しだけ |
| モーダル確認系（上書き確認、GPU 導入提案、更新提示） | 保持参照なし。`QMessageBox.exec()` の同期実行、または `ask_existing_file_decision`（BlockingQueuedConnection、§5） | 決定結果が `_session_mode_override`（「常に〜」選択時）と settings（GPU 提案の dismiss、更新スキップ版）へ書かれる |

## 4. 起動順序と終了処理

起動順序（要点）:

1. `__init__`: `_startup_settings` → `_initialize_settings_and_locale`（settings / locale_manager / `_config_load_broken` / `_is_dark_theme` / `_log_color_map`、main_window.py:280-310）→ `_initialize_state`（65属性の大半と衛星5インスタンス生成、main_window.py:312-421）→ `ui.setup_ui(self)`（ウィジェット42件を張る）→ ショートカットとコンボ結線 → `QTimer.singleShot(0, initial_load)`（main_window.py:277）。単発タイマーで1ターン空けることで、表示前に重い初期化が走るのを避けている。
2. `initial_load`（main_window.py:442-468）: 翻訳マップ読込（stamp を読込前に取る）→ `reload_image_list(create_missing=False)` → `reload_tags_only` → Undo ボタン更新 → `on_model_changed`（モデル適用）→ GPU 提案 → 更新チェック開始。更新チェックの開始が GPU 提案の回答後に直列化されていることがコメントで明示されている（main_window.py:463-467）。

終了処理（closeEvent、main_window.py:1373-1448):

1. `_is_shutting_down = True`（以後、ワーカー側ブリッジは即 SKIP、完了ハンドラの多くは早期 return）
2. 未保存キャプションの flush（`_save_current_caption`）→ GridView の保留編集 flush → `save_current_config`
3. 全系統（download / GPU DL / update check / tagger / bulk / tag loader）の `stop()` + `quit()` を一斉に要求
4. `processEvents` を挟む待機 `_wait_for_tagger_thread_stop`（5秒/系統）で終了待ち。終わらなければ `detach_running_thread` で参照を手放すだけ（`terminate()` なし）
5. 退避済みスレッドを `wait_for_detached_threads(5000)` で待つ。終わらなくても参照はモジュール変数が持ち続けるためプロセス終了まで破棄されない

未保存キャプションについては、自動保存 debounce の取りこぼしを closeEvent の flush で塞ぐ形になっている（main_window.py:1379-1382 のコメントと実装が一致）。

## 5. ワーカースレッドから GUI 状態への接触

**直接のウィジェット操作は見つからなかった。** ワーカー側（workers.py / vlm_worker.py / batch_runner.py / update_checker.py / gpu_runtime.py）は MainWindow を import せず、結果はすべてシグナルで返す（grep で `MainWindow` / `QWidget` / `QMessageBox` の言及はコメントのみ）。

ただし正確には次の2系統の接触がある:

| 接触 | 場所 | 重大度 | 内容 |
|---|---|---|---|
| 上書き決定ブリッジ（同期クロススレッド呼出し） | main_window.py:2421-2457 `_make_decision_requester`、workers.py:937/1058、vlm_worker.py:549 | 中 | ワーカースレッドが GUI スレッドの `ask_existing_file_decision` を `BlockingQueuedConnection` で同期呼び出しする。呼び出し側は GUI イベントループが回ることを前提にブロックする。終了処理中は invoke 自体を避ける分岐がある（`_is_shutting_down` 時は即 SKIP）。この「待機」と「ダイアログでブロック」が両立できるのは、`processEvents` を挟む待機（§1）と組み合わせているためで、所有権移譲時に切り離すとデッドロックの窓が開く |
| ブリッジ内の属性読み取り | main_window.py:2430-2435 | 低（意図的・明記あり） | ワーカースレッドから `_is_shutting_down` と `_session_mode_override` を直接読む。コード内コメントに「GIL-atomic な単一参照の読み取り」と明記され、単一参照の置換えだけを前提にする設計。参照を複合状態（例: 決定用オブジェクト）へ変えると前提が崩れる |
| `stop()` のクロススレッド呼び出し | closeEvent（main_window.py:1408 付近）、worker_host.py:225-232 | 低（既存の前提） | GUI スレッドからワーカーの `stop()` を呼ぶ。実体は `threading.Event.set()` のみでスレッドセーフとコメントされている |

「直接触っている疑い」のある箇所として未確認なもの: `_run_vlm_single_test` 経路（main_window.py:1173 付近）のワーカー生成と後始末の詳細は、この文書では読み切っていない。タギング系と同一の形（シグナル戻り）であることは名前と生成箇所から推測できるが、実測ではない。

## 6. スレッド境界のまとめ

- GUI スレッドが全属性の書込みの起点であり、衛星メソッドも GUI スロット経由で呼ばれる（衛星はスレッドを持たない。`_detached_threads` の保持だけが寿命を持つ例外）。
- ワーカー → GUI はシグナル、GUI → ワーカーは `stop()`（Event）と単一参照の属性読み取り（ブリッジ）の2形だけ。
- `settings` は開始時に deepcopy して渡す（worker_host.py:158）ため、実行中に GUI が設定を変えても走行中バッチへ混入しない。この snapshot が所有権移譲時の境界の実物であり、「walk 中の設定」がどこにあるかを示す手掛かりになる。
