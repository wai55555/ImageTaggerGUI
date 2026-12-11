# 塊候補の評価・テスト不足・結論材料

基準ツリー: `main` 6fc6aff（`dev` 7829ba8 とツリー同一）。
件数の数え方は `raw/raw_data.json`（AST）参照。推測は「見込み」「未確認」と明記する。

## 1. 塊候補7件の評価

「境界」は衛星5ファイルからの読み取り・書き込み（AST）と、衛星が呼ぶ MainWindow メソッド（80件・37種、うち上位は `update_log` 15件 / `_is_processing` 6件 / `save_current_config` 6件）を対象に数えた。

### 候補1: フォルダ／画像リスト＋画像表示＋タグキャッシュ（従来の第一候補の再検証）

- 含まれる属性（11件）: `_all_tags`, `_current_page`, `_saved_bulk_page`, `_current_image_tags`, `_current_image_tag_page`, `_original_image_pixmap`, `_displayed_image_path`, `_loaded_input_dir`, `_tag_cache`, `tag_buttons`, `tag_buttons_for_image`
- コード範囲: `_initialize_state` の該当部分（main_window.py:331-343, 416）、`reload_image_list`（main_window.py:732-）、`_load_and_fit_image`（:910-）、`_clear_image_display`（:1209-）、`_reset_folder_state`、`reload_tags_only`（:880-908 付近）、TagPanel の表示メソッド群（tag_panel.py 全380行のうち大半）
- 境界（実測）: この11属性への衛星書込み4件・読取り18件。ただし実態は「フォルダ/画像の正本」は MW（`_loaded_input_dir` は MW のみが書き、衛星書込み0件）と「表示ページ・一覧の書換え」は TagPanel という二層になっている
- 所有者の形の提案: `FolderImageState`（フォルダ・画像選択・現在画像のタグ・pixmap・`_tag_cache`）を MW が持ち、TagPanel は表示専用のまま「読む」側に寄せる形。ページ状態（表示）は候補2と重なるため、候補1と候補2は同一スライスで扱うのが安全
- 消える `self.mw` 参照の見込み: tag_panel.py の95行のうち、状態読み取り分（概ね2〜3割、未確認の推測）。書込み4件は「ページのクランプと復元」であり、所有者メソッド `clamp_page()` 等に寄せれば消える
- 新たに必要な結線: 画像選択シグナル（`image_list.currentItemChanged`）→ 所有者への通知、TagLoader 完了 → 一覧差替えの通知。現状は MW メソッド直接呼び出しなので、結線は「所有者メソッドを MW が呼ぶ」形のまま維持できる
- リスク: 低〜中。スレッド境界はシグナル1本（TagLoader）だけ。ライフサイクルはフォルダ単位で単純。テスト参照34件（`. <attr>` の出現、raw 集計）はうち `_tag_cache` 11件・`_current_image_tags` 5件が大半で、スタブオブジェクトへの代入が含まれるため実害は小さい
- **再検証の結論: 第一候補として妥当。** ただし「切り出す」よりも「正本を MW に一本化し、TagPanel の書込み（ページ・一覧）を所有者メソッドへ寄せる」方が先に効く。11属性中4件しか衛星から書かれておらず、残りは既に MW 所有のため、移譲の実利は小さい（§3 の比較で扱う）

### 候補2: タグパネル表示（ページング、翻訳表示、タグボタン）

- 含まれる属性（12件）: 候補1と重なる `_current_page`, `_current_image_tag_page`, `_all_tags`, `_current_image_tags`, `tag_buttons`, `tag_buttons_for_image` に `_tag_display_language`, `tag_translation_map`, `_tag_button_min_width`, `_tag_button_min_height`, `loading_timer`, `loading_state`
- コード範囲: tag_panel.py 380行ほぼ全体（`display_current_tag_page`, `_display_image_tag_page`, ページ送り、ホバー・ハイライト）
- 境界（実測）: 衛星書込み4件・読取り29件（この候補が衛星で最も厚い読み取り側）。翻訳マップは MW が生成し TagPanel は読むだけ。表示言語 `_tag_display_language` の書込みも衛星側にある（tag_panel.py:130、ウィジェット逆読み込みつき）
- 所有者の形: TagPanel 自身が表示状態（ページ・ボタン列・ハイライト）を持つ形は既に半分実現済み（ハイライトは自前状態3件、01 §「衛星側の自前状態」）。残るのはページ番号と一覧の正本
- 消える見込み: `self.mw` 95行のうち表示読取りの大半。ただし `update_log` 呼び出し（tag_panel 全体で複数件）と `_is_processing` 判定は残る
- リスク: 中。表示結果は実機確認が要る部分が多く、自動テスト（オフスクリーン）では見た目を固定できない。`_tag_display_language` のウィジェット逆読み込み（`language_combo.currentText()`）は、移譲時に「表示言語は誰が正本か」を決める必要がある唯一の箇所

### 候補3: キャプション編集・保存（「触らない方がいい」判断の再検証）

- 含まれる属性（4件）: `_caption_loaded_text`, `_current_caption_image_path`, `_caption_save_timer`, `undo_manager`
- コード範囲: main_window.py:705-715（textChanged 結線）、:994-1050（保存本体）、:1198-1224（ロード/クリア）、closeEvent の flush。Undo の push/pop は保存・一括完了の各所
- 境界（実測）: 衛星書込み0件、読取り2件（undo_manager のみ）。**衛星はこの塊にほぼ触っていない**（2件は TagPanel からの Undo ボタン状態確認）
- 所有者の形: 現状でも実質 MW 所有で衛星依存がない。切り出すなら `CaptionEditor` がタイマー・dirty 判定・保存先パスを持つ形になる
- 消える `self.mw` 参照の見込み: ほぼゼロ（触っていないため）
- リスク: 高。理由は従来判断どおりで、実測でも裏付けられた: (a) 保存は Undo スタック push と一体（`_save_current_caption` が両方を触る）、(b) 処理中ロック（`_set_main_controls_enabled` が flush を兼ねる、worker_host.py:323 のコメント）と消費の順序が結線している、(c) GridView 側にも第二の保存口がある（grid_view_widget.py:149 の独自タイマーと flush、closeEvent から両方 flush される、02 §3）。境界が MW＋GridView の2面に開いており、1回の移譲では閉じない
- **再検証の結論: 「触らない方がいい」は妥当。** ただし理由は複雑さそのものより「衛星依存がゼロで、移譲しても得るものがない」こと。切り出すなら Undo と GridView の2面を同時に扱う別課題として扱うべきで、状態所有権の棚卸しの範囲外

### 候補4: 処理制御（開始・停止・進捗・コントロール有効化）

- 含まれる属性（実測で絞った6件）: `_is_downloading`, `_is_bulk_deleting`, `_is_shutting_down`, `_controls_enabled`, `_progress_last_shown_at`, `_session_mode_override`（実行ボタン等のウィジェットは42件の結線用参照側）
- コード範囲: `_is_processing`（main_window.py:1264-1272）、`_set_main_controls_enabled`、`_update_ui_for_processing`（:1274-）、`_update_undo_redo_buttons`。衛星側は WorkerHost の各 `_start_*` がフラグを立てる
- 境界（実測）: 衛星書込み4件・読取り5件（`_is_shutting_down` の読取り3件を含む）。衛星からの呼出しでは `_is_processing` 6件がこの塊の判定を借りる形
- 所有者の形: `ProcessingGate`（ロック判定の正本＋有効化の適用）が `_is_processing` の実体を持つ形。ただし「ウィジェットを無効化する」処理は42件の結線用参照への依存が残るため、判定と適用で所有者を分ける必要がある
- 消える見込み: 衛星書込み4件（フラグを立てる側）と `_is_processing` の借用6件。ただし判定の借用は「ロックの正本が1箇所」という設計意図そのものであり、移譲しても借用は所有者への借用に形を変えるだけで消えにくい
- リスク: 高。ロックはファイル書込みの安全性に直結する（02 §5 のブリッジと同一平面）。`_session_mode_override` はワーカーから直接読まれる単一参照であり、複合状態化すると前提が崩れる。テスト参照は `_is_bulk_deleting` 18件（代入17件を含む）が突出し、ロックの単体テストがこの属性を直接立てる形に依存している
- 結論: 判定の正本は既に `_is_processing` に一本化されており、移譲の実利は「フラグ書込み4件の移設」程度。回帰リスクに対して得るものが見合わないため**第一候補にはしない**

### 候補5: 設定の読み書きと結線

- 含まれる属性（6件）: `settings`, `_sliders`, `_suppress_slider_touch`, `_suppress_slider_save`, `_config_load_broken`, `_startup_settings`
- コード範囲: `_initialize_settings_and_locale`（main_window.py:280-310）、settings_binding.py 159行全体、`save_current_config`（debounce 400ms）、スライダー結線（settings_binding.py:44-87）
- 境界（実測）: 衛星書込み4件（抑止フラグ2件をそれぞれ2回立てる/戻す形）。別に65属性の外の `_config_save_timer` 生成が settings_binding.py:92 に1件あり、ネスト書込み1件（settings_binding.py:40）がある。読取りは settings が23件、最大級。衛星からの呼出し `save_current_config` 6件、`_sync_settings_sliders` 3件
- 所有者の形: SettingsBinding が settings の所有者になる形が自然だが、現状 settings は MW が生成し、ModelModeController・WorkerHost（snapshot 用）・各ダイアログが同じオブジェクトを直接読む。所有者を移すと「同じ settings オブジェクトを共有する」結線が全面に残り、消える参照は少ない
- 消える見込み: `_sliders` の読取り3件と抑止フラグの書込み4件など小規模。`settings` 自体への23件の読取りは共有の形が変わるだけで消えない
- リスク: 中〜高。テスト参照89件（`settings` 84件）が最大で、テストの前提（設定オブジェクトを直接差し替える形）に触れる。`_config_save_timer` の動的生成はこの塊の典型的な借用形であり、先に「タイマーは SettingsBinding が持つ」形へ寄せるだけで1件解消できる（低リスクの先行スライス候補、§4）
- 結論: **部分的に先行可能**（タイマーと抑止フラグの所有）。settings 本体の移譲は全衛星が触るため最終盤か、見送り

### 候補6: モデル選択・モード切替

- 含まれる属性（2件）: `_model_mode`, `_last_text_ui`
- コード範囲: model_mode_controller.py 215行、MW 側は `on_model_changed` への委譲と `_rebalance_right_splitter`（`_last_text_ui` の比較）
- 境界（実測）: 衛星側に書込み0件（5衛星で唯一 MW 属性を書かない）。`self.mw` を含む行も9行と最小。呼出しは `save_current_config` 等の借用が主
- 所有者の形: 既に分離済み。状態の実体は `settings.model` とスライダー値にあり、ModelModeController は「切替時の副作用」だけを持つ
- 消える見込み: ほぼなし（借りていないため）
- リスク: 低だが、得るものも最小。`_last_text_ui` は分割器配分の差分基準であり、表示状態として MW に残るのが自然
- 結論: **候補から外す。** 実測で「既に分離済み」を確認したに留まる

### 候補7: 起動プロンプトと更新・GPU セットアップ案内

- 含まれる属性（7件）: `_startup`, `_is_shutting_down`, `_update_check_thread`, `_update_check_worker`, `_gpu_dl_thread`, `_gpu_dl_worker`, `_gpu_dl_progress`
- コード範囲: startup_prompts.py 324行ほぼ全体。MW 側は起動時の2呼び出し（main_window.py:666-670 の委譲）と closeEvent の一括停止だけ
- 境界（実測）: 衛星書込み11件（全衛星で最大）と読取り46件。ただし書込みの大半は「この衛星が生成したスレッド参照を MW 属性へ置く」形であり、所有者の中身は既に衛星側にある
- 所有者の形: StartupPrompts がスレッド参照を自前で持つ形（TagPanel のハイライトと同じく、既に自前状態を持てる衛星側の形）。MW 属性への退避は「closeEvent が全系統を列挙して止める」ための結線
- 消える見込み: 書込み11件は消えるが、closeEvent が全系統を止める必要（main_window.py:1386-1393 の列挙）は残るため「衛星に stop_all を委ねる」結線が新たに要る。純減は呼び出し側の形の交換
- リスク: 中。`_gpu_dl_progress` の `destroyed` → None の同期片付け（startup_prompts.py:249-254 のコメント）は所有者が変わってもそのまま維持できる。`_is_shutting_down` の読取り3件は終了時の早期 return の要であり、衛星が自前の終了フラグを持つ形にすると closeEvent との同期が新たな結線になる
- 結論: 候補として成立するが、実利は「書込み11件の移設」に対して「終了時の一括停止の結線の作り直し」が付いてくる。候補1より優先度は下

### 外した候補と追加候補

- 候補6（モデル選択）は実測で分離済みのため外した（上記）。
- 単一の巨大な `AppState` へ全属性を移す案は、65属性のうち処理制御が23件と最大を占め、スレッド参照・ロック・終了フラグが混ざるため、God Class の置換えになる。実測では衛星依存の厚い塊（候補2）と薄い塊（候補3・6）が混在しており、一括移譲は薄い塊にまで厚い結線を強いる。採用しない（理由はこの混在の実測による）。
- 追加候補として実測で浮かんだもの: **候補5の部分スライス**（`_config_save_timer` と抑止フラグ2件の所有を SettingsBinding へ寄せる）。書込み・借用の形が最も小さく、65属性の外の動的生成1件を解消できるため、独立スライスとして §4 に入れる。

## 2. テストが固定している挙動と不足（塊ごと）

テスト側の依存の実測（`raw/raw_data.json` の tests 節）:

- 属性参照: 65属性への `. <属性>` 出現が合計286件、代入が109件（スタブオブジェクトへの代入を含む。数え方は正規表現による単純集計で、対象が実 MainWindow かスタブかは区別していない）
- モジュール属性差し替え: `setattr(main_window, "<名前>", ...)` 16件（`load_tag_translation_map` 3件、`atomic_write_text` 2件、`QThread` 1件等）。衛星の `_ui()` 遅延解決はこの差し替えを保つための形であり（worker_host.py:118-126 のコメント）、モジュール属性の名前がテスト前提になっている
- インスタンス属性差し替え: `setattr(mw/window, "<名前>", ...)` 24件（`_is_text_output_mode` 11件、`save_current_config` 3件等。11件の対象は65属性の外のメソッド差し替え）
- 属性参照ゼロの属性が23件（`_workers`, `_startup`, `_tag_panel`, `_settings_binding` 等の衛星インスタンスと、タイマー・stamp 類）。衛星インスタンス自体は tests/test_phase5_settings_integrity.py 等が間接に触るが、属性名としての参照はない

| 塊 | 現行テストが固定している挙動 | 移譲前に要る特性テスト | 自動／実機 |
|---|---|---|---|
| 候補1+2（フォルダ/画像/タグ表示） | `_tag_cache` 11件・`_current_image_tags` 5件の参照。タグ読み込み完了後のページ復元（`_saved_bulk_page` 経由）はテスト参照ゼロで固定されていない | ページのクランプと復元の往復（再読込でページが消えないこと）、表示言語切替で一覧と画像側の両方が追従すること | 自動可能（ページ計算は純粋）。ボタンの見た目は実機 |
| 候補3（キャプション） | `_caption_loaded_text` 9件・`_current_caption_image_path` 13件（代入9件）。保存と Undo の一体性は test_phase3_undo_integrity.py 等で固定 | なし（固定済み。本塊を触らない結論のため不要） | 自動で固定済み |
| 候補4（処理制御） | `_is_bulk_deleting` 18件（代入17件）: ロックの単体テストが属性を直接立てる前提。`_tagger_thread` 17件 | ロック判定表（系統×状態→可否）の特性表を属性名に依存しない形で書き直すこと。特に「対象スレッドが待機中に差し替わったら触らない」（worker_host.py:250-254）の固定 | 自動可能。ただしブリッジのデッドロックは実機確認が要る |
| 候補5（設定） | `settings` 84件（最大）。`_config_save_timer` の存在を前提にするテスト（test_phase5_settings_integrity.py:272） | debounce 400ms の合流（連続操作で保存が1回にまとまること）の特性テスト。現行はタイマー実在に依存している | 自動可能（オフスクリーン＋タイマー制御） |
| 候補7（起動プロンプト） | `_gpu_dl_progress` 9件、`_update_check_thread` 10件。ダイアログの `destroyed` 片付けはテストで固定されているか未確認 | 進捗ダイアログをユーザーが閉じた場合に参照が残らないことの固定（未確認のため要テスト追加） | 自動可能（really な close の再現は実機寄り） |

## 3. 3案比較

| 観点 | 案A 封じ込め維持＋増殖管理規律 | 案B 第一候補だけ切り出し | 案C 全体移譲 |
|---|---|---|---|
| 内容 | REQ-6.7/6.9 の封じ込めを維持し、衛星からの書込み39件と呼出し80件を「増えたら報告」の対象として管理する新規約を足す | 候補1+2 のみ所有権を移し、表示状態の正本を一本化する。候補5の部分スライス（タイマー所有）を先行 | 65属性を所有者オブジェクトへ全面移譲する |
| 得られるもの | 現行の安全性（detached 退避、ブリッジ、flush の順序）をそのまま保持。新規状態の置き場だけが規律化される | TagPanel の `self.mw` 95行のうち表示読取りの大半が所有者への参照に置き換わり、ページ状態の正本が1箇所になる。衛星書込み39件のうち表示系5件も解消 | `self.mw` 324行が最小化され、衛星が MW 型に依存しない形になる |
| 失うもの | 衛星が MW の具象型に依存する形は残る（現状の設計判断） | ページ状態の所有者が TagPanel と MW の二層から一層になる代わりに、候補1の結線（画像選択・TagLoader 通知）を新たに持つ | 処理制御・設定・終了フラグまで一括で触るため、02 §5 のブリッジ前提（単一参照読み取り）と closeEvent の一括停止の形を作り直す必要がある。単一 AppState 案は God Class 化する（§1） |
| 作業量の見込み | 小（文書規律のみ） | 中（1塊＋特性テスト数件） | 大（全スライス＋実機確認の全面） |
| 回帰リスク | 最小 | 低〜中（表示系のみ。ファイル書込みに触れない） | 高（ロック・保存・終了の全経路に触れる） |
| 実機確認の負担 | なし | 軽い（表示の目視） | 重い（処理中操作・終了時・保存の全パターン） |

## 4. 移譲する前提のスライス案（属性グループ単位、順序つき）

各スライスは独立に取り消し可能で、前のスライスが無くても次をmergeできる順に並べた（依存は結線の追加だけ）。

1. **S1 設定タイマーの所有**（候補5の部分）: `_config_save_timer` を SettingsBinding の自前状態にする。解消する借用は1件で影響範囲が最小。テスト前提（タイマー実在）の書き換えが併せて要る。
2. **S2 表示ページの正本一本化**（候補1+2）: `_current_page` のクランプ処理（tag_panel.py:176-178）を所有者メソッドへ寄せ、`_saved_bulk_page` の受け渡しをメソッド引数にする。書込み3件が消える。
3. **S3 ハイライト状態の初期化の明示**（候補2の残り）: TagPanel の自前状態3件に `__init__` 初期化を足し、`getattr` 防御2件を外す。所有権の移動ではなく、既存の移譲済み状態の形を揃える整頓。
4. **S4 起動プロンプトのスレッド参照の自前化**（候補7）: `_update_check_*` と `_gpu_dl_*` の参照を StartupPrompts が持ち、closeEvent には `stop_all()` 委譲だけを残す。書込み8件が消えるが終了時結線の作り直しを伴うため S2 の後。
5. **S5（保留）処理制御の判定の所有者化**（候補4）: `_is_processing` の実体を所有者へ寄せる。ただしテスト前提（属性を直接立てる形）の書き換えが先に要り、ブリッジ前提の確認も要るため最後に置く。

## 5. 未決事項（推奨案つきで分離）

| # | 未決事項 | 推奨案 | 選択肢 |
|---|---|---|---|
| U1 | 案A/B/C のどれを採るか | **案A（封じ込め維持）＋ S1 の先行**。実測では衛星書込み39件のうち21件がスレッド/ワーカー参照の生成・後始末であり、表示系（ページ・一覧・表示言語）は5件に過ぎない。全面移譲の実利に対して触る経路が広い | 案B（S2まで実施）、案C（全体移譲。S1〜S5 を順に実施する前提） |
| U2 | `_config_save_timer` の所有者を衛星へ移すか（S1） | 移す（借用の典型形を1件解消する最小スライス） | 現状維持（MW 属性のまま。テスト前提もそのまま） |
| U3 | 表示言語の正本（`_tag_display_language` と `language_combo.currentText()` の二重管理）をどちらに一本化するか | 所有者側に文字列として持ち、コンボは表示だけにする（ウィジェット逆読み込みの解消） | 現状維持（コンボが実質の正本。ただし移譲時に参照が増える） |
| U4 | `_last_text_ui` と分割器配分の所有（候補6） | MW に残す（依存が1件のみで移す実利がない） | ModelModeController へ寄せる（`_rebalance_right_splitter` ごと移設） |
| U5 | 候補3（キャプション）を別課題として切り出すか | 切り出さない。触るなら Undo と GridView の2面を同時に扱う別仕様にする | 仕様を別途起こしてから着手 |
| U6 | 増殖管理規律（案A採用時）の置き場所と確認方法 | 01 の属性表を正本とし、新規属性・衛星書込みの追加時は本表の差分をレビュー観点にする | 
