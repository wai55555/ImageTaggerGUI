# Release notes — v2.0.0

> GitHub リリース本文用の下書き。v1.9.0 以降の変更を「利用者に見える形」でまとめている。
> 正本は `docs/261127_plan-secondary-improvement.md`（各 Phase に実装記録・完了判定の根拠）。

---

## Release title

```
v2.0.0 — PixAI Tagger v1.0 tag translations & reliability overhaul / PixAI Tagger v1.0 のタグ翻訳と堅牢性の全面改修
```

---

以下コピペ用。GitHub上での表示に合わせて見出しレベルを調整しているため、見出しは変更しない。

## What's Changed / 主な変更

v2.0.0 is the release that adds PixAI Tagger v1.0 tag translations (the main feature),
together with the review loops' 129 UI/state/undo/data-safety findings and the remaining
review-loop phases. UI layout is unchanged. Tag output and config keys are unchanged,
except for the corrections listed below.

v2.0.0 は、PixAI Tagger v1.0 のタグ翻訳（主機能）と、レビューループで確定した UI・
状態管理・Undo・データ保護の指摘 129 件、レビューループ側の残フェーズを取り込んだ
リリースです。UI レイアウトは変更していません。タグ出力・設定キーは従来どおりで、
以下に挙げる修正のみ挙動が変わります。

---

### PixAI Tagger v1.0 tag translations / PixAI Tagger v1.0 のタグ翻訳
- PixAI Tagger v1.0's tags can now be read in the app's display languages (Japanese, French,
  German, Spanish, Russian, Simplified Chinese, Traditional Chinese and Korean).
- When v1.0 has no translation for a tag in a language, the app keeps an existing v0.9
  translation for that tag when one exists, and shows the English tag otherwise.
- The translation map is shared by all models: overlapping tags may therefore show a v1.0
  translation even when a v0.9 model is selected. Other v0.9 translations are unchanged.
- PixAI Tagger v1.0 is now the default model for new installs and for configurations that
  do not store a `model_id`. A saved `model_id` is not migrated. Pre-multi-model configs
  that only have `[Model] verified` keep their implicit v0.9 model.
- v1.0 translation files are validated before use: each language file is checked against
  the delivery manifest, and a damaged one falls back to English for that language only.
  A BOM or a deeply nested file no longer breaks the display, and the delivery is no
  longer re-read on every model switch or tagging batch.
- The v0.9 language CSVs keep their behaviour: a row count that does not match the English
  CSV drops only that language, while a CSV that cannot be read at all drops the v0.9
  translations as a whole; tags with no v1.0 translation then fall back to English.
  Replacing one of those CSVs while the app is running is now picked up.

- PixAI Tagger v1.0 のタグを、アプリの表示言語（日本語・フランス語・ドイツ語・スペイン語・
  ロシア語・簡体字中国語・繁体字中国語・韓国語）で読めるようにしました。
- v1.0 にその言語の翻訳が無いタグは、v0.9 の翻訳があればそれを残し、無ければ英語のタグを
  表示します。
- 翻訳マップは全モデル共有のため、v0.9 モデルを選んでいても重複するタグは v1.0 の翻訳で
  表示されることがあります。それ以外の v0.9 の翻訳表示は従来どおりです。
- 新規インストール時と、`model_id` が保存されていない設定では PixAI Tagger v1.0 が
  既定になります。保存済みの `model_id` は移行しません。マルチモデル以前の
  `[Model] verified` だけを持つ設定は、暗黙の v0.9 を維持します。
- v1.0 の翻訳ファイルは使用前に検証します。各言語ファイルは配信マニフェストと照合し、
  壊れている場合はその言語だけ英語表示にフォールバックします。BOM 付きや深いネストの
  ファイルでも表示が壊れず、モデル切替やタグ付け完了のたびに翻訳データ全体を読み直す
  こともなくなりました。
- v0.9 の言語別 CSV の挙動は従来のままです。英語 CSV と行数が合わない場合はその言語
  だけ英語表示になりますが、CSV 自体が読めない場合は v0.9 の翻訳全体が落ち、v1.0 にも
  訳がないタグだけ英語表示になります。起動中に CSV を差し替えた場合は反映されるように
  なりました。

---

### Data safety / データ保護
- Saving a caption or tag now stops when the existing `.txt` cannot be read, instead of
  overwriting it with empty content. The reason is written to the log.
- Broken `vlm_connections.json` / `vlm_profiles.json` are reported at startup and in the settings
  dialog; the file is copied to `<name>.broken-<timestamp>.bak` before it is saved.
- Unsaved edits are flushed on every transition (exit, image/folder/grid switch, resize, language
  switch, cell reuse) instead of being silently discarded.
- A folder taken from `config.ini` that no longer exists is no longer silently re-created.

- 既存の `.txt` が読めない場合、キャプション／タグの保存を中止するようにしました（空内容での
  上書きをやめ、理由をログに残します）。
- 壊れた `vlm_connections.json` / `vlm_profiles.json` は起動時と設定ダイアログで通知し、保存前に
  `<name>.broken-<timestamp>.bak` へ退避します。
- 未保存の編集は、終了・画像/フォルダ/グリッド切替・リサイズ・言語切替・セル再利用の各遷移で
  確実に保存します（黙って破棄しません）。
- `config.ini` に書かれた存在しないフォルダを、起動時に黙って作り直さないようにしました。

### Undo / Redo / Undo・Redo
- Undo results are now three-valued (full / partial / failed). Partial results are reported with the
  number of failed files; permanent failures no longer block the rest of the history.
- Bulk add undoes only the tags it actually added (pre-existing tags stay), bulk delete restores all
  occurrences, and the order you typed tags in is preserved.
- Switching folders clears the undo/redo history, so an undo can no longer rewrite a file from the
  previous folder.

- Undo の結果を「全成功／部分成功／全失敗」の 3 値にしました。部分成功は失敗件数を表示し、
  恒久的な失敗が履歴全体を止めないようにしました。
- 一括追加の Undo は実際に追加したタグだけを戻し（元からあるタグは残す）、一括削除は全ての
  出現位置を復元します。入力したタグの順序も保たれます。
- フォルダ切替で Undo/Redo 履歴を破棄し、前のフォルダのファイルを書き換えないようにしました。

### Settings & security / 設定と安全面
- Settings dialogs keep keys they do not display (`request_headers`, `request_body`, profile
  `family`/`base_model`/`aliases`, unset `image.max_long_edge`, …) and only apply changes after
  validation succeeds.
- `verify_tls=false` now asks for confirmation; `base_url` is validated; API keys are restored if
  the parent dialog is cancelled.
- Model downloads validate the manifest (safe relative paths, `https` + Hugging Face hosts) before
  writing anything, and only fetch pointer files when the URL form supports it.
- If the install folder is read-only, settings/logs/VLM JSON/`gpu_runtime/` fall back to
  `%LOCALAPPDATA%\ImageTaggerGUI` (reported in the log).

- 設定ダイアログは表示していないキーを保持し、検証が通ってから変更を適用します。
- `verify_tls=false` の保存に確認を追加し、`base_url` を検証します。親ダイアログをキャンセル
  した場合は API キーも元に戻します。
- モデル DL は書き込む前にマニフェストを検証し（安全な相対パス、`https` かつ Hugging Face の
  ホストのみ）、ポインター取得も対応する URL 形式のときだけ行います。
- インストール先が書き込み不可の場合は、設定・ログ・VLM JSON・`gpu_runtime/` を
  `%LOCALAPPDATA%\ImageTaggerGUI` へ退避します（ログに表示）。

### Stability & performance / 安定性と速度
- Every path that writes `.txt` files is locked while a batch runs (single tag add/delete, tag
  chips, grid cells, undo/redo, GPU toggle, folder switch, single-image VLM test).
- Thread shutdown no longer uses `QThread.terminate()`; slow threads are detached and waited for.
- Resizing and grid paging no longer re-decode images from disk; search and folder scanning are
  cheaper (measured: search −12%, resize −96%, page turn −51%, folder scan −39% on 20,000 images).
- The main window was split into four modules; behaviour and timing are unchanged.

- 一括処理中は `.txt` を書く全経路（単体タグ追加/削除、タグチップ、グリッドセル、Undo/Redo、
  GPU トグル、フォルダ切替、1 枚テスト）をロックします。
- スレッド終了で `QThread.terminate()` を使わなくなりました（間に合わない場合は切り離して待つ）。
- リサイズやグリッドのページ送りで画像を再デコードしなくなりました。検索とフォルダ走査も
  軽くなっています（2 万枚で検索 −12%、リサイズ −96%、ページ送り −51%、走査 −39%）。
- メインウィンドウを 4 モジュールへ分割しました（挙動・タイミングは不変）。

### Interaction / 操作
- `Ctrl+Z` / `Ctrl+Y` / `Ctrl+Shift+Z` now undo/redo from anywhere in the app; `Ctrl+↑↓` repeats
  while held; the mouse wheel no longer switches images over sliders, inputs or lists; Enter no
  longer triggers Save in form dialogs; the image viewer and overwrite dialogs are freed when closed.

- アプリ全体で `Ctrl+Z` / `Ctrl+Y` / `Ctrl+Shift+Z` が使えるようになりました。`Ctrl+↑↓` は
  長押しで連続移動し、スライダー・入力欄・一覧の上でのホイールは画像を切り替えません。
  フォームの Enter で保存されないようにし、ビューアと上書き確認ダイアログは閉じたら破棄します。

### Localization / 多言語
- Registered the 19 translation keys that were missing in all nine languages (log messages, startup
  messages, diagnostics labels). Log messages are HTML-escaped, and `%` in translations no longer
  breaks the display.

- 9 言語すべてで欠けていた翻訳キー 19 件（ログ・起動メッセージ・診断ラベル）を登録しました。
  ログは HTML エスケープし、翻訳内の `%` で表示が壊れないようにしました。

---

## Notes / 注意
- The release zip now includes `readme.md` and the localized `readme/` files next to the
  executable.
- UI layout is unchanged. Tag output and `config.ini` keys are unchanged except where this
  note lists a correction. Existing `config.ini` files are not migrated to the new default
  model; they use v1.0 only when no `model_id` is stored, except legacy verified-only
  configs which keep v0.9.
- `%LOCALAPPDATA%\ImageTaggerGUI` is used only when the install folder is not writable; nothing is
  migrated automatically. / 書き込み不可の環境でのみ使われ、自動移行はしません。
- CI now runs lint/type/tests on every push to `dev`/`main` and on pull requests.

- UI レイアウトは変更していません。本注意で挙げた修正を除き、タグ出力・`config.ini` の
  キーは従来どおりです。既存の `config.ini` を新しい既定モデルへ移行することはせず、
  `model_id` が保存されていない場合だけ v1.0 を使います（旧 `[Model] verified` のみの
  設定は v0.9 を維持）。
- リリースzipには `readme.md` と各言語の `readme/` を実行ファイルと同じ階層に同梱します。
- CI は `dev`/`main` への push と Pull Request で lint・型・テストを実行します。

**Full changelog**: https://github.com/wai55555/ImageTaggerGUI/compare/v1.9.0...v2.0.0
