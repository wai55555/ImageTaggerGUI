# ImageTaggerGUI（原名 PixAI Tagger ONNX GUI）
此應用程式是一個GUI工具，用於為本地的大量圖像自動產生快速準確的標籤和描述文字。透過直觀的操作，它極大地簡化了資料集的組織和管理。除了多種本地標籤和描述模型外，還支援 Gemini、OpenAI、Claude、Groq、本地 VLM 以及其他相容服務。

|![](https://raw.githubusercontent.com/wai55555/ImageTaggerGUI/refs/heads/main/sample/main_window_01.webp)|![](https://raw.githubusercontent.com/wai55555/ImageTaggerGUI/refs/heads/main/sample/main_window_02.webp)|
|:-:|:-:|

![](https://raw.githubusercontent.com/wai55555/ImageTaggerGUI/refs/heads/main/sample/gridview_01.webp)

## 概述 (Overview)

**ImageTaggerGUI** 使用多種本地模型（包括 [PixAI](https://pixai.art/) 的 [PixAI Tagger v0.9](https://huggingface.co/deepghs/pixai-tagger-v0.9-onnx) 與 [v1.0](https://huggingface.co/nocturna/pixai-tagger-v1.0-onnx) ONNX 版本）以及可選的網路 VLM，為圖像產生標籤和描述文字。

本專案最初是 PixAI Tagger 的 GUI（原名 PixAI Tagger ONNX GUI），現已支援多種本地模型和網路 VLM。

PixAI Tagger v0.9 支援 13,461 個標籤，v1.0 支援 30,877 個標籤。在一次相同環境下處理 20 張圖片的比較中，v1.0 的處理時間約為 v0.9 的 2.3 倍；實際速度取決於硬體與 CPU/GPU 使用情況。v1.0 的標籤現已提供八種語言的翻譯。若某語言沒有 v1.0 翻譯，則保留已有的 v0.9 翻譯，否則顯示英文標籤。所有模型共用同一翻譯映射。

它具有自動圖像標註、標籤瀏覽、單獨編輯以及強大的批量編輯功能（添加/刪除特定標籤）。

## 安裝與使用 (Installation & Usage)

1.  從發布頁面下載最新的 `ImageTaggerGUI-vX.X.X.zip`。
2.  將 zip 文件解壓縮到您喜歡的位置。
3.  運行其中的 `ImageTaggerGUI.exe`。
4.  如果您從 v1.7.0 或更早版本更新：將檔案解壓縮到同一資料夾即可，`config.ini`、模型、GPU 元件和已儲存的 API 金鑰都會保留。舊的 `pixai_tagger_gui.exe` 可以刪除。

### 手動放置的模型 (Manually placed models)
在 `model_config.json` 中標記為 `manual_download` 的模型不會由應用程式自動下載。在這些模型所需的全部檔案放置到 `ImageTaggerGUI.exe` 同級的 `models/<模型資料夾>/` 之前，它們會刻意隱藏，不出現在模型下拉列表中；放置完成後請重新啟動應用程式。目前的範例：
- OppaiOracle X1.1：將 `model.onnx` 和 `selected_tags.csv` 放入 `models/oppaioracle_x1_1/`。
- Mexes PixAI Tagger v1.0 FP16 dynamic batch：將 `model_fp16.onnx` 和 `config.json` 放入 `models/pixai-tagger-v1.0-mexes-fp16/`。
- cl_tagger v2 01a：將其清單中的檔案放入 `models/cl_tagger_v2_01a/`。

這是刻意設計：避免未下載完整或手動分發的模型出現在列表中，從而每次執行都失敗。

### 新增自己的模型 (Adding your own model)

即使是沒有隨應用程式捆綁的 tagger 模型，也無需修改程式碼或重新建置即可新增。在 `ImageTaggerGUI.exe` 同級的 `models/` 下直接建立資料夾，放入 `model_config.json` 和模型檔案後重新啟動應用程式，模型就會出現在模型下拉列表中（位於內建顯示順序清單之後，與其他未註冊模型一起依 `model_id` 排序）。

```
models/<資料夾名稱>/
    model_config.json
    model.onnx          （或在 network.files 中宣告的單一 .onnx 檔案名稱）
    selected_tags.csv   （或由 tags_csv.file_name 指定的標籤檔案）
```

撰寫設定最可靠的方法是複製相似的內建模型中的 `models/<現有模型>/model_config.json` 並修改。主要欄位：

- `model_id`：唯一識別碼（省略時使用資料夾名稱；`pixai-tagger-v0.9` 為保留值，不能使用）
- `model_name`：顯示在下拉列表中的名稱
- `network.files`：所需檔案名稱及其下載 URL。自動下載只接受 Hugging Face 上的 https URL（`huggingface.co` / `*.hf.co`）。如果檔案來自其他來源或您已有檔案，請設定 `manual_download: true` 並手動放置檔案（處理方式與上一節「手動放置的模型」相同：在所需檔案全部就位之前，模型不會顯示）
- `inference`：預處理與後處理宣告——輸入尺寸、版面（`nchw`/`nhwc`）、通道順序、正規化、輸出名稱、啟用函式（`sigmoid`/`none`）等
- `tags_csv.format`：標籤檔案格式。支援 `pixai6col`、`simple3col`、`wd4col`、`idx_json`、`pixai_v1_config`、`camie_metadata_json`
- `ui.categories` 和 `ui.default_thresholds`：模型輸出的類別（`general` / `character` / `copyright` / `style` / `artist` / `meta` / `rating` / `model` / `quality` / `year`）及其建議閾值。未在此列出的類別中的標籤不會被輸出

若模型的預處理、輸出形式或標籤檔案格式無法透過這些宣告表達，則無法新增（需要引擎端支援）。完整欄位說明與限制請參閱 [tagger_engine README](https://github.com/wai55555/tagger_engine#adding-a-tagger-model)。

如果新增的模型沒有出現在下拉列表中，請檢查資料夾是否直接位於 `models/` 下、`model_config.json` 檔案名稱是否正確且為合法 JSON（UTF-8，無 BOM）、`model_id` 是否與現有模型重複，以及對於 `manual_download` 模型，所需檔案是否全部存在。略過設定的原因僅在啟用除錯日誌時才會記錄到 `debug_log.txt` 中。如需查看，請在 `config.ini` 的 `[Debug]` 下設定 `debug_log = True`，重新啟動應用程式後查看 `debug_log.txt`。您自行新增的資料夾在將更新解壓縮覆蓋到同一資料夾時會被保留。

## 如何使用 (How to Use)
雙擊圖像並使用滾輪或拖動來移動它。可以進行直觀的操作。
在顯示 3x3 時，雙擊、滾輪和拖動也有效。Ctrl+滾輪可以前後移動圖像。

1.  **指定資料夾**: 點擊 `瀏覽` 按鈕或拖放圖像資料夾來載入目標圖像組。
2.  **準備模型 (僅限首次)**: 如果顯示 `開始下載` 而不是 `TAG` 按鈕，請點擊它以下載模型。
3.  **執行標註**: 按下 `TAG` 按鈕開始對資料夾中的所有圖像進行標註處理。如果找到現有的 `.txt` 文件，將出現對話框確認是否覆蓋。
4.  **檢查和編輯結果**:
    -   從左側列表中選擇圖像，在中心顯示圖像，右側顯示其標籤。在標籤輸入欄位中，您可以使用 Ctrl+上下鍵前後導航圖像。
    -   透過點擊右側的標籤按鈕刪除不需要的標籤。
    -   底部 `批量標籤` 部分允許在整個資料夾中添加/刪除標籤。

## 主要功能 (Features)

### 1. 直觀舒適的使用者介面
-   **拖放支援**: 圖像資料夾、單個圖像文件，甚至包含標籤的 `.txt` 文件都可以透過直接拖放到視窗中立即載入。
-   **輕量級圖像檢視器**:
    -   只需從列表中選擇圖像即可輕鬆操作。
    -   雙擊圖像可顯示可自由調整大小和移動的放大視窗。
    -   使用滑鼠滾輪或鍵盤（箭頭鍵、WASD 等）快速切換圖像進行查看。

### 2. 強大的自動標註
-   **ONNX Runtime**：支援 CPU 推論。處理速度取決於所選模型與硬體。
-   **自動模型下載**: 只需點擊一個按鈕，即可從設定的來源下載所選模型及其必要的中繼資料。無需繁瑣的手動設定。
-   **GPU 加速（NVIDIA，可選）**: 如果偵測到 NVIDIA GPU，只需在啟動提示中一次性下載 GPU 元件（約 2GB），下載完成後重新啟動應用程式，即可讓標註器在 CUDA 上運行（RTX 4070 實測約快 28 倍）。不下載，或在非 NVIDIA 裝置上，應用程式仍會像以前一樣在 CPU 上正常運作。由於使用量化模型，圖像描述（Florence-2）一律在 CPU 上運行。可透過 `config.ini` 中的 `[Behavior] onnx_device`（`auto` / `cpu` / `cuda`）切換。

### 3. 靈活高級的標籤編輯
-   **單獨編輯**:
    -   圖像的現有標籤以按鈕形式顯示。只需點擊按鈕即可刪除不需要的標籤。
    -   可以輕鬆添加新標籤（允許使用逗號分隔的多個標籤）。
-   **強大的批量編輯**:
    -   聚合資料夾中所有 `.txt` 文件中的標籤，並按頻率順序顯示。
    -   只需點擊一個按鈕，即可**從所有文件中批量刪除特定標籤**。
    -   還可以**將指定標籤批量添加到所有文件的開頭或結尾**。
-   **網格編輯檢視**:
    -   從 `3x3` 按鈕切換到網格檢視。同時查看多張圖像，確認和編輯標籤。

### 4. 詳細自定義
-   **標籤生成調整**: 可針對模型支援的各個類別直觀調整標籤生成**閾值**和**最大標籤數**。
-   **自動設定保存**: 視窗大小和所有設定在應用程式退出時自動保存到 `config.ini`。下次在相同的環境中繼續工作。
-   **多語言支援**: 支援英語、日語、法語、德語、西班牙語、俄語、簡體中文、繁體中文和韓語。使用者介面會根據作業系統語言設定自動切換。
-   **新版本通知**: 啟動時檢查是否有新版本，如有則顯示下載頁面連結（僅通知，不會自動下載或自我更新）。可透過`config.ini`中的`[Behavior] update_check = dismissed`停用。

### 5. VLM 圖像描述（可選）
![](https://raw.githubusercontent.com/wai55555/ImageTaggerGUI/refs/heads/main/sample/vlm_setting_01.webp)

-   **透過網路 VLM 產生自然語言描述**: 啟用模型選擇框旁的「使用 VLM 連線」後，將使用視覺語言模型為每張圖像產生詳細的英文描述。預設關閉，不會影響本地標籤功能。
-   **內建服務與同模型故障轉移**: 支援 Gemini API、OpenRouter、Cloudflare、Groq、NVIDIA NIM、Hugging Face、Vercel AI Gateway、OpenAI、Anthropic 和 xAI Grok。服務拒絕請求或受到速率限制時，只會嘗試提供*同一模型*的下一條連線，不會在未告知的情況下切換到其他模型。
-   **自訂連線**: 可以新增任何相容 OpenAI API 的端點，包括 Ollama、LM Studio、llama.cpp 和 vLLM 等本地伺服器。
-   **API 金鑰不會寫入 `config.ini`**: 金鑰會透過真實請求進行檢查，並儲存到作業系統金鑰圈，或從 `.env` 檔案／環境變數讀取。
-   **僅使用您選擇的連線**: 只會依序嘗試已啟用並完成驗證的連線。API 費用、免費額度和速率限制以各服務商的條款為準；本應用程式不會將任何連線判定為免費。可調整詳細程度、句數、角色名稱和 Markdown，並可將產生內容加入現有 `.txt` 的前面、後面或直接覆寫。

## ~~計畫中 (Planned)~~
-   ~~GPU 支援（onnxruntime-directml，面向 AMD/Intel 等通用 GPU）~~
    → 改為透過 `onnxruntime-gpu`（CUDA）為 NVIDIA 實作（見上文「GPU 加速」）。DirectML 與 CUDA 互斥，若要同時支援兩者需要獨立建置，故暫不實作。
-   ~~批次處理加速~~
    → ONNX Runtime 每次呼叫的開銷抵銷了批次處理帶來的效益，因此未採用。

## 授權 (License)

本專案根據 **LGPLv3** 和 **Apache License 2.0** 授權發布。

## 致謝 (Acknowledgements)

- 此工具利用了 [PixAI](https://pixai.art/) 訓練的優秀標註模型。如果沒有 Pixai Tagger 的公開發布，此應用程式將無法誕生。衷心感謝。本專案最初是 PixAI Tagger 的 GUI（PixAI Tagger ONNX GUI）。隨著支援的模型增多，改名為 ImageTaggerGUI，但 PixAI Tagger 始終是這一切的起點。
- PixAI Tagger v0.9 的 ONNX 模型由 [deepghs](https://huggingface.co/deepghs/pixai-tagger-v0.9-onnx) 發布，v1.0 的 ONNX 轉換版由 [nocturna](https://huggingface.co/nocturna/pixai-tagger-v1.0-onnx) 發布。感謝兩位作者。
- 同樣感謝公開了其他已支援模型及其 ONNX 版本的作者們 — [SmilingWolf](https://huggingface.co/SmilingWolf)（WD tagger 系列）、[Misaka41Z](https://huggingface.co/Misaka41Z/wd-eva02-tagger-2026-canary-onnx-v2)（wd-eva02 2026 Canary 的 ONNX）、[Camais03](https://huggingface.co/Camais03/camie-tagger-v2)（camie-tagger v2）、[cella110n](https://huggingface.co/cella110n/cl_tagger)（cl_tagger）、[KaraKaraWitch](https://huggingface.co/KaraKaraWitch/haruka-tagger)（Haruka Tagger）、[Grio43](https://huggingface.co/Grio43/OppaiOracle)（OppaiOracle），以及公開 Florence-2（Microsoft）ONNX 全套檔案的 [onnx-community](https://huggingface.co/onnx-community/Florence-2-base-ft)。各模型均遵循其上游授權條款。
