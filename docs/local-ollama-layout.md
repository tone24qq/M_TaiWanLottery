# Windows 本機盤面辨識

首頁與 `/layout` 是同一個工作區。舊的開獎總覽移到 `/dashboard`，Bingo、歷史與統計路由沿用原有 API 和資料庫。盤面可使用 JPG 或 PNG、最多 8 MiB 和 1600 萬像素，列數、欄數各最多 100，且總格數最多 400。

## 已安裝 Ollama 的 Windows 電腦

在專案根目錄開啟 PowerShell。先開啟 Ollama 應用程式；使用既有 Python 3.12 專案虛擬環境、已裝好的依賴及原有 PostgreSQL 連線。平時使用的虛擬環境若不是 `.venv`，將以下路徑換成原有路徑。用既有資料庫時請保留原有 `.env`，只設定下列 OCR 變數。

```powershell
ollama list
Invoke-RestMethod http://127.0.0.1:11434/api/tags

$env:LAYOUT_OCR_BACKEND = "ollama"
$env:OLLAMA_BASE_URL = "http://127.0.0.1:11434"
$env:OLLAMA_MODEL = "qwen3-vl:4b-instruct"
$env:OLLAMA_TIMEOUT_SECONDS = "240"
$env:SCRAPER_ENABLED = "false"

.\.venv\Scripts\python.exe -m uvicorn taiwan_lottery.main:app --host 127.0.0.1 --port 8000 --workers 1
```

開啟 <http://127.0.0.1:8000/layout>。FastAPI 與 Ollama 必須在同一台電腦；變更 Ollama 埠時一併更新 `OLLAMA_BASE_URL`。單一 server worker 讓一次只有一個辨識請求。已啟動的 Ollama 和已下載的模型可直接使用。

1. 頁面上方確認 Ollama 已連線且模型已安裝。
2. 選擇圖片，按 **AI 一鍵辨識**。若要指定盤形，輸入列／欄並勾選 **使用手動尺寸**，再辨識。
3. 點橘框格確認數字或開格狀態。重複值及超範圍原值可在編輯對話框核對。確認全部格子後才可輸入剩餘數字並開始分析。
4. 黃色 T1–T5 是凍結紀錄的候選排序。正式機率與實驗研究分數分開呈現。保存 `?run=` 網址以回到同一筆紀錄。
5. 刮開後輸入列／欄，再按 **揭露實際位置**。對應格才顯示綠色與目標數字。

若需使用原 OCR，將 `LAYOUT_OCR_BACKEND` 設為 `legacy` 並重啟。原有 Tesseract、EasyOCR、PaddleOCR、TrOCR、Digit CTC、Digit Segmented、PARSeq 及基準模型保持可選。Ollama 模式預設停用這些後端，並停用備用 OCR 的基準測試與訓練。

現行預設及 CLI 同圖測試請見 [原圖矩陣辨識](ollama-cli-parity.md)。前一版結果保留於 [OCR 效能驗收](ollama-ocr-performance.md)。

## 驗收範圍

瀏覽器截圖與自動測試使用合成盤面和本機 Ollama mock。真實 Qwen 模型輸出、Windows AMD Radeon 760M 加速、16GB 下的耗時與大型實拍盤辨識，需在 Windows 主機以實際圖片核對。

[桌面截圖](images/layout-1280.png) · [手機截圖](images/layout-390.png)

需要重跑瀏覽器驗收時，可在獨立測試資料庫啟動 FastAPI，並設定 `OLLAMA_BASE_URL=http://127.0.0.1:11436`。另開終端機執行 `python -m uvicorn ollama_mock:app --app-dir tests/fixtures --host 127.0.0.1 --port 11436`，再把 `LAYOUT_BROWSER_URL` 設為測試 FastAPI 網址並執行 `python -m pytest -q tests/test_layout_mobile.py`。此測試需本機 PostgreSQL 測試資料庫已套用現有 migration，且已安裝 Playwright 和 Chromium。
