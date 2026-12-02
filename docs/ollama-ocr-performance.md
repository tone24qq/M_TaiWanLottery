# 本機盤面辨識效能與驗收

## Windows 啟動

沿用已下載的 `qwen3-vl:4b-instruct`、專案虛擬環境及 PostgreSQL 設定。在 Ollama 應用程式啟動後，從專案目錄執行：

```powershell
ollama list
$env:LAYOUT_OCR_BACKEND = "ollama"
$env:OLLAMA_TIMEOUT_SECONDS = "240"
$env:SCRAPER_ENABLED = "false"
.\.venv\Scripts\python.exe -m uvicorn taiwan_lottery.main:app --host 127.0.0.1 --port 8000 --workers 1
```

開啟 <http://127.0.0.1:8000/layout>。**預熱模型**是可選操作。它使用空訊息載入模型，沒有照片推論；實際第一次影像處理仍可能較慢。辨識後模型保留 30 分鐘。預熱和辨識共用同一個工作鎖。按 **取消辨識** 會中止上傳後的回應串流並關閉上游連線。Ollama runner 是否立即停止底層運算取決於版本及當下執行階段。

預設長邊上限按已知格數選擇：60 格以內 960、100 格以內 1280、更大或尺寸待確認 1600。可在 **照片預覽與備用 OCR 選項**改用 640、960、1280、1600。OpenCV 找不到足夠幾何證據時會保留完整影像，手動尺寸仍優先。結構錯誤只會回報失敗，需調整照片或尺寸後再試。番號疑似錯讀與尺寸未確認的照片，仍須人工核對。

[辨識進度畫面（Mock 串流）](images/ocr-progress-mock.png)

## 驗證 AMD Radeon 760M

以最新 Ollama Windows 版及 AMD 驅動，先用同一張照片分別測下列設定。變更 FastAPI 環境變數後需重啟 FastAPI。Ollama 的環境變數需重啟 Ollama。每輪完成後用 `ollama ps` 確認實際 CPU/GPU 配置，並從 Ollama log 確認所用 backend 是否為 Vulkan。760M 未列在 Ollama 官方 Windows ROCm 名單，Vulkan 是否可用取決於 Windows 驅動和 Ollama backend。

| 模式 | FastAPI 啟動前設定 | 驗證 |
|---|---|---|
| 純 CPU | `$env:OLLAMA_NUM_GPU="0"` | `ollama ps` 的 Processor 為 100% CPU |
| 強制部分 offload | 例如 `$env:OLLAMA_NUM_GPU="12"` | Processor 顯示 CPU/GPU 混合才歸入此組 |
| 自動 GPU | `Remove-Item Env:OLLAMA_NUM_GPU -ErrorAction SilentlyContinue` | 可用 Vulkan backend 預設啟用。記下實際配置，100% GPU 才歸入 GPU-only |

固定照片與解析度，每輪只改一項。CPU 執行緒可從 2、4、6 比較，context 從 4096、8192 比較，batch 從 128、256、512 比較。使用 `OLLAMA_NUM_THREAD`、`OLLAMA_NUM_CTX`、`OLLAMA_NUM_BATCH`。高解析度若發生 context 不足，應另存失敗結果，再增加 context 複測。記錄全部設定、成功率及人工標註比對，先排除辨識退步的組合，再比較速度與記憶體。配置判讀參考 [Ollama GPU 文件](https://docs.ollama.com/gpu) 與 [ollama ps 說明](https://docs.ollama.com/faq#how-can-i-tell-if-my-model-was-loaded-onto-the-gpu)。

## 同圖對照與記錄

在本機私有目錄建立 `boards.json`，陣列每項包括 `path`（相對 manifest）、`rows`、`cols` 和可選的 `truth`。標註是 row-major 陣列：已開填數字，未開填 `null`，無法確認填 `-1`。各尺寸宜用多張實拍照。保持相同 Ollama 版本、選項和圖片，關閉其他模型。

```powershell
# 選裝 psutil 可加入 CPU、RAM 與 swap 抽樣
.\.venv\Scripts\python.exe -m pip install psutil
.\.venv\Scripts\python.exe -m tools.benchmark_layout_ollama .\private\boards.json --output .\private\cpu.json --with-original --cold-warm --repeat 5 --label cpu --app-pid 1234
```

替換 `1234` 為 Uvicorn 顯示的 PID，或省略這個選項。工具每輪冷測前卸載指定 Qwen，再以同張圖暖測。原流程用相同原圖與較長 JSON schema，各長邊試驗用新流程。輸出包含樣本數、錯誤、P50/P95、Ollama duration/Token、首字時間、驗證與前處理成本、定位準確率和未開誤填率。暖測可能命中 Ollama 的同圖 prompt 快取，請另外記錄跨照片且模型已載入的情況。瀏覽器端到端時間包含畫面渲染，列在「進階辨識校正 → 推論與前處理時間」。CLI 只有 API 往返時間。逾時不計入成功延遲百分位，需與錯誤數一起讀。

測試用 Ollama stub 可設定 `OLLAMA_MOCK_DELAY=1.4`，搭配 `LAYOUT_BROWSER_DELAYED_MOCK=1` 跑 `tests/test_layout_mobile.py`，以驗證輸出格數、取消與完成狀態。
