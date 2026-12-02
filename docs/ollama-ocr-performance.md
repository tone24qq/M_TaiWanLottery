# 本機盤面辨識效能與驗收

以下記錄前一版裁切與 schema 試跑。現行預設是 [原圖二維矩陣模式](ollama-cli-parity.md)。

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

預設長邊上限按已知格數選擇：60 格以內 960、100 格以內 1280、更大、未裁切或尺寸待確認 1600。可在 **照片預覽與備用 OCR 選項**改用 640、960、1280、1600。OpenCV 找不到足夠幾何證據時會保留完整影像，手動尺寸仍優先。結構錯誤只會回報失敗，需調整照片或尺寸後再試。號碼疑似錯讀與尺寸未確認的照片，仍須人工核對。若想比對讀值，可勾選同一區塊的「原圖與原始辨識格式」。此選項沿用同一個 Qwen，輸出前僅顯示階段與耗時。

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

## 雲端前處理量測

測試用 2 vCPU 配額、8 GiB 的 Linux Cloud。下表是初版試跑的解碼、找格網、裁切和編碼總耗時，單位毫秒，每組三次，格式 P50／P95。100 格用合成盤，其餘用實拍。首輪會包含惰性載入；此階段與 Ollama 試跑同機，數據適合判斷量級。

| 格數 | 640 | 960 | 1280 | 1600 |
|---|---:|---:|---:|---:|
| 40 | 177／3511 | 391／413 | 256／257 | 185／436 |
| 60 | 132／165 | 172／184 | 131／132 | 160／166 |
| 80 | 403／442 | 402／474 | 373／380 | 214／367 |
| 100（合成） | 219／271 | 226／246 | 297／326 | 202／204 |
| 160 | 1352／1574 | 1496／1731 | 1359／1706 | 1547／1695 |

### 真實 Qwen CPU 試跑

Ollama 0.40.19，`qwen3-vl:4b-instruct` Q4_K_M，CPU 2 執行緒、context 4096、batch 256、GPU layers 0。長邊 640，各尺寸一次。原始照片與人工標註保留在私有工作環境。耗時為客戶端 API 往返。

| 格數 | 秒 | 已開號碼及位置同時正確 | 未開誤填 | 結果 |
|---|---:|---:|---:|---|
| 40 | 124.67 | 0／11 | 5／27 | 格網已回傳 |
| 60 | 97.06 | — | — | 初版輸出上限，拒絕不完整矩陣 |
| 80 | 111.91 | 0／19 | 0／60 | 格網已回傳 |
| 100（合成） | 130.49 | — | — | 初版輸出上限，拒絕不完整矩陣 |
| 160 | 138.71 | 0／26 | 0／134 | 格網已回傳，試跑裁切框含盤面上方印刷區 |

上表是初版 compact 試跑，之後更保守的裁切門檻及較寬的輸出上限需重測辨識率。640px 僅為明確選用的測試設定。初次 40 格載入 4.83 秒、prompt／影像處理 98.74 秒、生成 127 token 用 20.36 秒，首字 103.63 秒。80 格暖模型載入約 0.006 秒、prompt 69.93 秒、生成 41.19 秒、Python 驗證 13.43 毫秒。160 格 prompt／生成分別約 68.32／68.97 秒。Ollama runner 日誌顯示該模型的 `image_min_pixels=1048576`，外部縮圖仍可能在 runner 內部被放大。Ollama 原始 duration 欄位單位是奈秒。這組 CPU 環境未達 30 秒；單次試跑也不足以估計整盤推論 P50/P95。

### 同一張 40 格實拍的原圖與四檔解析度

每列一次。原圖測試保留原流程的 prompt、schema 及 runner 預設；640–1600 用初版串流，runner 明確為 2 執行緒、4096 context、256 batch，屬於整體流程對照。

| 設定 | 秒 | 有讀到的已開號碼（位置不限） | 號碼與位置同時正確 | 未開誤填 |
|---|---:|---:|---:|---:|
| 原圖、原流程 | 240.12（504） | — | — | — |
| 640 | 124.67 | 該次未記錄 | 0／11 | 5／27 |
| 960 | 100.25 | 3／11 | 0／11 | 4／27 |
| 1280 | 105.57 | 0／11 | 0／11 | 0／27 |
| 1600 | 16.95（同圖 prompt 快取） | 0／11 | 0／11 | 0／27 |

1280、1600 送入的實際圖都是 1021 × 360，因程式不主動放大，且第二次 Ollama 日誌記錄已快取 1148 token。16.95 秒是同圖快取結果，無法代表新照片速度，也未通過精度驗收。這組資料尚未證明更快的設定能維持準確率。
