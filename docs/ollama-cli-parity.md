# 原圖二維矩陣辨識

網頁預設把上傳的 JPG／PNG 原始位元組送到本機 Ollama `/api/generate`，與帶提示詞和圖片路徑的單次 `ollama run` 使用同一 API。兩者使用模型預設推論參數。網頁沒有傳入 JSON Schema，也沒有重新編碼、裁切、縮圖或校正透視。

建議先把列、欄填入並勾選「使用手動尺寸」。模型只須輸出二維矩陣，整數代表可讀已開格，`null` 為未開格，`"?"` 為看不清楚的已開格。Python 檢查矩形、列欄、數字型態、範圍及重複值，並計算剩餘數字和座標。格式不完整會顯示錯誤。可用人工修正流程處理爭議格，確認後再預測。

進度以已收到的完整格子為依據。已知尺寸時會顯示百分比，尚無矩陣輸出時會顯示階段與經過時間。完整驗證並顯示結果後才達 100%。前一版影像最佳化的效能資料保留作歷史研究。需要重跑對照時，API 的 `long_edge` 可明確指定舊的縮圖及 schema 試驗；首頁預設維持原圖模式。

## Windows 同圖對照

先以 `ollama stop qwen3-vl:4b-instruct` 卸載已載入的模型，確認 `ollama ps` 中模型已卸載。每條路徑開始前都做一次，不能把立即重跑的結果當成冷測。

```powershell
[Console]::OutputEncoding = [Text.UTF8Encoding]::new()
$env:PYTHONIOENCODING = "utf-8"
$prompt = .\.venv\Scripts\python.exe -c "from taiwan_lottery.ml.layout.ollama_matrix import matrix_prompt; print(matrix_prompt(5,8))"
$photo = "D:\photos\board.jpg"
Get-FileHash $photo -Algorithm SHA256
$elapsed = Measure-Command { ollama run qwen3-vl:4b-instruct --verbose --nowordwrap "$prompt $photo" | Tee-Object -FilePath cli-matrix.txt }
Get-Content cli-matrix.txt
$elapsed.TotalSeconds
```

列欄及照片路徑請換成實際值。請使用不含空白的照片路徑，避免 CLI 路徑辨識干擾。再卸載模型一次，開啟本機 `/layout` 以同一個檔案和同一尺寸跑網頁。保留 CLI 矩陣、網頁逐格結果、耗時和 Ollama 版本。預設取樣可有隨機性，請分開比較矩陣結構、正確格數與執行時間，避免單次對照把取樣差異歸因於請求格式。若先前使用互動 CLI、自訂提示詞或 `/set`，也請保留原指令及設定。

`ad15ddd` 的歷史 40 格測試曾改變原圖、prompt、schema 和 runner 選項。該比較可以描述整體退步，無法單獨歸因於其中任一項。

## 真實 CPU 冷測

以同一張 5×8 實拍原圖、相同提示詞及模型預設取樣，分別走單次 CLI 和網頁 API。兩次開始前模型均未載入，Ollama 都收到 1,722 個 prompt token。照片及逐格輸出留在私有工作環境，驗證照片含 11 個確認可讀號碼及 27 個確認未開格。

| 路徑 | 耗時 | 矩陣 | 定位正確 | 未開誤填 |
|---|---:|---|---:|---:|
| CLI | 220.81 秒 | 完整 5×8 | 5/11 | 3/27 |
| 網頁 API | 232.14 秒 | 模型串流輸出 64 格，5×8 驗證拒絕 | — | — |

Ollama 0.40.19 CPU prompt eval 為 152.34／170.58 秒。兩輪為真實模型，無同圖快取，且僅各一次。格式錯誤來自模型串流中的格數。兩次使用預設隨機取樣，沒有固定 seed，因此無法將差異歸因於網頁入口，也未驗證原 Windows 成功案例。

## 檢查原始輸出與人工草稿

在網頁填入 **8 列 × 5 欄**，勾選手動尺寸。需要使用 CLI 的提示詞時，在「進階辨識設定」貼上原提示詞，留空沿用預設。辨識後展開「AI 原始辨識輸出」，查看原文、預期與實際尺寸、各列格數及錯誤原因。

解析器接受單一 Markdown JSON 區塊、整數字串、字串 null 和前導零整數。對於有錯的矩陣，系統另保留已解析的原始列供核對。人工草稿只帶入可以依完整列寬定位的資料。列位置不明時保留待確認格，請對照原圖手動填寫。資料未核對完成時仍受既有預測驗證阻擋。

本次以測試資料中留存的 **8×5 實拍原圖**執行真實 Qwen 一次，耗時 204.46 秒。原始回應為 8 列、每列 5 格。將這次回應重播至新版 API 後，30 個可讀號碼的定位均正確，10 個未開格均無誤填。
