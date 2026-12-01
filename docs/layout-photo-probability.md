# 照片辨識與預測證據

## 照片與 API

在 `/layout` 選取照片即可開始分析。`POST /api/v1/layout/recognize` 的
`rows`、`cols` 可一起省略或一起提供。提供四角仍可限定校正範圍。
自動推算先找四邊形並校正透視，再比對兩個方向的格線週期、遮蓋小格輪廓與外框。
證據不足或不同尺寸接近時回傳 `needs_dimension_confirmation` 和候選，
在使用者確認尺寸前不進入 OCR。格線嚴重不連續、表格被裁去或同張照片有多個
表格時，可能需要手動尺寸或四角。

`/predict` 與 `/discuss` 保留舊回應欄位，另提供：

| 欄位 | 定義 |
| --- | --- |
| `raw_score_matrix` | 既有共識相對分數，使用原本的 row normalization |
| `baseline_probability_matrix` | 每格為 1/M，M 是未知格數 |
| `probability_matrix` | 證據層結果。未獲支持時回到 1/M |
| `number_order` 與 `cell_order` | 分別對應矩陣列與欄 |
| `target_prediction` | 目標 Top‑1／3／5 及與 Hungarian 指派的差異 |
| `probability_status`、`evidence_source`、`evidence_level` | 機率的用途、來源及層級 |
| `calibration_*`、`baseline_*` | 獨立驗證上的 temperature component 指標及均勻對照 |
| `manufacturing_evidence`、`alpha`、`alpha_reason` | 製造來源、獨立樣本、驗證結果與有效權重 |

Hungarian 維持相同 score matrix 和一對一目標。當證據通過時，單一目標排名使用
機率層的分布，完整指派繼續使用既有共識分數。沒有有效機率差異時，單一目標
顯示相對分數排名及均勻基準。

## 真實盤 OOS

套用 Alembic revision `c103_layout_oos`，在 `layout_runs` 加入實體盤 ID 及
凍結、揭露時間。使用 `physical_board_id` 標示實體盤，照片、裁切與重複上傳須
共用同一 ID。只有每張盤最早凍結並後續以既有 `/runs/{id}/resolve` 記錄的結果
可進入校準，並排除當前實體盤。無 ID 或舊版的預測仍可記錄結果，校準計數不變。
已知的完整歷史盤若與當前可見值完全吻合，也從當次模型訓練排除。實體盤 ID
由操作者管理，系統無從驗證不同 ID 是否代表同一張紙或確認填報的揭露值。

相容的實體盤以尺寸、未知格數和來源識別碼比對，最多採最近 500 張。
多類別 temperature scaling 使用既有 normalized scores 的 `log(max(score, 1e-12))`
作為 logits。至少有 20 張較早揭露的盤供擬合，並保留後續 20 張驗證。配對
log-loss 增益的 95% 信賴區間下界超過零才啟用估計。製造權重隨真實盤數
`n` 乘上 `20 / (20+n)`，通過驗證的真實模型權重為 `n / (20+n)`，
其餘為均勻基準。回測沿用整盤按時間切分，分布指標包含 log loss、Brier、
reliability bins 與相對均勻改善。

## 製造工作簿

本次執行環境未找到原始工作簿或私有 Calc 快照，因此沒有建立新的製造先驗。
既有 [製造 fresh blind 報告](layout-manufacturing-blind-backtest.md) 共 1,000 張
獨立盤，最終共識 Top‑1 為 1.15%，均勻基準為 1.25%。

**No evidence of predictive advantage over uniform baseline.**

取得原檔後，用既有 `taiwan_lottery.ml.layout.blind.calc` 分別重算
development、validation、fresh，保存在三個私有目錄。以現有工作簿公式稽核
驗證 RAND、RANK、範圍和 logical mapping。其他公式與版型需要先擴充來源稽核。
稽核紀錄包含工作簿 SHA、實際公式、盤型、重算引擎和生成時間。Calc 與
Microsoft Excel 保留引擎差異欄位。用以下指令輸出指定未知格數的本機先驗：

```bash
python -m tools.fit_layout_manufacturing_prior \
  --workbook /private/manufacturing.xlsx \
  --development /private/development --validation /private/validation \
  --fresh /private/fresh --unknown-count 80 --output /private/prior.json
```

development 擬合既有 statistical、position、association、KNN 模型；
validation 選擇 `alpha`；fresh 檢驗該組合，效果不足時 `alpha=0`。
每張盤的公開輸入和分數先寫入私有 trace 才取用結果；validation 選出的權重在
fresh 評分前另存。同盤排列、來源 hash、公式、mapping 與引擎均有隔離檢查。
在服務設定 `LAYOUT_MANUFACTURING_PRIOR` 指向此私有檔案，並由請求選擇
`manufacturing_source_key` 才能啟用。此檔案含 development 完整排列，請保留
於私有路徑。製造分布的狀態始終屬於製造證據。部署沒有 artifact 或相容 OOS
資料時，輸出層級為 Level 0，排序值只能稱相對分數，基準為均勻分布。
