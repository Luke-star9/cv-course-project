# 基於 YOLO11 與無人機高空俯視角之智慧工地工安帽即時辨識系統

> Aerial Perspective Real-Time Safety Helmet Detection via YOLO11 & Domain Fine-Tuning

- **指導老師**：黃清輝老師
- **專題組員**：古崇安（組長）、陳筱媛、洪鈺喬、陳彥霆
- **期中簡報**：[docs/影像辨識期中報告.pdf](./docs/影像辨識期中報告.pdf)

---

## 專題簡介

針對工地高空巡檢情境下「小目標漏檢」與「無人機畫面晃動造成重複警報洗版」兩大痛點，本專題建立一套結合 **YOLO11 兩階段遷移學習** 與 **BoT-SORT 防晃動追蹤／防洗版告警機制** 的即時偵測系統。

1. **階段一（開源平視角基準模型）**：以平視角工安帽資料集預訓練，建立基礎特徵辨識能力。
2. **階段二（高空俯視角領域微調）**：於校園制高點（資電 3F、科行 2F、理學 4F）模擬無人機拍攝並自建 **1,032 張**標註圖資（`helmet`、`no_helmet`），分別進行 RTX 3050 筆電端凍結微調（640p）與 RTX 5080 高解析度不凍結訓練（1280p）。
3. **防晃動與防洗版推論系統**：整合 BoT-SORT 追蹤器 + 稀疏光流全局運動補償（GMC: `sparseOptFlow`）、非對稱雙門檻／時空遲滯降階門檻、時間滑動視窗濾波、單人冷卻與跨 ID 空間防抖機制。

---

## 資料集規格

自建高空俯視角資料集共 **1,032 張**（1080p 影片每秒抽幀 1 張，搭配 X-AnyLabeling 半自動標註與人工校正）：

| 子集 | 影像數量 | 比例 | 備註 |
| --- | ---: | ---: | --- |
| `train` | 723 | 70% | 訓練集 |
| `val` | 103 | 10% | 驗證集 |
| `test` | 206 | 20% | 獨立測試集 |
| **總計** | **1,032** | **100%** | 類別：`0: helmet`、`1: no_helmet` |

> 倉庫內保留 `ExtractzScript/dataset/data.yaml` 與 `labels/*.txt` 標註檔；原始影像 `images/`（約 490 MB）由 `.gitignore` 排除，請至雲端下載後放回 `ExtractzScript/dataset/images/`。

---

## 實驗結果

### 1. 獨立測試集（206 張）微調前後對比（640p）
來源：[report_summary.txt](./ExtractzScript/report_results/report_summary.txt)

| 模型 | mAP@50 | mAP@50-95 | `no_helmet` 召回率（期中報告） |
| --- | ---: | ---: | ---: |
| 微調前（Baseline） | 88.0% | 50.8% | 48% |
| 微調後（Fine-tuned） | **93.5%** (+5.4%) | **87.3%** | **77%** (+29%) |

- 混淆矩陣與評估曲線：`ExtractzScript/report_results/report_metrics/`
  - 微調前：`1_baseline_before_finetune/`
  - 微調訓練過程：`2_finetuned_training/`（驗證集最高 `mAP@50 = 94.61%` @ Epoch 15 / 共 27 epochs）
  - 微調後測試：`3_after_finetune_test/`

### 2. RTX 5080 高解析度（1280p）不凍結訓練
來源：[results.csv](./RTX5080_results/report_metrics/4_rtx5080_highres_unfrozen/results.csv)、[args.yaml](./RTX5080_results/report_metrics/4_rtx5080_highres_unfrozen/args.yaml)

- 訓練設定：`imgsz=1280`、`optimizer=AdamW`、`batch=2`、`patience=25`、共記錄 42 epochs
- 驗證集最佳表現（Epoch 17）：**mAP@50 = 96.71%**、`Precision = 90.65%`、`Recall = 96.17%`、`mAP@50-95 = 52.67%`
- 訓練與測試圖表：`RTX5080_results/report_metrics/`

![RTX 5080 Training Results](./RTX5080_results/report_metrics/4_rtx5080_highres_unfrozen/results.png)

### 3. 防晃動追蹤與防洗版系統實測

| 測試影片 | 長度 | 原始逐幀告警 | 系統正式告警 | 抑制率 | 詳細報表 |
| --- | ---: | ---: | ---: | ---: | --- |
| `FT.MOV` (58.5 FPS) | 31.8s | 1,854 次 | 5 次 | **99.7%** | [報表](./ExtractzScript/report_results/drone_anti_shake_report/4_professor_report_summary.txt) |
| `DJI_3.mp4` (30.0 FPS) | 33.0s | 990 次 | 15 次 | **98.5%** | [報表](./ExtractzScript/report_results/drone_anti_shake_DJI_3/4_professor_report_summary.txt) |
| 俯視角實拍 (`1_top_view_report`) | — | 1,608 次 | 21 次 | **98.7%** | [週報摘要](./ExtractzScript/report_results/multi_view_drone_report/0_weekly_report_ready_text.txt) |
| 平視角實拍 (`2_eye_level_report`) | — | 5,516 次 | 86 次 | **98.4%** | [週報摘要](./ExtractzScript/report_results/multi_view_drone_report/0_weekly_report_ready_text.txt) |
| 批次 `DJI_1` ~ `DJI_6` | 2.3s–74.2s | 6,428 次 | 67 次 | **98.6% ~ 100%** | [總表](./ExtractzScript/report_results/multi_view_drone_report/converted_1080p/0_batch_summary_report.txt) |

> `DJI_3.mp4` 測試中，時空遲滯動態降階門檻額外救回 **87 次**安全帽偵測（佔總安全帽偵測 12.8%）。

---

## 核心程式碼說明（`ExtractzScript/scripts_archive/`）

| 腳本 | 功能說明 |
| --- | --- |
| `extract_frames.py` | 將影片依指定秒數間隔抽幀並分配至 `train`/`val`/`test` 資料夾 |
| `auto_label.py` | 使用基準模型自動產生預標註框 |
| `RETEST.py` | 使用微調後最佳模型重新預標註測試集以利人工複檢 |
| `finetune_yolo.py` | 執行 YOLO11 兩階段遷移微調與前後對比評估（已改為自動相對路徑） |
| `report.py` | 針對最新測試集標註重新評估微調前後模型並更新報表（已改為自動相對路徑） |
| `webcam.py` | 即時攝影機畫面推論測試（支援選擇 `baseline_v1` / `baseline_v2` / `best_finetuned`） |
| `drone_anti_shake_demo.py` | 單一影片防晃動追蹤（BoT-SORT + GMC）＋雙重防洗版演示與量化報表輸出 |
| `batch_multiview_drone_demo.py` | 批次處理資料夾內多部無人機影片並產生彙整報表 |
| `refine_segment_xanylabeling.py` | 擷取問題片段並銜接 X-AnyLabeling 進行精修標註 |

---

## 快速執行方式

1. 安裝環境套件（於倉庫根目錄）：
   ```bash
   pip install -r requirements.txt
   ```
2. 下載雲端大型檔案並放回對應位置：
   - 模型權重：`final-project/ExtractzScript/models/` 與 `final-project/RTX5080_results/report_metrics/4_rtx5080_highres_unfrozen/weights/best.pt`
   - 影像資料集：`final-project/ExtractzScript/dataset/images/{train,val,test}`
   - 測試影片：`final-project/dji/`
3. 執行腳本範例（於 `final-project/ExtractzScript/scripts_archive/` 目錄下）：
   ```bash
   # 重新評估微調前後模型
   python report.py

   # 即時攝影機 Demo
   python webcam.py

   # 執行兩階段微調訓練（RTX 3050 4GB 參數）
   python finetune_yolo.py
   ```

> **備註**：本版本已將 `finetune_yolo.py`、`report.py`、`RETEST.py` 及 `dataset/data.yaml` 內的原本機絕對路徑修改為可跨電腦執行的相對路徑。
