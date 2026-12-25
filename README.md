# 影像辨識課程作業與期末專題

本倉庫整理影像辨識課程期間之**課堂作業、演講筆記、學習證書**與**期末專題（基於 YOLO11 與無人機高空俯視角之智慧工地工安帽即時辨識系統）**的程式碼、實驗數據與報告文件。

---

## 目錄結構

```text
.
├── README.md                              # 總覽說明（本檔案）
├── .gitignore                             # 排除大型影片、模型權重與快取檔案
├── .gitattributes                         # 換行格式與二進位檔案設定
├── requirements.txt                       # Python 相依套件清單
│
├── assignments/                           # 課堂作業、筆記與證書
│   ├── README.md                          # 各項作業詳細索引
│   ├── 01-image-labeling/                 # 影像收集與標註課堂作業
│   ├── 02-camera-calibration-3d/          # 相機校正與 3D 重建圖檔
│   ├── 03-cnn-fashion-mnist/              # Fashion-MNIST IndustrialCNN 作業
│   ├── 04-construction-safety-cnn/        # 工地安全檢查 CNN 與電子圍籬報告
│   ├── lecture-notes/                     # 專家與學長演講筆記
│   └── certificates/                      # MATLAB Onramp 完成證書
│
└── final-project/                         # 期末專題：YOLO11 無人機工安帽辨識
    ├── README.md                          # 專題完整說明、成果數據與執行教學
    ├── docs/
    │   └── 影像辨識期中報告.pdf            # 期中簡報 PDF
    ├── ExtractzScript/
    │   ├── scripts_archive/               # 9 支核心 Python 腳本（抽幀、訓練、追蹤、評估）
    │   ├── dataset/                       # data.yaml 與 YOLO 標註（images/ 由 .gitignore 排除）
    │   ├── models/                        # [本地保留] 模型權重 (.pt)
    │   ├── report_results/                # 評估圖表、混淆矩陣、量化摘要
    │   └── raw_backup/                    # [本地保留] 原始錄影與備份
    ├── RTX5080_results/                   # RTX 5080 高解析度 (1280p) 不凍結訓練結果圖表與 CSV
    └── dji/                               # [本地保留] DJI 無人機實拍原始/轉檔影片
```

---

## 重點成果摘要

### 1. 期末專題｜YOLO11 無人機高空俯視角工安帽即時辨識系統
- **專題說明**：[final-project/README.md](./final-project/README.md)
- **期中報告**：[影像辨識期中報告.pdf](./final-project/docs/影像辨識期中報告.pdf)
- **主要數據**：
  - 獨立測試集（206 張高空俯視圖資）微調前後對比：`mAP@50` 由 **88.0% 提升至 93.5%**（+5.4%），`mAP@50-95` 由 **50.8% 提升至 87.3%**
  - RTX 5080 1280p 不凍結訓練（42 epochs）：驗證集最高 `mAP@50` 達 **96.71%**（Epoch 17，`P=90.65%`、`R=96.17%`）
  - 防晃動追蹤（BoT-SORT + GMC）＋雙重防洗版機制：實拍影片重複告警抑制率達 **98.4% ~ 99.7%**

### 2. 課堂作業與實作
- **詳細清單**：[assignments/README.md](./assignments/README.md)
- 包含：影像標註資料集、相機校正與 3D 幾何圖檔、Fashion-MNIST `IndustrialCNN` Notebook、工地安全檢查 `ConstructionSafetyCNN`＋多邊形電子圍籬報告（測試集準確率 **98.96%**）、演講筆記與 MATLAB 入門之旅證書。

---

## 環境安裝

```bash
pip install -r requirements.txt
```

> 建議使用 Python 3.10 以上版本；若需使用 GPU 加速，請先依顯示卡與 CUDA 版本至 [PyTorch 官網](https://pytorch.org/get-started/locally/) 安裝對應之 `torch` / `torchvision`。

---

## 大型檔案說明（未直接上傳至 GitHub）

受限於 GitHub 單檔 **100 MB** 上限與倉庫容量建議，下列大型檔案已透過 `.gitignore` 排除並保留於本地端，建議另外上傳至 Google Drive / OneDrive / GitHub Releases 後，將分享連結填入下方表格：

| 類別 | 本地路徑 | 大小 | 雲端連結 |
| --- | --- | --- | --- |
| 模型權重 (`.pt`, 單檔約 109 MB) | `final-project/ExtractzScript/models/`、`**/weights/` | ~764 MB | `[請貼上雲端連結]` |
| 自建俯視角影像 (`1,032` 張) | `final-project/ExtractzScript/dataset/images/` | ~490 MB | `[請貼上雲端連結]` |
| DJI 無人機實拍影片 | `final-project/dji/` | ~5.1 GB | `[請貼上雲端連結]` |
| 原始影片與備份 | `final-project/ExtractzScript/raw_backup/` | ~4.6 GB | `[請貼上雲端連結]` |
| Demo 影片與精修輸出 | `**/demo_video/`、`refined_segment_outputs/` | ~805 MB | `[請貼上雲端連結]` |
| 告警存證截圖 | `**/3_alert_snapshots/`、`**/alert_snapshots/` | ~85 MB | `[可選：註解 .gitignore 對應規則即可上傳]` |
