import os
import gc
import shutil
import torch
from pathlib import Path
from ultralytics import YOLO, settings

# 自動開啟 PyTorch 顯存防碎片化機制
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

# ================= 自動相對路徑設定區 =================
# 自動定位 ExtractzScript 根目錄（本檔位於 ExtractzScript/scripts_archive/）
BASE_DIR = Path(__file__).resolve().parent.parent

# 1. 將 Python 工作目錄切換回 ExtractzScript
os.chdir(BASE_DIR)

# 2. 鎖定 Ultralytics 預設輸出路徑
RUNS_DIR = BASE_DIR / "report_results"
METRICS_DIR = RUNS_DIR / "report_metrics"
settings.update({"runs_dir": str(RUNS_DIR)})

# ================= 訓練參數設定區 =================
MODELS_DIR = BASE_DIR / "models"
MODELS_DIR.mkdir(parents=True, exist_ok=True)
BASE_MODEL_PATH = MODELS_DIR / "baseline_v1.pt"
DATASET_DIR = BASE_DIR / "dataset"
YAML_PATH = DATASET_DIR / "data.yaml"
FINAL_BEST_COPY = MODELS_DIR / "best_finetuned.pt"  # 訓練完自動複製至 models/

EPOCHS = 40                         # 微調訓練回合數 (含 EarlyStopping 自動提早收工)
IMG_SIZE = 640                      # YOLO 標準影像大小
BATCH_SIZE = 2                      # 專為 RTX 3050 (4GB) 優化，約佔 1.72G 顯存
FREEZE_LAYERS = 10                  # 凍結前 10 層 Backbone
# ==================================================

def clear_vram():
    """強制釋放顯卡記憶體"""
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

def main():
    print(f"📌 目前鎖定工作目錄：{Path.cwd()}")
    print(f"📌 訓練圖表與權重將強制儲存於：{METRICS_DIR}\n")

    if not BASE_MODEL_PATH.exists():
        print(f"❌ 找不到基底模型：{BASE_MODEL_PATH}")
        return

    # 寫入全絕對路徑的 data.yaml
    yaml_content = (
        f"path: {DATASET_DIR.resolve().as_posix()}\n"
        f"train: images/train\n"
        f"val: images/val\n"
        f"test: images/test\n\n"
        f"nc: 2\n"
        f"names:\n"
        f"  0: helmet\n"
        f"  1: no_helmet\n"
    )
    YAML_PATH.write_text(yaml_content, encoding="utf-8")

    # ---------------------------------------------------------
    # 階段 1：評估微調前 Baseline 模型在 20% 測試集 (test) 的原始表現
    # ---------------------------------------------------------
    print("📊 [階段 1/3] 評估微調前 Baseline 模型表現...")
    eval_model = YOLO(str(BASE_MODEL_PATH))
    val_before = eval_model.val(
        data=str(YAML_PATH),
        split="test",
        imgsz=IMG_SIZE,
        batch=4,
        workers=2,
        project=str(METRICS_DIR),   # 強制使用絕對路徑
        name="1_baseline_before_finetune",
        exist_ok=True
    )
    map50_before = float(val_before.box.map50)
    map50_95_before = float(val_before.box.map)
    print(f"✅ 微調前 Baseline 測試集 mAP@50：{map50_before * 100:.1f}%")

    del eval_model, val_before
    clear_vram()

    # ---------------------------------------------------------
    # 階段 2：執行遷移學習微調 (凍結前 10 層 Backbone)
    # ---------------------------------------------------------
    print("\n🚀 [階段 2/3] 開始執行俯視角遷移學習微調 (Fine-tuning)...")
    train_model = YOLO(str(BASE_MODEL_PATH))
    train_results = train_model.train(
        data=str(YAML_PATH),
        epochs=EPOCHS,
        imgsz=IMG_SIZE,
        batch=BATCH_SIZE,
        freeze=FREEZE_LAYERS,
        workers=2,
        patience=12,
        project=str(METRICS_DIR),   # 強制使用絕對路徑
        name="2_finetuned_training",
        exist_ok=True
    )

    # 直接從訓練回傳物件與絕對路徑雙重確認 best.pt 位置
    best_pt = METRICS_DIR / "2_finetuned_training" / "weights" / "best.pt"
    if not best_pt.exists() and hasattr(train_results, "save_dir"):
        best_pt = Path(train_results.save_dir) / "weights" / "best.pt"

    del train_model
    clear_vram()

    # ---------------------------------------------------------
    # 階段 3：載入微調後最佳模型 best.pt 考 20% 測試集並備份權重
    # ---------------------------------------------------------
    if best_pt.exists():
        # 額外複製一份到 ExtractzScript 最外層，方便隨時取用
        shutil.copy2(str(best_pt), str(FINAL_BEST_COPY))
        print(f"\n📦 已將最佳權重備份至最外層：{FINAL_BEST_COPY}")

        print("🏆 [階段 3/3] 載入微調後最佳模型進行 20% 測試集最終評估...")
        tuned_model = YOLO(str(FINAL_BEST_COPY))
        val_after = tuned_model.val(
            data=str(YAML_PATH),
            split="test",
            imgsz=IMG_SIZE,
            batch=4,
            workers=2,
            project=str(METRICS_DIR),   # 強制使用絕對路徑
            name="3_after_finetune_test",
            exist_ok=True
        )
        map50_after = float(val_after.box.map50)
        map50_95_after = float(val_after.box.map)

        summary_text = (
            "============================================================\n"
            "🎉 遷移學習全部完成！可直接放進進度報告 PPT 的測試集數據：\n"
            f"   📉 微調前 (平視角開源模型) mAP@50    : {map50_before * 100:.1f}% (mAP@50-95: {map50_95_before * 100:.1f}%)\n"
            f"   📈 微調後 (加入自拍俯視圖) mAP@50    : {map50_after * 100:.1f}% (mAP@50-95: {map50_95_after * 100:.1f}%)\n"
            f"   ✨ 測試集準確率總共提升              : +{(map50_after - map50_before) * 100:.1f}%\n"
            f"   🔑 最佳模型權重檔案 (外層直達)       : {FINAL_BEST_COPY}\n"
            f"   📁 報告圖表完整資料夾位置            : {METRICS_DIR}\n"
            "============================================================\n"
        )
        print("\n" + summary_text)

        # 自動將數據寫入文字檔保存
        (RUNS_DIR / "report_summary.txt").write_text(summary_text, encoding="utf-8")
    else:
        print(f"❌ 找不到 {best_pt}，請檢查訓練是否中途被中斷。")

if __name__ == "__main__":
    main()