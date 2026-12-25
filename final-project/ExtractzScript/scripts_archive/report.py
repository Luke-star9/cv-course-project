import os
from pathlib import Path
from ultralytics import YOLO

# ================= 自動相對路徑設定 =================
BASE_DIR = Path(__file__).resolve().parent.parent
os.chdir(BASE_DIR)

DATASET_DIR = BASE_DIR / "dataset"
YAML_PATH = DATASET_DIR / "data.yaml"
TEST_CACHE = DATASET_DIR / "labels" / "test.cache"

BASELINE_PT = BASE_DIR / "models" / "baseline_v1.pt"
FINETUNED_PT = BASE_DIR / "models" / "best_finetuned.pt"

REPORT_RESULTS_DIR = BASE_DIR / "report_results"
METRICS_DIR = REPORT_RESULTS_DIR / "report_metrics"
SUMMARY_TXT = REPORT_RESULTS_DIR / "report_summary.txt"
# ==========================================================

def main():
    # 1. 更新 data.yaml 確保路徑指向整理後的 dataset 資料夾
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

    # 2. 【關鍵】強制刪除舊的 test.cache，讓 YOLO 重新讀取你剛框好的最新 test 標註！
    if TEST_CACHE.exists():
        TEST_CACHE.unlink()
        print("🔄 已刪除舊的 test.cache 快取，確保載入最新標註框！")

    # 3. 重新評估微調前 Baseline 模型 (更新 1_baseline_before_finetune)
    print("\n📊 [1/2] 正在使用最新 test 標註評估【微調前 Baseline 模型】...")
    base_model = YOLO(str(BASELINE_PT))
    val_before = base_model.val(
        data=str(YAML_PATH),
        split="test",
        imgsz=640,
        batch=4,
        workers=2,
        project=str(METRICS_DIR),
        name="1_baseline_before_finetune",
        exist_ok=True
    )
    map50_before = float(val_before.box.map50)
    map50_95_before = float(val_before.box.map)

    # 4. 重新評估微調後最佳模型 (更新 3_after_finetune_test)
    print("\n🏆 [2/2] 正在使用最新 test 標註評估【微調後最佳模型 best_finetuned.pt】...")
    tuned_model = YOLO(str(FINETUNED_PT))
    val_after = tuned_model.val(
        data=str(YAML_PATH),
        split="test",
        imgsz=640,
        batch=4,
        workers=2,
        project=str(METRICS_DIR),
        name="3_after_finetune_test",
        exist_ok=True
    )
    map50_after = float(val_after.box.map50)
    map50_95_after = float(val_after.box.map)

    # 5. 印出並更新 report_results/report_summary.txt
    summary_text = (
        "============================================================\n"
        "🎉 測試集 (20% test) 重新標註後之最新對比數據：\n"
        f"   📉 微調前 (平視角開源模型) mAP@50    : {map50_before * 100:.1f}% (mAP@50-95: {map50_95_before * 100:.1f}%)\n"
        f"   📈 微調後 (加入自拍俯視圖) mAP@50    : {map50_after * 100:.1f}% (mAP@50-95: {map50_95_after * 100:.1f}%)\n"
        f"   ✨ 測試集準確率總共提升              : +{(map50_after - map50_before) * 100:.1f}%\n"
        f"   📁 最新混淆矩陣與圖表位置            : {METRICS_DIR}\n"
        "============================================================\n"
    )
    print("\n" + summary_text)
    SUMMARY_TXT.write_text(summary_text, encoding="utf-8")

if __name__ == "__main__":
    main()