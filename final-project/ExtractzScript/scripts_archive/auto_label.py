import sys
import time
import shutil
from pathlib import Path
from ultralytics import YOLO

# ================= 參數設定區 =================
MODEL_NAME = "baseline_v1.pt"
CONF_THRESHOLD = 0.25  # 信心度門檻設 0.25，讓俯視角盡量先被框出來
SPLITS = ["train", "test", "val"]
VALID_EXTS = {".jpg", ".jpeg", ".png"}
# ==============================================

def print_progress(split_name, current, total, total_boxes, start_time, bar_len=25):
    """終端機動態進度條"""
    percent = current / total if total > 0 else 0.0
    filled_len = int(round(bar_len * percent))
    bar = "█" * filled_len + "░" * (bar_len - filled_len)

    elapsed = time.time() - start_time
    eta_str = f"{elapsed * (1.0 - percent) / percent:4.1f}s" if percent > 0.02 else "計算中"

    msg = (
        f"\r   🤖 [{split_name:5s}] |{bar}| {percent * 100:5.1f}% "
        f"({current:3d}/{total:3d}張) [已抓框數: {total_boxes:4d} | 耗時: {elapsed:4.1f}s | 剩餘: {eta_str}]"
    )
    sys.stdout.write(msg)
    sys.stdout.flush()

def main():
    # scripts_archive 的上一層即為 ExtractzScript 根目錄
    base_dir = Path(__file__).resolve().parent.parent
    model_file = base_dir / "models" / MODEL_NAME

    if not model_file.exists():
        print(f"❌ 找不到權重檔：{model_file}，請確認 {MODEL_NAME} 是否放在 models 資料夾內！")
        return

    print(f"🚀 載入模型 {MODEL_NAME} 中（使用你的 RTX 3050 進行自動預標註）...")
    model = YOLO(str(model_file))
    print(f"✅ 模型類別確認：{model.names}\n")

    dataset_dir = base_dir / "dataset"
    preview_dir = base_dir / "report_results" / "baseline_preview"
    preview_dir.mkdir(parents=True, exist_ok=True)

    # 1. 為每個 split 自動進行推論與生成 .txt
    for split in SPLITS:
        img_dir = dataset_dir / "images" / split
        lbl_dir = dataset_dir / "labels" / split
        lbl_dir.mkdir(parents=True, exist_ok=True)

        # 自動在 labels 資料夾內建立 classes.txt 供標註軟體讀取
        classes_txt = lbl_dir / "classes.txt"
        classes_txt.write_text("helmet\nno_helmet\n", encoding="utf-8")

        if not img_dir.exists():
            print(f"⚠️ 找不到 {img_dir}，跳過。")
            continue

        images = sorted([f for f in img_dir.iterdir() if f.is_file() and f.suffix.lower() in VALID_EXTS])
        total_imgs = len(images)
        if total_imgs == 0:
            continue

        start_time = time.time()
        total_boxes = 0
        preview_saved = 0

        for idx, img_path in enumerate(images, 1):
            # 執行單張預測（關閉預設洗版輸出）
            results = model.predict(source=str(img_path), conf=CONF_THRESHOLD, verbose=False)
            result = results[0]

            # 準備寫入對應的 YOLO .txt 標註檔
            txt_path = lbl_dir / f"{img_path.stem}.txt"
            lines = []

            if result.boxes is not None and len(result.boxes) > 0:
                for box in result.boxes:
                    cls_id = int(box.cls[0].item())
                    x_c, y_c, w, h = box.xywhn[0].tolist()
                    lines.append(f"{cls_id} {x_c:.6f} {y_c:.6f} {w:.6f} {h:.6f}")
                    total_boxes += 1

            # 寫入 .txt（若沒抓到目標也會建立空檔案，方便標註軟體直接開啟）
            txt_path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")

            # 每個資料夾自動挑 5 張畫好框的圖存到 report_results/baseline_preview，方便直接放進度報告 PPT
            if preview_saved < 5 and len(lines) > 0 and idx % max(1, (total_imgs // 5)) == 0:
                annotated_img = result.plot()
                import cv2
                success, encoded = cv2.imencode(".jpg", annotated_img)
                if success:
                    encoded.tofile(str(preview_dir / f"{split}_{img_path.name}"))
                    preview_saved += 1

            if idx % 5 == 0 or idx == total_imgs:
                print_progress(split, idx, total_imgs, total_boxes, start_time)

        print(" ✅ 完成")

    # 2. 自動產生 YOLO 訓練必備的 dataset/data.yaml
    yaml_content = (
        f"path: {dataset_dir.resolve().as_posix()}\n"
        f"train: images/train\n"
        f"val: images/val\n"
        f"test: images/test\n\n"
        f"nc: 2\n"
        f"names:\n"
        f"  0: helmet\n"
        f"  1: no_helmet\n"
    )
    yaml_path = dataset_dir / "data.yaml"
    yaml_path.write_text(yaml_content, encoding="utf-8")

    print("\n🎉 全自動預標註完成！")
    print(f"   📁 標註檔已存入：{dataset_dir / 'labels'} (train / test / val)")
    print(f"   📄 訓練設定檔已生成：{yaml_path}")
    print(f"   🖼️ 報告用預覽圖已存：{preview_dir} (可直接貼進本週報告 PPT！)")

if __name__ == "__main__":
    main()