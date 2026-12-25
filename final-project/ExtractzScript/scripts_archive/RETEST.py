from pathlib import Path
from ultralytics import YOLO

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = BASE_DIR / "models" / "best_finetuned.pt"
TEST_IMG_DIR = BASE_DIR / "dataset" / "images" / "test"
TEST_LBL_DIR = BASE_DIR / "dataset" / "labels" / "test"

def main():
    # 1. 先清除 images/test 裡面舊的 .json 暫存檔，避免 X-AnyLabeling 讀到舊大框
    for json_file in TEST_IMG_DIR.glob("*.json"):
        json_file.unlink()
    print("🧹 已清除 images/test 內舊的 .json 暫存檔")

    # 2. 用你訓練好的 best_finetuned.pt 重新幫 test 畫出緊貼頭部的框
    model = YOLO(str(MODEL_PATH))
    images = sorted([f for f in TEST_IMG_DIR.iterdir() if f.suffix.lower() in {".jpg", ".jpeg", ".png"}])

    for img_path in images:
        res = model.predict(source=str(img_path), conf=0.35, verbose=False)[0]
        lines = []
        if res.boxes is not None:
            for box in res.boxes:
                cls_id = int(box.cls[0].item())
                x, y, w, h = box.xywhn[0].tolist()
                lines.append(f"{cls_id} {x:.6f} {y:.6f} {w:.6f} {h:.6f}")
        (TEST_LBL_DIR / f"{img_path.stem}.txt").write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")

    print("✅ 已使用 best_finetuned.pt 重新預標註 206 張 test 圖片！現在可打開 X-AnyLabeling 快速檢查！")

if __name__ == "__main__":
    main()