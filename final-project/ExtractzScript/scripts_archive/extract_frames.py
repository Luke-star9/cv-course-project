import os
import sys
import time
import cv2
from pathlib import Path

# ================= 參數設定區 =================
# 1. 設定幾秒抽一張圖（預設 1.0 代表每 1 秒切 1 張）
INTERVAL_SEC = 1.0

# 2. 定義「放影片的資料夾」與對應「輸出圖片的資料夾」
FOLDER_MAPPING = {
    "train_video": "dataset/images/train",
    "test_video":  "dataset/images/test",
    "val_video":   "dataset/images/val"
}

# 支援的影片副檔名（包含 iPhone 預設的 .MOV 與 .MP4）
VALID_EXTENSIONS = {".mp4", ".mov", ".avi", ".mkv"}
# ==============================================

def print_progress(video_name, current_frame, total_frames, saved_count, start_time, bar_len=25):
    """在終端機印出動態進度條與預估剩餘時間 (ETA)"""
    if total_frames > 0:
        percent = min(1.0, current_frame / total_frames)
    else:
        percent = 0.0

    filled_len = int(round(bar_len * percent))
    bar = "█" * filled_len + "░" * (bar_len - filled_len)

    elapsed = time.time() - start_time
    if percent > 0.01:
        eta = elapsed * (1.0 - percent) / percent
        eta_str = f"{eta:4.1f}s"
    else:
        eta_str = "計算中"

    msg = (
        f"\r   🎞️ {video_name:<15} |{bar}| {percent * 100:5.1f}% "
        f"[已切: {saved_count:3d}張 | 耗時: {elapsed:4.1f}s | 剩餘: {eta_str}]"
    )
    sys.stdout.write(msg)
    sys.stdout.flush()

def main():
    base_dir = Path(__file__).parent

    # 步驟 1：檢查並自動建立所有需要的資料夾
    for video_dir_name, img_dir_name in FOLDER_MAPPING.items():
        (base_dir / video_dir_name).mkdir(parents=True, exist_ok=True)
        (base_dir / img_dir_name).mkdir(parents=True, exist_ok=True)

    # 統計影片總數
    total_videos = sum(
        1 for v_dir in FOLDER_MAPPING.keys()
        for f in (base_dir / v_dir).iterdir()
        if f.is_file() and f.suffix.lower() in VALID_EXTENSIONS
    )

    if total_videos == 0:
        print("✅ 已在當前目錄建立好三個影片資料夾：")
        for v_dir in FOLDER_MAPPING.keys():
            print(f"   📁 {v_dir}")
        print("\n👉 請將拍好的 iPhone 影片分別放進上述資料夾後，再執行一次本程式即可自動切圖！")
        return

    # 步驟 2：開始讀取各資料夾內的影片並切圖
    print(f"🚀 偵測到共 {total_videos} 部影片，開始高速抽幀（每 {INTERVAL_SEC} 秒 1 張）...\n")

    for video_dir_name, img_dir_name in FOLDER_MAPPING.items():
        video_dir = base_dir / video_dir_name
        img_dir = base_dir / img_dir_name

        videos = [f for f in video_dir.iterdir() if f.is_file() and f.suffix.lower() in VALID_EXTENSIONS]
        if not videos:
            print(f"⚠️ [{video_dir_name}] 資料夾內沒有影片，跳過。\n")
            continue

        print(f"📂 正在處理 [{video_dir_name}] ➔ 輸出至 [{img_dir_name}]")
        saved_count_split = 0

        for video_file in videos:
            cap = cv2.VideoCapture(str(video_file))
            if not cap.isOpened():
                print(f"   ❌ 無法讀取影片：{video_file.name}")
                continue

            fps = cap.get(cv2.CAP_PROP_FPS)
            if fps <= 0:
                fps = 60.0
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            frame_step = max(1, int(round(fps * INTERVAL_SEC)))

            frame_idx = 0
            video_saved = 0
            video_stem = video_file.stem
            short_name = video_file.name if len(video_file.name) <= 15 else video_file.name[:12] + "..."
            start_time = time.time()

            while True:
                # 使用 grab() 快速推進影格，不進行完整影像解碼以大幅提速
                ret = cap.grab()
                if not ret:
                    break

                # 只有輪到要存檔的那一幀，才呼叫 retrieve() 解碼畫面
                if frame_idx % frame_step == 0:
                    ret_retrieve, frame = cap.retrieve()
                    if ret_retrieve and frame is not None:
                        out_name = f"{video_stem}_f{video_saved:04d}.jpg"
                        out_path = img_dir / out_name

                        success, encoded_img = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
                        if success:
                            encoded_img.tofile(str(out_path))
                            video_saved += 1
                            saved_count_split += 1

                frame_idx += 1

                # 每隔 15 幀更新一次終端機進度條，避免畫面閃爍與拖慢速度
                if frame_idx % 15 == 0 or frame_idx == total_frames:
                    print_progress(short_name, frame_idx, total_frames, video_saved, start_time)

            # 確保跑完單支影片時進度條停在 100% 並換行
            print_progress(short_name, total_frames, total_frames, video_saved, start_time)
            print(" ✅ 完成")
            cap.release()

        print(f"✨ [{img_dir_name}] 總計產出：{saved_count_split} 張圖資\n")

    print("🎉 全部影片切圖完成！圖片已分類存放於 dataset/images/ 下。")

if __name__ == "__main__":
    main()