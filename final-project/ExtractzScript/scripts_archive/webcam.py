import time
import platform
from pathlib import Path
import cv2
import torch
from ultralytics import YOLO

def get_model_path():
    """
    在終端機詢問使用者要載入的模型權重，並指向 ExtractzScript/models/ 目錄。
    """
    base_dir = Path(__file__).resolve().parent.parent
    models_dir = base_dir / "models"

    options = {
        "1": "baseline_v1.pt",
        "2": "baseline_v2.pt",
        "3": "best_finetuned.pt"
    }

    print("\n================= 選擇 YOLO 模型權重 =================")
    print("  1. baseline_v1.pt (微調前基準模型)")
    print("  2. baseline_v2.pt (基準模型的V2版)")
    print("  3. best_finetuned.pt (微調後最佳模型)")
    print("======================================================")

    while True:
        choice = input("請輸入要使用的模型編號 (1~3): ").strip()
        if choice in options:
            model_name = options[choice]
            model_path = models_dir / model_name
            if model_path.exists():
                print(f"[資訊] 已選擇模型檔案: {model_path}")
                return str(model_path)
            else:
                print(f"[錯誤] 找不到模型檔案: {model_path}，請確認檔案是否位於 models 資料夾內！")
                return None
        else:
            print("[警告] 輸入無效，請輸入 1 或 2。")

def main():
    # 1. 選擇並檢查模型路徑
    model_path = get_model_path()
    if model_path is None:
        return

    # 2. 檢查並設定 CUDA 硬體加速
    use_cuda = torch.cuda.is_available()
    if use_cuda:
        device = 0
        use_half = True  # 開啟 FP16 半精度加速
        gpu_name = torch.cuda.get_device_name(0)
        print(f"[成功] 已啟用 CUDA GPU 加速: {gpu_name} (FP16 半精度模式)")
    else:
        device = "cpu"
        use_half = False
        gpu_name = "CPU"
        print("[警告] 未偵測到 CUDA，將使用 CPU 執行推論。")

    # 3. 載入 YOLO 模型
    model = YOLO(model_path)

    # 4. 開啟 Webcam (Windows 使用 CAP_DSHOW 可大幅加快鏡頭啟動速度)
    cam_index = 1
    if platform.system() == "Windows":
        cap = cv2.VideoCapture(cam_index, cv2.CAP_DSHOW)
    else:
        cap = cv2.VideoCapture(cam_index)

    if not cap.isOpened():
        print(f"[錯誤] 無法開啟編號 {cam_index} 的 Webcam，請確認鏡頭是否連接正常。")
        return

    # 設定 Webcam 解析度 (1280x720)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    print("[資訊] 開始即時偵測！請在視窗上按下 'q' 或 'ESC' 鍵結束程式。")

    prev_time = time.time()

    while True:
        ret, frame = cap.read()
        if not ret:
            print("[錯誤] 無法讀取 Webcam 畫面。")
            break

        # 5. 執行 YOLO GPU 推論
        results = model.predict(
            source=frame,
            conf=0.5,       # 信心度門檻 (50%)
            imgsz=640,      # 推論影像尺寸 (與訓練時設定一致)
            device=device,  # 指定 GPU (0)
            half=use_half,  # 啟用 FP16 加速
            verbose=False   # 關閉終端機每幀刷屏輸出
        )

        result = results[0]
        annotated_frame = result.plot()

        # 6. 統計偵測到的類別數量 (hat, helmet, no_helmet)
        counts = {"helmet": 0, "hat": 0, "no_helmet": 0}
        if result.boxes is not None and len(result.boxes) > 0:
            for cls_id in result.boxes.cls.int().tolist():
                cls_name = result.names.get(cls_id, "")
                if cls_name in counts:
                    counts[cls_name] += 1

        # 7. 計算即時 FPS
        curr_time = time.time()
        fps = 1.0 / max(curr_time - prev_time, 1e-6)
        prev_time = curr_time

        # 8. 在畫面左上角繪製狀態資訊看板
        info_text = f"FPS: {fps:.1f} | Device: {gpu_name}"
        count_text = f"Helmet: {counts['helmet']} | Hat: {counts['hat']} | No Helmet: {counts['no_helmet']}"

        cv2.rectangle(annotated_frame, (10, 10), (520, 85), (0, 0, 0), -1)
        cv2.putText(annotated_frame, info_text, (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        cv2.putText(annotated_frame, count_text, (20, 72),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)

        # 若偵測到未戴安全帽或僅戴一般帽子，顯示醒目提示
        if counts["no_helmet"] > 0 or counts["hat"] > 0:
            cv2.putText(annotated_frame, "WARNING: HARDHAT REQUIRED!", (20, 125),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 3)

        # 顯示即時視窗
        cv2.imshow("Hardhat or Hat - YOLO11 CUDA Realtime Detection", annotated_frame)

        # 按下 'q' 或 ESC (27) 退出
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q") or key == 27:
            break

    cap.release()
    cv2.destroyAllWindows()
    print("[資訊] 程式已正常結束。")

if __name__ == "__main__":
    main()