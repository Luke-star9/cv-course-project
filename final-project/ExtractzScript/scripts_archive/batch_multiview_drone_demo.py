import gc
import re
import sys
import cv2
import math
import yaml
import torch
import shutil
from pathlib import Path
from collections import deque, defaultdict
import matplotlib.pyplot as plt
from ultralytics import YOLO

# =====================================================================
# 📂 路徑與輸入設定（本檔位於 yolohat/ExtractzScript/scripts_archive/）
# =====================================================================
SCRIPT_DIR = Path(__file__).resolve().parent       # yolohat/ExtractzScript/scripts_archive
EXTRACTZ_DIR = SCRIPT_DIR.parent                   # yolohat/ExtractzScript
PROJECT_ROOT = EXTRACTZ_DIR.parent                 # yolohat

# 1. 模型路徑（RTX 5080 訓練好的 1280p 最佳權重）
MODEL_PATH = (
    PROJECT_ROOT
    / "RTX5080_results"
    / "report_metrics"
    / "4_rtx5080_highres_unfrozen"
    / "weights"
    / "best.pt"
)

# 2. 預設輸入影片資料夾（留空 "" 時，執行程式會請你直接輸入或拖曳資料夾路徑）
INPUT_VIDEO_DIR = ""

# 支援掃描的影片副檔名（自動不分大小寫比對）
VIDEO_EXTENSIONS = {".mp4", ".mov", ".avi", ".mkv", ".m4v"}

# 3. 批次報告根輸出目錄（會自動在底下建立對應輸入資料夾名稱的子目錄）
BASE_OUTPUT_DIR = EXTRACTZ_DIR / "report_results" / "multi_view_drone_report"

# 4. 推論解析度設定（若筆電 4GB VRAM 跑 1280 覺得太慢或顯存不足，可改為 960 或 640）
IMGSZ = 1280

# =====================================================================
# 🛡️ 四層無人機「防晃動與防洗版」核心超參數（維持不變）
# =====================================================================
NO_HELMET_CONF = 0.25       # 未戴帽門檻（低門檻保召回）
HELMET_CONF = 0.50          # 已戴帽門檻（高門檻濾誤報）

WINDOW_SIZE = 15            # 時間滑動視窗長度（幀數）
VIOLATION_TRIGGER = 8       # 視窗內需累計 >= 8 幀未戴帽才成立
COOLDOWN_SEC = 30.0         # 單一 ID 告警冷卻時間（秒）
GLOBAL_DEBOUNCE_SEC = 5.0   # 跨 ID 空間距離防抖時間（秒）
SPATIAL_DIST_RATIO = 0.15   # 跨 ID 空間距離判定比例（畫面寬度的 15%）

# =====================================================================
# 工具函式：取得輸入資料夾、掃描影片與生成追蹤設定檔
# =====================================================================
def get_input_folder() -> Path:
    raw_input = ""
    if len(sys.argv) > 1:
        raw_input = " ".join(sys.argv[1:])
    elif INPUT_VIDEO_DIR.strip():
        raw_input = INPUT_VIDEO_DIR
    else:
        print("=" * 65)
        raw_input = input("📂 請輸入影片資料夾路徑（可直接將資料夾拖曳到此視窗後按 Enter）：")

    # 清除拖曳進 cmd / PowerShell 時可能附帶的引號與前綴
    cleaned = raw_input.strip()
    if cleaned.startswith("& "):
        cleaned = cleaned[2:].strip()
    cleaned = cleaned.strip('"').strip("'")

    folder = Path(cleaned).expanduser().resolve()
    if not folder.exists() or not folder.is_dir():
        raise FileNotFoundError(f"❌ 找不到指定的資料夾：{folder}")
    return folder

def scan_videos_in_folder(folder: Path) -> list[Path]:
    videos = [
        p for p in sorted(folder.iterdir(), key=lambda x: x.name.lower())
        if p.is_file() and p.suffix.lower() in VIDEO_EXTENSIONS
    ]
    return videos

def make_hud_tag(video_stem: str, idx: int) -> str:
    # OpenCV putText 僅支援 ASCII，若檔名含中文則自動轉為安全英文標籤
    ascii_only = re.sub(r"[^A-Za-z0-9_\- ]+", "", video_stem).strip()
    if ascii_only:
        return ascii_only[:24].upper()
    return f"VIDEO #{idx:02d}"

def create_drone_tracker_yaml(save_path: Path) -> Path:
    tracker_cfg = {
        "tracker_type": "botsort",
        "track_high_thresh": 0.25,
        "track_low_thresh": 0.1,
        "new_track_thresh": 0.25,
        "track_buffer": 60,            # 60 幀記憶緩衝，容忍無人機晃動短暫模糊
        "match_thresh": 0.8,
        "fuse_score": True,
        "gmc_method": "sparseOptFlow", # 稀疏光流全局運動補償
        "proximity_thresh": 0.5,
        "appearance_thresh": 0.25,
        "with_reid": False,
    }
    with open(save_path, "w", encoding="utf-8") as f:
        yaml.safe_dump(tracker_cfg, f, sort_keys=False)
    return save_path

# =====================================================================
# 繪製單部影片的教授報告雙圖表 (PNG)
# =====================================================================
def generate_report_chart(
    save_path: Path,
    title_zh: str,
    video_duration: float,
    raw_violation_frames: int,
    official_alerts: list,
    raw_timeline: list,
    reduction_rate: float,
):
    plt.rcParams["font.sans-serif"] = ["Microsoft JhengHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.8, 5.4), dpi=200)
    fig.patch.set_facecolor("#FFFFFF")
    fig.suptitle(f"無人機防晃動與防洗版實測結果 — {title_zh}", fontsize=15, fontweight="bold", y=0.98)

    # --- 左圖：告警洗版次數前後對比 ---
    labels = ["原始逐幀偵測\n(無適配機制)", "導入防晃動\n與防洗版機制"]
    counts = [raw_violation_frames, len(official_alerts)]
    colors = ["#E05A47", "#2B8A6E"]

    bars = ax1.bar(labels, counts, color=colors, width=0.46, edgecolor="#333333", linewidth=1.0)
    ax1.set_title("告警觸發次數對比", fontsize=13, fontweight="bold", pad=12)
    ax1.set_ylabel("告警觸發次數 (次)", fontsize=11.5)
    ax1.grid(axis="y", linestyle="--", alpha=0.4)
    ax1.set_ylim(0, max(max(counts) * 1.28, 10))

    for bar, val in zip(bars, counts):
        ax1.text(
            bar.get_x() + bar.get_width() / 2,
            val + max(max(counts) * 0.03, 0.3),
            f"{val} 次",
            ha="center",
            va="bottom",
            fontsize=12.5,
            fontweight="bold",
            color="#222222",
        )

    if raw_violation_frames > 0:
        ax1.annotate(
            f"有效抑制 {reduction_rate:.1f}% 重複洗版！",
            xy=(1, len(official_alerts)),
            xytext=(0.55, max(counts) * 0.78),
            fontsize=11.5,
            fontweight="bold",
            color="#B8291E",
            ha="center",
            bbox=dict(boxstyle="round,pad=0.4", facecolor="#FFF3CD", edgecolor="#E0A800", lw=1.5),
            arrowprops=dict(arrowstyle="->", color="#B8291E", lw=2.0, connectionstyle="arc3,rad=-0.15"),
        )

    # --- 右圖：影片時間軸事件對比 ---
    ax2.set_title("影片時間軸：逐幀閃爍偵測 vs. 系統正式告警點", fontsize=13, fontweight="bold", pad=12)
    ax2.set_xlabel("影片時間 (秒)", fontsize=11.5)
    ax2.set_xlim(0, max(video_duration, 1.0))
    ax2.set_ylim(0, 1.38)
    ax2.set_yticks([0.35, 0.95])
    ax2.set_yticklabels(["原始逐幀偵測\n(無濾波)", "本系統正式告警\n(已存證)"], fontsize=11, fontweight="bold")
    ax2.grid(axis="x", linestyle="--", alpha=0.4)

    if raw_timeline:
        ax2.vlines(raw_timeline, 0.12, 0.58, color="#F39C12", alpha=0.55, linewidth=1.5, label="原始未戴帽偵測幀 (潛在洗版/閃爍)")

    if official_alerts:
        alert_times = [ev["time"] for ev in official_alerts]
        ax2.vlines(alert_times, 0.65, 1.05, color="#C0392B", linewidth=2.5)
        ax2.scatter(alert_times, [1.05] * len(alert_times), color="#C0392B", marker="*", s=220, zorder=5, label="正式確認告警 (已自動截圖)")
        for idx, ev in enumerate(official_alerts, 1):
            ax2.text(
                ev["time"],
                1.14,
                f"告警#{idx}\n({ev['time']:.1f}s, ID:{ev['track_id']})",
                ha="center",
                va="bottom",
                fontsize=9.0,
                fontweight="bold",
                color="#922B21",
            )

    ax2.legend(loc="lower right", fontsize=9.2, framealpha=0.92)
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    plt.savefig(str(save_path), dpi=200)
    plt.close()

# =====================================================================
# 產出單部影片的詳細文字報表 (TXT)
# =====================================================================
def generate_single_summary_txt(save_path: Path, stats: dict):
    lines = [
        "============================================================",
        f"  {stats['title_zh']} — 防晃動與防洗版實測報表",
        "============================================================",
        f"測試模型：{stats['model_name']} (推論解析度: {IMGSZ}p)",
        f"測試影片：{stats['video_name']} (長度: {stats['duration']:.1f} 秒, 總幀數: {stats['total_frames']}, FPS: {stats['fps']:.1f})",
        "",
        "【量化對比結果】",
        f"- 原始逐幀偵測（無機制）會觸發之告警次數：{stats['raw_violation_frames']} 次",
        f"- 導入本機制後實際發送之有效告警次數：    {stats['official_alert_count']} 次",
        f"- 無效洗版 / 誤報總抑制率：               {stats['reduction_rate']:.1f}%",
        f"  ├── 滑動視窗攔截之短暫閃爍/確認中幀數： {stats['suppressed_flicker']} 幀",
        f"  ├── 單人冷卻期內攔截之重複告警幀數：    {stats['suppressed_cooldown']} 幀",
        f"  └── 空間防抖攔截之疑似 ID 重置幀數：    {stats['suppressed_id_switch']} 幀",
        "",
        "【正式觸發之違規存證事件清單】",
    ]
    if not stats["official_alerts"]:
        lines.append("（本測試影片中未達正式違規觸發門檻）")
    else:
        for i, ev in enumerate(stats["official_alerts"], 1):
            lines.append(
                f"  事件 #{i} | 時間: {ev['time']:.2f}s (第 {ev['frame']} 幀) | 追蹤 ID: {ev['track_id']} "
                f"| 信心度: {ev['conf']:.2f} | 存證檔名: {ev['snapshot']}"
            )
    lines.append("============================================================")
    with open(save_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))

# =====================================================================
# 產出整個資料夾的批次總覽報表 (TXT)
# =====================================================================
def generate_batch_overview_txt(save_path: Path, input_folder: Path, all_stats: list[dict], failed_list: list[tuple[str, str]]):
    lines = [
        "============================================================",
        "  無人機防晃動與防洗版系統 — 批次資料夾實測總表",
        "============================================================",
        f"來源資料夾：{input_folder}",
        f"成功處理影片數：{len(all_stats)} 部",
        f"失敗/略過影片數：{len(failed_list)} 部",
        "",
        "【各影片實測量化摘要】",
    ]
    for i, st in enumerate(all_stats, 1):
        lines.append(
            f"{i:02d}. {st['video_name']} ({st['duration']:.1f}s) | "
            f"原始逐幀告警: {st['raw_violation_frames']} 次 ➔ 正式告警: {st['official_alert_count']} 次 | "
            f"抑制率: {st['reduction_rate']:.1f}% | 輸出資料夾: {st['folder_name']}/"
        )

    if failed_list:
        lines.append("")
        lines.append("【處理失敗清單】")
        for fname, err in failed_list:
            lines.append(f"- {fname}: {err}")

    lines.append("============================================================")
    with open(save_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))

# =====================================================================
# 核心函式：處理單一部影片並輸出獨立報告資料夾
# =====================================================================
def process_single_video(
    idx: int,
    video_path: Path,
    model_path: Path,
    output_dir: Path,
    tmp_dir: Path,
) -> dict:
    output_dir.mkdir(parents=True, exist_ok=True)
    snap_dir = output_dir / "3_alert_snapshots"
    snap_dir.mkdir(parents=True, exist_ok=True)

    title_zh = video_path.stem
    hud_tag = make_hud_tag(video_path.stem, idx)

    tracker_yaml = create_drone_tracker_yaml(output_dir / "drone_botsort.yaml")
    out_video_path = output_dir / "1_drone_hud_demo.mp4"
    tmp_video_path = tmp_dir / f"_tmp_hud_{idx:02d}.mp4"  # 純 ASCII 暫存路徑，避免 OpenCV 寫入中文路徑失敗
    out_chart_path = output_dir / "2_report_summary_chart.png"
    out_txt_path = output_dir / "4_professor_report_summary.txt"

    print("\n" + "=" * 65)
    print(f"🎬 [{idx:02d}] 正在處理：{video_path.name}")
    print(f"   來源影片：{video_path}")
    print(f"   輸出目錄：{output_dir}")
    print("=" * 65)

    # 每部影片重新建立乾淨的 YOLO 實例，確保 BoT-SORT 追蹤 ID 與光流歷史完全歸零
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    model = YOLO(str(model_path))

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        del model
        raise RuntimeError(f"無法開啟影片（請確認編碼是否為 H.264 或檔案未損毀）：{video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    if not fps or math.isnan(fps) or fps <= 1.0:
        fps = 30.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    spatial_thresh_px = width * SPATIAL_DIST_RATIO

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(tmp_video_path), fourcc, fps, (width, height))
    if not writer.isOpened():
        cap.release()
        del model
        raise RuntimeError(f"無法建立輸出影片檔：{tmp_video_path}")

    track_history = defaultdict(lambda: deque(maxlen=WINDOW_SIZE))
    last_alert_time = {}
    recent_global_alerts = []

    raw_violation_frames = 0
    raw_timeline = []
    suppressed_flicker = 0
    suppressed_cooldown = 0
    suppressed_id_switch = 0
    official_alerts = []
    last_banner_time = -10.0

    frame_idx = 0
    use_half = torch.cuda.is_available()

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frame_idx += 1
        vid_time = frame_idx / fps

        results = model.track(
            frame,
            persist=True,
            tracker=str(tracker_yaml),
            imgsz=IMGSZ,
            conf=NO_HELMET_CONF,
            iou=0.45,
            agnostic_nms=True,
            half=use_half,
            verbose=False,
        )

        clean_frame = frame.copy()
        frame_has_raw_violation = False

        boxes = results[0].boxes
        if boxes is not None and len(boxes) > 0:
            xyxys = boxes.xyxy.cpu().numpy()
            clss = boxes.cls.cpu().numpy().astype(int)
            confs = boxes.conf.cpu().numpy()
            ids = boxes.id.cpu().numpy().astype(int) if boxes.id is not None else [-1] * len(boxes)

            for (x1, y1, x2, y2), cls_id, conf, tid in zip(xyxys, clss, confs, ids):
                x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
                cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0

                if cls_id == 0:  # helmet
                    if conf < HELMET_CONF:
                        continue
                    if tid != -1:
                        track_history[tid].append(0)
                    cv2.rectangle(frame, (x1, y1), (x2, y2), (46, 204, 113), 2)
                    label = f"ID:{tid} Helmet {conf:.2f}" if tid != -1 else f"Helmet {conf:.2f}"
                    cv2.putText(frame, label, (x1, max(y1 - 8, 20)), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (46, 204, 113), 2)

                elif cls_id == 1:  # no_helmet
                    frame_has_raw_violation = True
                    if tid == -1:
                        suppressed_flicker += 1
                        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 180, 255), 2)
                        continue

                    track_history[tid].append(1)
                    viol_count = sum(track_history[tid])

                    if viol_count < VIOLATION_TRIGGER:
                        suppressed_flicker += 1
                        color = (0, 180, 255)
                        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                        cv2.putText(
                            frame,
                            f"ID:{tid} Verifying [{viol_count}/{VIOLATION_TRIGGER}]",
                            (x1, max(y1 - 16, 22)),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.55,
                            color,
                            2,
                        )
                        bar_w = max(x2 - x1, 60)
                        fill_w = int(bar_w * (viol_count / VIOLATION_TRIGGER))
                        cv2.rectangle(frame, (x1, max(y1 - 10, 2)), (x1 + bar_w, max(y1 - 4, 8)), (60, 60, 60), -1)
                        cv2.rectangle(frame, (x1, max(y1 - 10, 2)), (x1 + fill_w, max(y1 - 4, 8)), color, -1)
                    else:
                        prev_time = last_alert_time.get(tid, -9999.0)
                        rem_cd = COOLDOWN_SEC - (vid_time - prev_time)

                        if rem_cd > 0:
                            suppressed_cooldown += 1
                            color = (0, 0, 230)
                            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                            cv2.putText(
                                frame,
                                f"ID:{tid} NO HELMET (CD: {rem_cd:.0f}s)",
                                (x1, max(y1 - 8, 20)),
                                cv2.FONT_HERSHEY_SIMPLEX,
                                0.58,
                                color,
                                2,
                            )
                        else:
                            is_id_switch_dup = False
                            for a_time, ax, ay in recent_global_alerts:
                                if (vid_time - a_time) <= GLOBAL_DEBOUNCE_SEC and math.hypot(cx - ax, cy - ay) <= spatial_thresh_px:
                                    is_id_switch_dup = True
                                    last_alert_time[tid] = a_time
                                    break

                            if is_id_switch_dup:
                                suppressed_id_switch += 1
                                color = (0, 0, 230)
                                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                                cv2.putText(
                                    frame,
                                    f"ID:{tid} MERGED (Anti-ID-Switch)",
                                    (x1, max(y1 - 8, 20)),
                                    cv2.FONT_HERSHEY_SIMPLEX,
                                    0.55,
                                    color,
                                    2,
                                )
                            else:
                                last_alert_time[tid] = vid_time
                                recent_global_alerts.append((vid_time, cx, cy))
                                last_banner_time = vid_time

                                alert_idx = len(official_alerts) + 1
                                snap_name = f"alert_{alert_idx:02d}_t{vid_time:.1f}s_ID{tid}.jpg"
                                snap_path = snap_dir / snap_name

                                snap_img = clean_frame.copy()
                                cv2.rectangle(snap_img, (x1, y1), (x2, y2), (0, 0, 255), 3)
                                cv2.putText(
                                    snap_img,
                                    f"[{hud_tag}] ALERT #{alert_idx} | ID:{tid} | Conf:{conf:.2f} | Time:{vid_time:.1f}s",
                                    (20, 40),
                                    cv2.FONT_HERSHEY_SIMPLEX,
                                    0.85,
                                    (0, 0, 255),
                                    2,
                                )
                                cv2.imencode(".jpg", snap_img)[1].tofile(str(snap_path))

                                official_alerts.append({
                                    "time": vid_time,
                                    "frame": frame_idx,
                                    "track_id": tid,
                                    "conf": float(conf),
                                    "snapshot": snap_name,
                                })

                                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255), 3)
                                cv2.putText(
                                    frame,
                                    f"ID:{tid} ALERT TRIGGERED!",
                                    (x1, max(y1 - 8, 20)),
                                    cv2.FONT_HERSHEY_SIMPLEX,
                                    0.65,
                                    (0, 0, 255),
                                    2,
                                )

        if frame_has_raw_violation:
            raw_violation_frames += 1
            raw_timeline.append(vid_time)

        # --- 左上角 HUD 狀態面板 ---
        overlay = frame.copy()
        cv2.rectangle(overlay, (15, 15), (490, 185), (20, 25, 30), -1)
        cv2.addWeighted(overlay, 0.72, frame, 0.28, 0, frame)

        cur_reduction = (1 - len(official_alerts) / raw_violation_frames) * 100.0 if raw_violation_frames > 0 else 0.0
        cv2.putText(frame, f"DRONE HUD | {hud_tag}", (28, 42), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 220, 100), 2)
        cv2.putText(frame, "Tracker: BoT-SORT (GMC: sparseOptFlow)", (28, 72), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (220, 220, 220), 1)
        cv2.putText(frame, f"Raw Frame Alerts (No Filter): {raw_violation_frames}", (28, 104), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (100, 190, 255), 2)
        cv2.putText(frame, f"Official Alerts Sent:         {len(official_alerts)}", (28, 136), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (80, 240, 140), 2)
        cv2.putText(frame, f"Spam / Flicker Reduced:       {cur_reduction:.1f}%", (28, 168), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (120, 255, 255), 2)

        if (vid_time - last_banner_time) <= 1.5:
            cv2.rectangle(frame, (0, height - 50), (width, height), (0, 0, 200), -1)
            cv2.putText(
                frame,
                "[ALERT TRIGGERED] Violation Confirmed & Snapshot Saved! (Ready for LINE Push)",
                (25, height - 16),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.75,
                (255, 255, 255),
                2,
            )

        writer.write(frame)
        if frame_idx % 50 == 0 or (total_frames > 0 and frame_idx == total_frames):
            pct = (frame_idx / total_frames * 100.0) if total_frames > 0 else 0.0
            print(f"   進度: {frame_idx}/{total_frames} 幀 ({pct:.1f}%)")

    cap.release()
    writer.release()

    # 將暫存影片移至最終報告資料夾
    shutil.move(str(tmp_video_path), str(out_video_path))

    # 釋放該次模型與 GPU 顯存
    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    actual_frames = frame_idx
    video_duration = actual_frames / fps
    final_reduction = (1 - len(official_alerts) / raw_violation_frames) * 100.0 if raw_violation_frames > 0 else 0.0

    stats = {
        "title_zh": title_zh,
        "folder_name": output_dir.name,
        "model_name": f"{model_path.parent.parent.name}/{model_path.name}",
        "video_name": video_path.name,
        "total_frames": actual_frames,
        "fps": fps,
        "duration": video_duration,
        "raw_violation_frames": raw_violation_frames,
        "official_alert_count": len(official_alerts),
        "reduction_rate": final_reduction,
        "suppressed_flicker": suppressed_flicker,
        "suppressed_cooldown": suppressed_cooldown,
        "suppressed_id_switch": suppressed_id_switch,
        "official_alerts": official_alerts,
    }

    generate_report_chart(
        out_chart_path,
        title_zh,
        video_duration,
        raw_violation_frames,
        official_alerts,
        raw_timeline,
        final_reduction,
    )
    generate_single_summary_txt(out_txt_path, stats)

    print(f"✅ 完成【{video_path.name}】：原始 {raw_violation_frames} 次 ➔ 系統壓制為 {len(official_alerts)} 次 (抑制率 {final_reduction:.1f}%)")
    return stats

# =====================================================================
# 主程式：掃描指定資料夾內的所有影片並逐部產出報告
# =====================================================================
def main():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"❌ 找不到 RTX 5080 模型權重檔：{MODEL_PATH}")

    input_folder = get_input_folder()
    video_files = scan_videos_in_folder(input_folder)

    if not video_files:
        exts = ", ".join(sorted(VIDEO_EXTENSIONS))
        raise FileNotFoundError(f"❌ 資料夾內找不到任何影片檔（支援格式：{exts}）：{input_folder}")

    batch_out_dir = BASE_OUTPUT_DIR / input_folder.name
    batch_out_dir.mkdir(parents=True, exist_ok=True)
    BASE_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("\n" + "=" * 65)
    print("🚀 批次資料夾無人機驗證腳本啟動")
    print(f"📂 來源資料夾：{input_folder}")
    print(f"🎞️ 偵測到影片：共 {len(video_files)} 部")
    for i, vf in enumerate(video_files, 1):
        print(f"   {i:02d}. {vf.name}")
    print(f"📦 模型權重：{MODEL_PATH}")
    print(f"📁 輸出總目錄：{batch_out_dir}")
    print(f"💻 運算裝置：{'CUDA (' + torch.cuda.get_device_name(0) + ')' if torch.cuda.is_available() else 'CPU'}")
    print("=" * 65)

    all_stats = []
    failed_list = []

    for idx, vpath in enumerate(video_files, 1):
        sub_out_dir = batch_out_dir / f"{idx:02d}_{vpath.stem}_report"
        try:
            stats = process_single_video(idx, vpath, MODEL_PATH, sub_out_dir, BASE_OUTPUT_DIR)
            all_stats.append(stats)
        except Exception as e:
            print(f"❌ 處理【{vpath.name}】失敗，自動略過並繼續下一部：{e}")
            failed_list.append((vpath.name, str(e)))
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    overview_txt = batch_out_dir / "0_batch_summary_report.txt"
    generate_batch_overview_txt(overview_txt, input_folder, all_stats, failed_list)

    print("\n" + "=" * 65)
    print(f"🎉 批次處理完成！（成功 {len(all_stats)} 部 / 失敗 {len(failed_list)} 部）")
    print(f"   📁 輸出位置：{batch_out_dir}")
    print("   📝 總覽報表：0_batch_summary_report.txt")
    for st in all_stats:
        print(f"   📂 {st['folder_name']}/ (含 1_drone_hud_demo.mp4、圖表、存證截圖、報表)")
    print("=" * 65)

if __name__ == "__main__":
    main()