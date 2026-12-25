import os
import gc
import cv2
import json
import math
import yaml
import torch
import shutil
import numpy as np
from pathlib import Path
from collections import deque, defaultdict
import matplotlib.pyplot as plt
from ultralytics import YOLO

# =====================================================================
# 📂 自動路徑定位（存於 yolohat/ExtractzScript/scripts_archive/）
# =====================================================================
SCRIPT_DIR = Path(__file__).resolve().parent       # yolohat/ExtractzScript/scripts_archive
EXTRACTZ_DIR = SCRIPT_DIR.parent                   # yolohat/ExtractzScript
PROJECT_ROOT = EXTRACTZ_DIR.parent                 # yolohat

# 1. 模型路徑（優先指向 RTX 5080 訓練好的 1280p 最佳權重）
MODEL_PATH = (
    PROJECT_ROOT
    / "RTX5080_results"
    / "report_metrics"
    / "4_rtx5080_highres_unfrozen"
    / "weights"
    / "best.pt"
)

# 2. 預設測試影片路徑（執行時若直接按 Enter 則使用此路徑）
DEFAULT_VIDEO_PATH = (
    EXTRACTZ_DIR
    / "report_results"
    / "demo_video"
    / "helmet_detection_demo"
    / "FT.MOV"
)

# 3. 輸出根目錄（每次擷取的片段都會在此底下建立獨立資料夾）
REPORT_ROOT = EXTRACTZ_DIR / "report_results" / "refined_segment_outputs"

# 4. 推論與影像增強設定（與你修改後的版本一致）
IMGSZ = 1280                # 高空極小目標可改為 1600 或 1920（RTX 5080 跑得動）
USE_CLAHE = False           # 若 .MOV 畫面發灰、逆光或對比不足，改為 True
TRACKER_INPUT_CONF = 0.10   # 送入 BoT-SORT 的最低門檻，必須 <= HELMET_KEEP_CONF

# =====================================================================
# 🛡️ 五層無人機「防晃動、時空先驗與防洗版」核心超參數
# =====================================================================
NO_HELMET_CONF = 0.25       # 未戴帽門檻（低門檻確保高空不漏抓）
HELMET_CONF = 0.50          # 已戴帽「初次確認」高門檻（過濾背景與桌面安全帽誤報）
CROSS_CLASS_IOU = 0.45      # 跨類別重疊去重門檻（先套用門檻再執行，避免互相抵銷）

# --- 安全帽時空連續性先驗（Spatiotemporal Prior）參數 ---
HELMET_KEEP_CONF = 0.22           # 已確認安全帽在下一幀周圍區域的「降階維持門檻」
HELMET_MEMORY_FRAMES = 3          # 先驗記憶保留幀數（涵蓋下一幀，並容忍最多 2 幀短暫失焦）
HELMET_PRIOR_RADIUS_SCALE = 2.2   # 搜尋半徑為上一幀安全帽框最大邊長的幾倍
HELMET_MIN_RADIUS_RATIO = 0.04    # 搜尋半徑最小下限（畫面寬度的 4%）
HELMET_MAX_PRIOR_STREAK = 45      # 連續靠低門檻維持的上限幀數
DRAW_PRIOR_ZONE = True            # 是否在最終輸出影片繪製淡青色先驗搜尋範圍圈

# --- 防晃動滑動視窗與防洗版參數 ---
WINDOW_SIZE = 15            # 時間滑動視窗長度（幀數）
VIOLATION_TRIGGER = 8       # 視窗內需累計 >= 8 幀未戴帽，才確認為真實違規
COOLDOWN_SEC = 30.0         # 同一人員 ID 告警冷卻時間（秒，防洗版）
GLOBAL_DEBOUNCE_SEC = 5.0   # 跨 ID 空間防抖時間（秒，防劇烈甩尾造成 ID 重置）
SPATIAL_DIST_RATIO = 0.15   # 跨 ID 空間距離判定比例（畫面寬度的 15% 內視為同位置）

# --- 模式 2 手動微調後重繪平滑設定 ---
USE_EMA_SMOOTH = True       # 是否啟用 EMA 框線座標平滑濾波（消除手拉方框像素抖動）
EMA_ALPHA = 0.55            # 平滑係數 (0.1~1.0)：越小越滑順，越大越貼近手拉原座標
AUTO_IOU_THRESH = 0.30      # 手動補框若忘記填 group_id，自動接續前一幀 ID 的 IoU 門檻

# =====================================================================
# 基礎工具函式（路徑處理、時間解析、中文路徑讀寫圖）
# =====================================================================
def clean_path_input(raw: str) -> Path:
    s = raw.strip()
    if s.startswith("& "):
        s = s[2:].strip()
    s = s.strip('"').strip("'")
    return Path(s).expanduser()

def parse_time_to_sec(text: str) -> float:
    text = text.strip()
    if ":" in text:
        parts = [float(p) for p in text.split(":")]
        if len(parts) == 2:
            return parts[0] * 60.0 + parts[1]
        if len(parts) == 3:
            return parts[0] * 3600.0 + parts[1] * 60.0 + parts[2]
    return float(text)

def format_time_tag(sec: float) -> str:
    total = int(round(sec))
    m, s = divmod(total, 60)
    return f"{m:02d}m{s:02d}s" if m > 0 else f"{s}s"

def imread_unicode(path: Path):
    data = np.fromfile(str(path), dtype=np.uint8)
    return cv2.imdecode(data, cv2.IMREAD_COLOR)

def imwrite_unicode(path: Path, img) -> bool:
    ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
    if ok:
        buf.tofile(str(path))
    return ok

def prompt_video_path(default_path: Path) -> Path:
    print("=" * 65)
    print("🎬 請輸入想要截取分析的影片路徑（可直接將檔案拖曳進視窗）")
    print(f"   若直接按 Enter，將使用預設影片：{default_path}")
    print("=" * 65)
    while True:
        raw_input = input("👉 請輸入影片路徑: ").strip()
        target = default_path if not raw_input else clean_path_input(raw_input)
        if target.exists() and target.is_file():
            return target.resolve()
        print(f"❌ 找不到影片檔案：{target}，請重新輸入。\n")

def prompt_time_range(video_duration: float) -> tuple[float, float]:
    print(f"\n⏱️ 影片總長度約 {video_duration:.1f} 秒（支援輸入秒數如 15，或 分:秒 如 0:15）")
    while True:
        try:
            raw_start = input("👉 請輸入開始時間 [直接按 Enter 從 0 秒開始]: ").strip()
            start_sec = 0.0 if not raw_start else parse_time_to_sec(raw_start)

            raw_end = input(f"👉 請輸入結束時間 [直接按 Enter 到結尾 {video_duration:.1f}s]: ").strip()
            end_sec = video_duration if not raw_end else parse_time_to_sec(raw_end)

            start_sec = max(0.0, start_sec)
            end_sec = min(video_duration, end_sec) if video_duration > 0 else end_sec

            if end_sec <= start_sec:
                print("❌ 結束時間必須大於開始時間，請重新輸入。\n")
                continue
            return start_sec, end_sec
        except ValueError:
            print("❌ 時間格式錯誤，請輸入數字秒數（如 12.5）或 分:秒（如 1:05）。\n")

# =====================================================================
# 影像增強、IoU、門檻後跨類別去重與安全帽時空先驗
# =====================================================================
def apply_clahe(frame):
    lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    l_eq = clahe.apply(l_ch)
    return cv2.cvtColor(cv2.merge((l_eq, a_ch, b_ch)), cv2.COLOR_LAB2BGR)

def compute_iou(box_a, box_b) -> float:
    x1 = max(box_a[0], box_b[0])
    y1 = max(box_a[1], box_b[1])
    x2 = min(box_a[2], box_b[2])
    y2 = min(box_a[3], box_b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, box_a[2] - box_a[0]) * max(0.0, box_a[3] - box_a[1])
    area_b = max(0.0, box_b[2] - box_b[0]) * max(0.0, box_b[3] - box_b[1])
    denom = area_a + area_b - inter
    return inter / denom if denom > 0 else 0.0

def resolve_cross_class_nms(candidates: list, iou_thresh: float = 0.45) -> list:
    sorted_dets = sorted(candidates, key=lambda d: d["conf"], reverse=True)
    kept = []
    for det in sorted_dets:
        if any(compute_iou(det["xyxy"], k["xyxy"]) >= iou_thresh for k in kept):
            continue
        kept.append(det)
    return kept

def match_helmet_prior(cx: float, cy: float, tid: int, anchors: list):
    best_anchor = None
    best_dist = float("inf")
    for anchor in anchors:
        if anchor["low_streak"] >= HELMET_MAX_PRIOR_STREAK:
            continue
        dist = math.hypot(cx - anchor["cx"], cy - anchor["cy"])
        same_id = (tid != -1 and anchor["tid"] == tid and dist <= anchor["radius"] * 1.5)
        in_radius = (dist <= anchor["radius"])
        if same_id or in_radius:
            if dist < best_dist:
                best_dist = dist
                best_anchor = anchor
    return best_anchor

def update_helmet_anchors(active_anchors: list, current_helmets: list, current_no_helmets: list) -> list:
    retained = []
    for old_a in active_anchors:
        revoked = any(
            (nh_tid != -1 and nh_tid == old_a["tid"])
            or math.hypot(nh_cx - old_a["cx"], nh_cy - old_a["cy"]) <= old_a["radius"] * 0.75
            for nh_cx, nh_cy, nh_tid in current_no_helmets
        )
        if revoked:
            continue

        replaced = any(
            (new_h["tid"] != -1 and new_h["tid"] == old_a["tid"])
            or math.hypot(new_h["cx"] - old_a["cx"], new_h["cy"] - old_a["cy"]) <= old_a["radius"]
            for new_h in current_helmets
        )
        if not replaced:
            retained.append(old_a)
    return retained + current_helmets

def create_drone_tracker_yaml(save_path: Path) -> Path:
    tracker_cfg = {
        "tracker_type": "botsort",
        "track_high_thresh": 0.25,
        "track_low_thresh": 0.10,
        "new_track_thresh": 0.20,
        "track_buffer": 60,
        "match_thresh": 0.85,
        "fuse_score": True,
        "gmc_method": "sparseOptFlow",
        "proximity_thresh": 0.5,
        "appearance_thresh": 0.25,
        "with_reid": False,
    }
    with open(save_path, "w", encoding="utf-8") as f:
        yaml.safe_dump(tracker_cfg, f, sort_keys=False)
    return save_path

# =====================================================================
# 報表圖表與教授摘要文字產生器（針對該輸出片段）
# =====================================================================
def generate_report_chart(
    save_path: Path,
    video_duration: float,
    raw_violation_frames: int,
    official_alerts: list,
    raw_timeline: list,
    reduction_rate: float,
):
    plt.rcParams["font.sans-serif"] = ["Microsoft JhengHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.2), dpi=200)
    fig.patch.set_facecolor("#FFFFFF")

    labels = ["原始逐幀偵測\n(無適配機制)", "導入無人機防晃動\n與防洗版機制"]
    counts = [raw_violation_frames, len(official_alerts)]
    colors = ["#E05A47", "#2B8A6E"]

    bars = ax1.bar(labels, counts, color=colors, width=0.48, edgecolor="#333333", linewidth=1.0)
    ax1.set_title("同段影片模擬告警觸發次數對比", fontsize=14, fontweight="bold", pad=14)
    ax1.set_ylabel("告警觸發次數 (次)", fontsize=12)
    ax1.grid(axis="y", linestyle="--", alpha=0.4)
    ax1.set_ylim(0, max(max(counts) * 1.25, 10))

    for bar, val in zip(bars, counts):
        ax1.text(
            bar.get_x() + bar.get_width() / 2,
            val + max(max(counts) * 0.03, 0.3),
            f"{val} 次",
            ha="center",
            va="bottom",
            fontsize=13,
            fontweight="bold",
            color="#222222",
        )

    if raw_violation_frames > 0:
        ax1.annotate(
            f"有效抑制 {reduction_rate:.1f}% 重複洗版！",
            xy=(1, len(official_alerts)),
            xytext=(0.55, max(counts) * 0.78),
            fontsize=12,
            fontweight="bold",
            color="#B8291E",
            ha="center",
            bbox=dict(boxstyle="round,pad=0.4", facecolor="#FFF3CD", edgecolor="#E0A800", lw=1.5),
            arrowprops=dict(arrowstyle="->", color="#B8291E", lw=2.0, connectionstyle="arc3,rad=-0.15"),
        )

    ax2.set_title("影片時間軸：逐幀閃爍偵測 vs. 系統正式告警點", fontsize=14, fontweight="bold", pad=14)
    ax2.set_xlabel("片段時間 (秒)", fontsize=12)
    ax2.set_xlim(0, max(video_duration, 1.0))
    ax2.set_ylim(0, 1.35)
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
                fontsize=9.5,
                fontweight="bold",
                color="#922B21",
            )

    ax2.legend(loc="lower right", fontsize=9.5, framealpha=0.92)
    plt.tight_layout()
    plt.savefig(str(save_path), dpi=200)
    plt.close()

def generate_professor_summary_txt(
    save_path: Path,
    meta: dict,
    total_frames: int,
    raw_violation_frames: int,
    suppressed_flicker: int,
    suppressed_cooldown: int,
    suppressed_id_switch: int,
    helmet_high_count: int,
    helmet_prior_rescued: int,
    official_alerts: list,
    reduction_rate: float,
):
    fps = float(meta["fps"])
    duration = total_frames / fps if fps > 0 else 0.0
    total_helmet = helmet_high_count + helmet_prior_rescued
    prior_ratio = (helmet_prior_rescued / total_helmet * 100.0) if total_helmet > 0 else 0.0

    lines = [
        "============================================================",
        "  無人機高空俯視角工安帽辨識：防晃動與防洗版機制實測報表",
        "============================================================",
        f"測試模型：{meta['model_name']} (推論解析度: {IMGSZ}p)",
        f"來源影片：{meta['video_name']} (截取區間: {meta['start_sec']:.1f}s ~ {meta['end_sec']:.1f}s)",
        f"輸出片段長度：{duration:.1f} 秒 (總幀數: {total_frames}, FPS: {fps:.1f})",
        "",
        "【一、核心適配技術配置】",
        "1. 動態視角補償：BoT-SORT 追蹤器 + 稀疏光流全局運動補償 (GMC: sparseOptFlow)，記憶緩衝設為 60 幀。",
        f"2. 非對稱雙門檻過濾：未戴帽 (no_helmet) >= {NO_HELMET_CONF} 保召回；已戴帽 (helmet) 初次確認 >= {HELMET_CONF} 抑誤報。",
        f"3. 時空遲滯動態降階門檻：確認戴帽目標後，於後續 {HELMET_MEMORY_FRAMES} 幀周圍鄰域內將安全帽門檻動態調降至 {HELMET_KEEP_CONF}。",
        f"4. 時間滑動視窗濾波：需於最近 {WINDOW_SIZE} 幀內累計 >= {VIOLATION_TRIGGER} 幀違規才成立，徹底過濾無人機晃動閃爍。",
        f"5. 雙重防洗版機制：單一 ID 冷卻 {COOLDOWN_SEC:.0f} 秒 + 跨 ID 空間距離防抖 {GLOBAL_DEBOUNCE_SEC:.0f} 秒。",
        "",
        "【二、量化對比結果】",
        f"- 原始逐幀偵測（無機制）會觸發之告警次數：{raw_violation_frames} 次",
        f"- 導入本機制後實際發送之有效告警次數：    {len(official_alerts)} 次",
        f"- 無效洗版 / 誤報總抑制率：               {reduction_rate:.1f}%",
        f"  ├── 滑動視窗攔截之短暫閃爍/確認中幀數： {suppressed_flicker} 幀",
        f"  ├── 單人冷卻期內攔截之重複告警幀數：    {suppressed_cooldown} 幀",
        f"  └── 空間防抖攔截之疑似 ID 重置幀數：    {suppressed_id_switch} 幀",
        f"- 時空動態降階門檻救回之安全帽偵測次數：  {helmet_prior_rescued} 次 (佔總安全帽偵測 {prior_ratio:.1f}%)",
        "",
        "【三、正式觸發之違規存證事件清單】",
    ]
    if not official_alerts:
        lines.append("（本輸出片段中未達正式違規觸發門檻）")
    else:
        for i, ev in enumerate(official_alerts, 1):
            lines.append(
                f"  事件 #{i} | 時間: {ev['time']:.2f}s (第 {ev['frame']} 幀) | 追蹤 ID: {ev['track_id']} "
                f"| 信心度: {ev['conf']:.2f} | 存證檔名: {ev['snapshot']}"
            )
    lines.append("============================================================")

    with open(save_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))

# =====================================================================
# 模式 1：僅針對指定時間範圍跑五層偵測，匯出 .jpg 與 X-AnyLabeling .json
# =====================================================================
def mode_1_export_segment():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"❌ 找不到 RTX 5080 模型權重檔：{MODEL_PATH}")

    video_path = prompt_video_path(DEFAULT_VIDEO_PATH)
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"❌ OpenCV 無法開啟影片（請確認編碼格式或檔案未損毀）：{video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    if not fps or math.isnan(fps) or fps <= 1.0:
        fps = 30.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_video_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    video_duration = total_video_frames / fps if total_video_frames > 0 else 0.0

    start_sec, end_sec = prompt_time_range(video_duration)
    start_frame = max(0, int(round(start_sec * fps)))
    end_frame = int(round(end_sec * fps))
    if total_video_frames > 0:
        end_frame = min(total_video_frames, end_frame)
    target_frames = max(1, end_frame - start_frame)

    seg_name = f"{video_path.stem}_{format_time_tag(start_sec)}_to_{format_time_tag(end_sec)}"
    output_dir = REPORT_ROOT / seg_name
    frames_dir = output_dir / "0_xanylabeling_frames"
    frames_dir.mkdir(parents=True, exist_ok=True)

    tracker_yaml = create_drone_tracker_yaml(output_dir / "drone_botsort.yaml")
    min_prior_radius_px = width * HELMET_MIN_RADIUS_RATIO

    model = YOLO(str(MODEL_PATH))
    use_half = torch.cuda.is_available()

    print("\n" + "=" * 65)
    print("🚀 [模式 1] 僅處理指定時間範圍並匯出 X-AnyLabeling 預標檔")
    print(f"   來源影片：{video_path.name} ({width}x{height} @ {fps:.1f} FPS)")
    print(f"   截取範圍：{start_sec:.1f}s ~ {end_sec:.1f}s（共約 {target_frames} 幀，其餘片段略過）")
    print(f"   推論設定：imgsz={IMGSZ}, CLAHE={USE_CLAHE}, tracker_conf={TRACKER_INPUT_CONF}")
    print(f"   輸出目錄：{output_dir}")
    print("=" * 65)

    # 直接跳轉至起始影格，完全不浪費時間跑其他片段
    if start_frame > 0:
        cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)

    confirmed_helmet_anchors = []
    exported_count = 0
    diag_high_h = 0
    diag_prior_h = 0
    diag_nh = 0

    while exported_count < target_frames:
        ret, frame = cap.read()
        if not ret:
            break
        exported_count += 1

        active_anchors = [
            a for a in confirmed_helmet_anchors
            if (exported_count - a["frame"]) <= HELMET_MEMORY_FRAMES
            and a["low_streak"] < HELMET_MAX_PRIOR_STREAK
        ]

        infer_frame = apply_clahe(frame) if USE_CLAHE else frame
        results = model.track(
            infer_frame,
            persist=True,
            tracker=str(tracker_yaml),
            imgsz=IMGSZ,
            conf=TRACKER_INPUT_CONF,
            iou=0.45,
            agnostic_nms=False,
            half=use_half,
            verbose=False,
        )

        boxes = results[0].boxes
        current_frame_helmets = []
        current_frame_no_helmets = []
        shapes = []

        if boxes is not None and len(boxes) > 0:
            xyxys = boxes.xyxy.cpu().numpy()
            clss = boxes.cls.cpu().numpy().astype(int)
            confs = boxes.conf.cpu().numpy()
            ids = boxes.id.cpu().numpy().astype(int) if boxes.id is not None else [-1] * len(boxes)

            passed_candidates = []
            for box_xyxy, cls_id, conf, tid in zip(xyxys, clss, confs, ids):
                x1f, y1f, x2f, y2f = box_xyxy
                cx, cy = (x1f + x2f) / 2.0, (y1f + y2f) / 2.0

                if cls_id == 0:  # helmet
                    if conf >= HELMET_CONF:
                        passed_candidates.append({
                            "xyxy": box_xyxy,
                            "cls_id": 0,
                            "conf": float(conf),
                            "tid": int(tid),
                            "via_prior": False,
                            "low_streak": 0,
                        })
                    elif conf >= HELMET_KEEP_CONF:
                        matched = match_helmet_prior(cx, cy, int(tid), active_anchors)
                        if matched is not None:
                            passed_candidates.append({
                                "xyxy": box_xyxy,
                                "cls_id": 0,
                                "conf": float(conf),
                                "tid": int(tid),
                                "via_prior": True,
                                "low_streak": matched["low_streak"] + 1,
                            })
                elif cls_id == 1:  # no_helmet
                    if conf >= NO_HELMET_CONF:
                        passed_candidates.append({
                            "xyxy": box_xyxy,
                            "cls_id": 1,
                            "conf": float(conf),
                            "tid": int(tid),
                            "via_prior": False,
                            "low_streak": 0,
                        })

            filtered_dets = resolve_cross_class_nms(passed_candidates, iou_thresh=CROSS_CLASS_IOU)

            for det in filtered_dets:
                x1f, y1f, x2f, y2f = [float(v) for v in det["xyxy"]]
                cls_id = det["cls_id"]
                conf = det["conf"]
                tid = det["tid"]
                cx, cy = (x1f + x2f) / 2.0, (y1f + y2f) / 2.0

                if cls_id == 0:
                    bw, bh = max(x2f - x1f, 1.0), max(y2f - y1f, 1.0)
                    radius = max(max(bw, bh) * HELMET_PRIOR_RADIUS_SCALE, min_prior_radius_px)
                    current_frame_helmets.append({
                        "cx": cx,
                        "cy": cy,
                        "radius": radius,
                        "tid": tid,
                        "frame": exported_count,
                        "low_streak": det["low_streak"],
                    })
                    if det["via_prior"]:
                        diag_prior_h += 1
                    else:
                        diag_high_h += 1
                else:
                    diag_nh += 1
                    current_frame_no_helmets.append((cx, cy, tid))

                shapes.append({
                    "label": "helmet" if cls_id == 0 else "no_helmet",
                    "score": round(conf, 4),
                    "points": [[round(x1f, 2), round(y1f, 2)], [round(x2f, 2), round(y2f, 2)]],
                    "group_id": None if tid == -1 else int(tid),
                    "description": "",
                    "difficult": False,
                    "shape_type": "rectangle",
                    "flags": {},
                    "attributes": {"via_prior": bool(det["via_prior"])},
                })

        confirmed_helmet_anchors = update_helmet_anchors(
            active_anchors, current_frame_helmets, current_frame_no_helmets
        )

        # 存出乾淨原圖與 X-AnyLabeling 格式 JSON
        img_name = f"frame_{exported_count:06d}.jpg"
        json_name = f"frame_{exported_count:06d}.json"
        imwrite_unicode(frames_dir / img_name, frame)

        ann_data = {
            "version": "2.3.6",
            "flags": {},
            "shapes": shapes,
            "imagePath": img_name,
            "imageData": None,
            "imageHeight": height,
            "imageWidth": width,
        }
        with open(frames_dir / json_name, "w", encoding="utf-8") as f:
            json.dump(ann_data, f, ensure_ascii=False, indent=2)

        if exported_count % 30 == 0 or exported_count == target_frames:
            print(f"   [匯出進度] {exported_count}/{target_frames} 幀 ({exported_count / target_frames * 100:.1f}%)")

    cap.release()
    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    meta = {
        "video_path": str(video_path),
        "video_name": video_path.name,
        "model_name": f"{MODEL_PATH.parent.parent.name}/{MODEL_PATH.name}",
        "fps": fps,
        "width": width,
        "height": height,
        "start_sec": start_sec,
        "end_sec": end_sec,
        "total_segment_frames": exported_count,
    }
    with open(output_dir / "segment_meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    print("\n" + "=" * 65)
    print(f"✅ [模式 1 完成] 已匯出 {exported_count} 幀（標準 Helmet: {diag_high_h} | 先驗救回 Helmet*: {diag_prior_h} | No-Helmet: {diag_nh}）")
    print("👉 接下來請打開 X-AnyLabeling 進行手動微調：")
    print(f"   1. File -> Open Dir -> 開啟資料夾：")
    print(f"      {frames_dir}")
    print("   2. 務必勾選 File -> Auto Save（自動存檔）")
    print("   3. 按 D/A 巡檢，按 Delete 刪誤報框、按 R 補漏抓框（補框忘了填 group_id 系統也會自動接軌）")
    print("   4. 改完後直接再跑一次本腳本，選「模式 2」按 Enter 就會輸出最終片段影片與報表！")
    print("=" * 65)

# =====================================================================
# 模式 2：讀取手動微調後的 JSON，直接輸出「該段時間範圍」的最終影片與報告
# =====================================================================
def find_latest_workspace() -> Path | None:
    if not REPORT_ROOT.exists():
        return None
    candidates = [
        p for p in REPORT_ROOT.iterdir()
        if p.is_dir() and (p / "segment_meta.json").exists()
    ]
    if not candidates:
        return None
    return max(candidates, key=lambda p: (p / "segment_meta.json").stat().st_mtime)

def mode_2_render_final_segment():
    latest = find_latest_workspace()
    print("\n" + "=" * 65)
    print("✨ [模式 2] 讀取 X-AnyLabeling 修改結果並輸出最終片段影片")
    if latest:
        print(f"   直接按 Enter 將自動使用最近一次匯出的資料夾：\n   {latest}")
    print("=" * 65)

    raw_dir = input("👉 請輸入工作資料夾路徑（或直接按 Enter 使用上方預設）: ").strip()
    if not raw_dir:
        if latest is None:
            raise FileNotFoundError("❌ 找不到任何已匯出的片段資料夾，請先執行模式 1。")
        output_dir = latest
    else:
        output_dir = clean_path_input(raw_dir).resolve()
        if output_dir.name == "0_xanylabeling_frames":
            output_dir = output_dir.parent

    meta_path = output_dir / "segment_meta.json"
    frames_dir = output_dir / "0_xanylabeling_frames"
    if not meta_path.exists() or not frames_dir.exists():
        raise FileNotFoundError(f"❌ 資料夾內找不到 segment_meta.json 或 0_xanylabeling_frames：{output_dir}")

    with open(meta_path, "r", encoding="utf-8") as f:
        meta = json.load(f)

    fps = float(meta["fps"])
    width = int(meta["width"])
    height = int(meta["height"])
    total_frames = int(meta["total_segment_frames"])
    spatial_thresh_px = width * SPATIAL_DIST_RATIO
    min_prior_radius_px = width * HELMET_MIN_RADIUS_RATIO

    snap_dir = output_dir / "3_alert_snapshots"
    if snap_dir.exists():
        shutil.rmtree(snap_dir)
    snap_dir.mkdir(parents=True, exist_ok=True)

    out_video_path = output_dir / "1_drone_hud_demo.mp4"
    tmp_video_path = REPORT_ROOT / "_tmp_final_segment.mp4"  # 純 ASCII 暫存避免中文路徑寫檔失敗
    out_chart_path = output_dir / "2_report_summary_chart.png"
    out_txt_path = output_dir / "4_professor_report_summary.txt"

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(tmp_video_path), fourcc, fps, (width, height))
    if not writer.isOpened():
        raise RuntimeError(f"❌ 無法建立輸出影片：{tmp_video_path}")

    # 狀態機、先驗圈視覺化、EMA 平滑與自動補 ID 狀態
    track_history = defaultdict(lambda: deque(maxlen=WINDOW_SIZE))
    last_alert_time = {}
    recent_global_alerts = []
    confirmed_helmet_anchors = []

    ema_boxes = {}
    last_seen_frame = {}
    prev_frame_tracks = []
    next_auto_id = 900

    diag_helmet_high_kept = 0
    diag_helmet_prior_rescued = 0
    diag_no_helmet_kept = 0
    raw_violation_frames = 0
    raw_timeline = []
    suppressed_flicker = 0
    suppressed_cooldown = 0
    suppressed_id_switch = 0
    official_alerts = []
    last_banner_time = -10.0

    print(f"⏳ 正在渲染最終片段（共 {total_frames} 幀，EMA平滑={USE_EMA_SMOOTH}）...")
    rendered = 0

    for frame_idx in range(1, total_frames + 1):
        img_path = frames_dir / f"frame_{frame_idx:06d}.jpg"
        json_path = frames_dir / f"frame_{frame_idx:06d}.json"
        if not img_path.exists():
            continue

        frame = imread_unicode(img_path)
        if frame is None:
            continue

        vid_time = frame_idx / fps
        clean_frame = frame.copy()
        frame_has_raw_violation = False

        # 更新本幀有效的安全帽先驗圈（用於畫面視覺化）
        active_anchors = [
            a for a in confirmed_helmet_anchors
            if (frame_idx - a["frame"]) <= HELMET_MEMORY_FRAMES
        ]
        if DRAW_PRIOR_ZONE and active_anchors:
            zone_overlay = frame.copy()
            for a in active_anchors:
                cv2.circle(
                    zone_overlay,
                    (int(a["cx"]), int(a["cy"])),
                    int(a["radius"]),
                    (220, 210, 60),
                    1,
                    lineType=cv2.LINE_AA,
                )
            cv2.addWeighted(zone_overlay, 0.45, frame, 0.55, 0, frame)

        # 讀取 X-AnyLabeling 編輯後的 JSON
        raw_dets = []
        if json_path.exists():
            with open(json_path, "r", encoding="utf-8") as f:
                ann = json.load(f)
            for sp in ann.get("shapes", []):
                lbl = str(sp.get("label", "")).strip().lower()
                if lbl == "helmet":
                    cls_id = 0
                elif lbl == "no_helmet":
                    cls_id = 1
                else:
                    continue

                pts = sp.get("points", [])
                if len(pts) < 2:
                    continue
                xs = [float(p[0]) for p in pts]
                ys = [float(p[1]) for p in pts]
                box = [min(xs), min(ys), max(xs), max(ys)]

                gid = sp.get("group_id")
                tid = int(gid) if gid is not None else None
                score = sp.get("score")
                conf = float(score) if score is not None else 0.95
                attrs = sp.get("attributes") or {}
                via_prior = bool(attrs.get("via_prior", False)) and (cls_id == 0) and (conf < HELMET_CONF)

                raw_dets.append({
                    "box": box,
                    "cls_id": cls_id,
                    "conf": conf,
                    "tid": tid,
                    "via_prior": via_prior,
                })

        # 幫手動補框時忘記填 group_id 的目標自動接續前一幀 ID
        used_tids = {d["tid"] for d in raw_dets if d["tid"] is not None}
        for d in raw_dets:
            if d["tid"] is not None:
                next_auto_id = max(next_auto_id, d["tid"] + 1)
                continue
            best_iou, best_tid = 0.0, None
            for pt in prev_frame_tracks:
                if pt["cls_id"] == d["cls_id"] and pt["tid"] not in used_tids:
                    iou = compute_iou(d["box"], pt["box"])
                    if iou > best_iou:
                        best_iou, best_tid = iou, pt["tid"]
            if best_iou >= AUTO_IOU_THRESH and best_tid is not None:
                d["tid"] = best_tid
                used_tids.add(best_tid)
            else:
                d["tid"] = next_auto_id
                used_tids.add(next_auto_id)
                next_auto_id += 1

        # 套用 EMA 座標平滑濾波，讓手動修正的框線移動更流暢
        cur_tracks_for_next = []
        current_frame_helmets = []
        current_frame_no_helmets = []

        for d in raw_dets:
            tid = d["tid"]
            cur_box = d["box"]
            if USE_EMA_SMOOTH and tid in ema_boxes and (frame_idx - last_seen_frame.get(tid, -999)) <= 5:
                pb = ema_boxes[tid]
                s_box = [EMA_ALPHA * cur_box[i] + (1.0 - EMA_ALPHA) * pb[i] for i in range(4)]
            else:
                s_box = cur_box

            ema_boxes[tid] = s_box
            last_seen_frame[tid] = frame_idx
            cur_tracks_for_next.append({"box": cur_box, "cls_id": d["cls_id"], "tid": tid})

            x1, y1, x2, y2 = [int(round(v)) for v in s_box]
            cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
            cls_id = d["cls_id"]
            conf = d["conf"]

            if cls_id == 0:  # helmet
                bw, bh = max(x2 - x1, 1), max(y2 - y1, 1)
                radius = max(max(bw, bh) * HELMET_PRIOR_RADIUS_SCALE, min_prior_radius_px)
                current_frame_helmets.append({
                    "cx": cx,
                    "cy": cy,
                    "radius": radius,
                    "tid": tid,
                    "frame": frame_idx,
                    "low_streak": 0,
                })

                track_history[tid].append(0)
                if d["via_prior"]:
                    diag_helmet_prior_rescued += 1
                    color = (200, 230, 60)
                    tag = "Helmet*"
                else:
                    diag_helmet_high_kept += 1
                    color = (46, 204, 113)
                    tag = "Helmet"

                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                cv2.putText(frame, f"ID:{tid} {tag} {conf:.2f}", (x1, max(y1 - 8, 20)), cv2.FONT_HERSHEY_SIMPLEX, 0.58, color, 2)

            elif cls_id == 1:  # no_helmet
                diag_no_helmet_kept += 1
                frame_has_raw_violation = True
                current_frame_no_helmets.append((cx, cy, tid))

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
                            snap_img = clean_frame.copy()
                            cv2.rectangle(snap_img, (x1, y1), (x2, y2), (0, 0, 255), 3)
                            cv2.putText(
                                snap_img,
                                f"VIOLATION ALERT #{alert_idx} | ID:{tid} | Conf:{conf:.2f} | Time:{vid_time:.1f}s",
                                (20, 40),
                                cv2.FONT_HERSHEY_SIMPLEX,
                                0.9,
                                (0, 0, 255),
                                2,
                            )
                            imwrite_unicode(snap_dir / snap_name, snap_img)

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

        prev_frame_tracks = cur_tracks_for_next
        confirmed_helmet_anchors = update_helmet_anchors(
            active_anchors, current_frame_helmets, current_frame_no_helmets
        )

        if frame_has_raw_violation:
            raw_violation_frames += 1
            raw_timeline.append(vid_time)

        # --- 左上角 HUD 狀態比較面板 ---
        overlay = frame.copy()
        cv2.rectangle(overlay, (15, 15), (495, 205), (20, 25, 30), -1)
        cv2.addWeighted(overlay, 0.72, frame, 0.28, 0, frame)

        cur_reduction = (1 - len(official_alerts) / raw_violation_frames) * 100.0 if raw_violation_frames > 0 else 0.0
        cv2.putText(frame, "DRONE ANTI-SHAKE & SPATIOTEMPORAL HUD", (28, 42), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (255, 220, 100), 2)
        cv2.putText(frame, f"Tracker: BoT-SORT (GMC) | imgsz={IMGSZ}", (28, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (220, 220, 220), 1)
        cv2.putText(frame, f"Raw Frame Alerts (No Filter): {raw_violation_frames}", (28, 100), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (100, 190, 255), 2)
        cv2.putText(frame, f"Official Alerts Sent:         {len(official_alerts)}", (28, 130), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (80, 240, 140), 2)
        cv2.putText(frame, f"Spam / Flicker Reduced:       {cur_reduction:.1f}%", (28, 160), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (120, 255, 255), 2)
        cv2.putText(frame, f"Helmet Prior Rescued (*):     {diag_helmet_prior_rescued}", (28, 190), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (200, 230, 60), 2)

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
        rendered += 1
        if rendered % 30 == 0 or frame_idx == total_frames:
            print(f"   [渲染進度] {rendered}/{total_frames} 幀 ({rendered / max(total_frames, 1) * 100:.1f}%)")

    writer.release()
    shutil.move(str(tmp_video_path), str(out_video_path))

    final_reduction = (1 - len(official_alerts) / raw_violation_frames) * 100.0 if raw_violation_frames > 0 else 0.0
    seg_duration = rendered / fps if fps > 0 else 0.0

    generate_report_chart(
        out_chart_path,
        seg_duration,
        raw_violation_frames,
        official_alerts,
        raw_timeline,
        final_reduction,
    )
    generate_professor_summary_txt(
        out_txt_path,
        meta,
        rendered,
        raw_violation_frames,
        suppressed_flicker,
        suppressed_cooldown,
        suppressed_id_switch,
        diag_helmet_high_kept,
        diag_helmet_prior_rescued,
        official_alerts,
        final_reduction,
    )

    print("\n" + "=" * 65)
    print("🎉 最終片段影片與完整報表已產出！")
    print(f"   📁 輸出目錄：{output_dir}")
    print(f"   1️⃣ 最終精修影片：      1_drone_hud_demo.mp4 ({seg_duration:.1f} 秒)")
    print("   2️⃣ 量化對比雙圖表：    2_report_summary_chart.png")
    print(f"   3️⃣ 違規存證截圖：      3_alert_snapshots/ (共 {len(official_alerts)} 張)")
    print("   4️⃣ 教授報告文字摘要：  4_professor_report_summary.txt")
    print(
        f"\n🔎 最終統計：標準 Helmet: {diag_helmet_high_kept} | 先驗救回 Helmet*: {diag_helmet_prior_rescued} | "
        f"No-Helmet: {diag_no_helmet_kept}"
    )
    print(f"📊 告警摘要：原始 {raw_violation_frames} 次 ➔ 壓制為 {len(official_alerts)} 次（抑制率 {final_reduction:.1f}%）")
    print("=" * 65)



# =====================================================================
# 主選單
# =====================================================================
def main():
    REPORT_ROOT.mkdir(parents=True, exist_ok=True)
    print("=" * 65)
    print("🛠️  無人機特定時間片段擷取 ＋ X-AnyLabeling 手動微調輸出管線")
    print("=" * 65)
    print("  [1] 模式 1：輸入影片與時間範圍 ➔ 跑五層偵測並匯出 X-AnyLabeling 預標檔")
    print("  [2] 模式 2：讀取手動微調結果 ➔ 直接輸出該片段的最終 HUD 影片與完整報表")
    choice = input("\n請選擇執行模式 (輸入1或2): ").strip()

    if choice == "1":
        mode_1_export_segment()
    elif choice == "2":
        mode_2_render_final_segment()
    else:
        print("❌ 請輸入1或2")