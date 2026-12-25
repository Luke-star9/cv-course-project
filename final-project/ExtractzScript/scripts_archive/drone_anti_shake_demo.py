import os
import cv2
import math
import yaml
import torch
from pathlib import Path
from collections import deque, defaultdict
import matplotlib.pyplot as plt
from ultralytics import YOLO

# =====================================================================
# 📂 自動路徑定位（基於 scripts_archive/drone_anti_shake_demo.py 位置推算）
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

# 3. 推論與影像增強設定（不動權重下的關鍵調優區）
IMGSZ = 1280                # 高空極小目標建議改為 1600 或 1920（RTX 5080 跑得動）
USE_CLAHE = False           # 若 .MOV 畫面發灰、逆光或對比不足，改為 True
TRACKER_INPUT_CONF = 0.10   # 送入 BoT-SORT 的最低門檻，必須 <= HELMET_KEEP_CONF

# =====================================================================
# 🛡️ 五層無人機「防晃動、時空先驗與防洗版」核心超參數
# =====================================================================
NO_HELMET_CONF = 0.25       # 未戴帽門檻（低門檻確保高空不漏抓）
HELMET_CONF = 0.50          # 已戴帽「初次確認」高門檻（過濾背景與桌面安全帽誤報）
CROSS_CLASS_IOU = 0.45      # 跨類別重疊去重門檻（先套用門檻再執行，避免互相抵銷）

# --- 新增：安全帽時空連續性先驗（Spatiotemporal Prior）參數 ---
HELMET_KEEP_CONF = 0.22           # 已確認安全帽在下一幀周圍區域的「降階維持門檻」
HELMET_MEMORY_FRAMES = 3          # 先驗記憶保留幀數（涵蓋下一幀，並容忍最多 2 幀短暫失焦）
HELMET_PRIOR_RADIUS_SCALE = 2.2   # 搜尋半徑為上一幀安全帽框最大邊長的幾倍
HELMET_MIN_RADIUS_RATIO = 0.04    # 搜尋半徑最小下限（畫面寬度的 4%，防止小目標因機身晃動跑出圈外）
HELMET_MAX_PRIOR_STREAK = 45      # 連續靠低門檻維持的上限幀數（防止靜態背景誤報永久鎖死）
DRAW_PRIOR_ZONE = True            # 是否在輸出影片上繪製淡青色先驗搜尋範圍圈（方便觀察與簡報展示）

# --- 防晃動滑動視窗與防洗版參數 ---
WINDOW_SIZE = 15            # 時間滑動視窗長度（幀數）
VIOLATION_TRIGGER = 8       # 視窗內需累計 >= 8 幀未戴帽，才確認為真實違規（防晃動閃爍）
COOLDOWN_SEC = 30.0         # 同一人員 ID 告警冷卻時間（秒，防洗版）
GLOBAL_DEBOUNCE_SEC = 5.0   # 跨 ID 空間防抖時間（秒，防劇烈甩尾造成 ID 重置重複告警）
SPATIAL_DIST_RATIO = 0.15   # 跨 ID 空間距離判定比例（畫面寬度的 15% 內視為同位置）

# =====================================================================
# 工具函式：啟動時詢問要分析的影片路徑
# =====================================================================
def prompt_video_path(default_path: Path) -> Path:
    print("=" * 60)
    print("🎬 請輸入想要分析的影片路徑（可直接把檔案拖曳到視窗）")
    print(f"   若直接按 Enter，將使用預設影片：{default_path}")
    print("=" * 60)

    while True:
        raw_input = input("👉 請輸入影片路徑: ").strip()
        if not raw_input:
            target = default_path
        else:
            cleaned = raw_input
            if cleaned.startswith("& "):
                cleaned = cleaned[2:].strip()
            cleaned = cleaned.strip('"').strip("'")
            target = Path(cleaned)

        if target.exists() and target.is_file():
            return target.resolve()

        print(f"❌ 找不到影片檔案：{target}")
        print("   請重新確認路徑後再輸入一次（或按 Ctrl+C 結束）。\n")

# =====================================================================
# 工具函式：輕量 CLAHE 對比度增強（改善高空逆光與 .MOV 發灰）
# =====================================================================
def apply_clahe(frame):
    lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    l_eq = clahe.apply(l_ch)
    return cv2.cvtColor(cv2.merge((l_eq, a_ch, b_ch)), cv2.COLOR_LAB2BGR)

# =====================================================================
# 工具函式：IoU 與「門檻後」跨類別去重
# =====================================================================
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
    """
    在各自套用門檻（含安全帽時空降階門檻）後，再針對重疊框按信心度由高到低去重。
    若工人脫帽使 no_helmet 分數高於降階後的 helmet，no_helmet 會正確勝出。
    """
    sorted_dets = sorted(candidates, key=lambda d: d["conf"], reverse=True)
    kept = []
    for det in sorted_dets:
        if any(compute_iou(det["xyxy"], k["xyxy"]) >= iou_thresh for k in kept):
            continue
        kept.append(det)
    return kept

# =====================================================================
# 工具函式：安全帽時空連續性先驗比對（確認是否位於已確認安全帽的下一幀鄰域）
# =====================================================================
def match_helmet_prior(cx: float, cy: float, tid: int, anchors: list):
    """
    檢查候選安全帽是否與上一幀（或記憶視窗內）已確認的安全帽相符：
    1. 相同 Track ID（優先）
    2. 位於任一已確認安全帽的自適應空間半徑內（取距離最近者）
    回傳命中的 anchor dict，若無命中則回傳 None。
    """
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

# =====================================================================
# 工具函式：自動生成無人機專用 BoT-SORT 追蹤設定檔 (開啟 GMC 全局運動補償)
# =====================================================================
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
# 繪製教授報告專用：量化對比與時間軸圖表 (PNG)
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
    ax2.set_xlabel("影片時間 (秒)", fontsize=12)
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

# =====================================================================
# 產出可直接複製交差的教授報告文字檔 (TXT)
# =====================================================================
def generate_professor_summary_txt(
    save_path: Path,
    model_path: Path,
    video_path: Path,
    total_frames: int,
    fps: float,
    raw_violation_frames: int,
    suppressed_flicker: int,
    suppressed_cooldown: int,
    suppressed_id_switch: int,
    helmet_high_count: int,
    helmet_prior_rescued: int,
    official_alerts: list,
    reduction_rate: float,
):
    duration = total_frames / fps if fps > 0 else 0
    total_helmet = helmet_high_count + helmet_prior_rescued
    prior_ratio = (helmet_prior_rescued / total_helmet * 100.0) if total_helmet > 0 else 0.0

    lines = [
        "============================================================",
        "  無人機高空俯視角工安帽辨識：防晃動與防洗版機制實測報表",
        "============================================================",
        f"測試模型：{model_path.parent.parent.name}/{model_path.name} (推論解析度: {IMGSZ}p)",
        f"測試影片：{video_path.name} (長度: {duration:.1f} 秒, 總幀數: {total_frames}, FPS: {fps:.1f})",
        "",
        "【一、核心適配技術配置】",
        "1. 動態視角補償：BoT-SORT 追蹤器 + 稀疏光流全局運動補償 (GMC: sparseOptFlow)，記憶緩衝設為 60 幀。",
        f"2. 非對稱雙門檻過濾：未戴帽 (no_helmet) >= {NO_HELMET_CONF} 保召回；已戴帽 (helmet) 初次確認 >= {HELMET_CONF} 抑誤報。",
        f"3. 時空遲滯動態降階門檻：確認戴帽目標後，於後續 {HELMET_MEMORY_FRAMES} 幀周圍鄰域內將安全帽門檻動態調降至 {HELMET_KEEP_CONF}，利用移動連續性維持穩定偵測，且脫帽時即時解除。",
        f"4. 時間滑動視窗濾波：需於最近 {WINDOW_SIZE} 幀內累計 >= {VIOLATION_TRIGGER} 幀違規才成立，徹底過濾無人機晃動閃爍。",
        f"5. 雙重防洗版機制：單一 ID 冷卻 {COOLDOWN_SEC:.0f} 秒 + 跨 ID 空間距離防抖 {GLOBAL_DEBOUNCE_SEC:.0f} 秒。",
        "",
        "【二、量化對比結果（可直接貼進本週進度報告）】",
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
        lines.append("（本測試影片中未達正式違規觸發門檻）")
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
# 主程式執行流程
# =====================================================================
def main():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"❌ 找不到 RTX 5080 模型權重檔：{MODEL_PATH}")

    video_path = prompt_video_path(DEFAULT_VIDEO_PATH)

    output_dir = EXTRACTZ_DIR / "report_results" / f"drone_anti_shake_{video_path.stem}"
    output_dir.mkdir(parents=True, exist_ok=True)
    snap_dir = output_dir / "3_alert_snapshots"
    snap_dir.mkdir(parents=True, exist_ok=True)

    tracker_yaml = create_drone_tracker_yaml(output_dir / "drone_botsort.yaml")
    out_video_path = output_dir / "1_drone_hud_demo.mp4"
    out_chart_path = output_dir / "2_report_summary_chart.png"
    out_txt_path = output_dir / "4_professor_report_summary.txt"

    model = YOLO(str(MODEL_PATH))

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"❌ OpenCV 無法開啟影片（請檢查編碼格式或檔案是否損毀）：{video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    spatial_thresh_px = width * SPATIAL_DIST_RATIO
    min_prior_radius_px = width * HELMET_MIN_RADIUS_RATIO

    print("=" * 60)
    print(f"🚀 載入模型: {MODEL_PATH}")
    print(f"🏷️ 模型類別對照 (請確認 0=helmet, 1=no_helmet): {model.names}")
    print(f"🎬 測試影片: {video_path} ({width}x{height}, {fps:.1f} FPS, {total_frames} 幀)")
    print(f"⚙️ 推論設定: imgsz={IMGSZ}, CLAHE={USE_CLAHE}, tracker_conf={TRACKER_INPUT_CONF}")
    print(f"🧲 安全帽時空先驗: 初次>={HELMET_CONF} ➔ 鄰域維持>={HELMET_KEEP_CONF} (記憶 {HELMET_MEMORY_FRAMES} 幀)")
    print(f"📁 輸出目錄: {output_dir}")
    print(f"💻 運算裝置: {'CUDA (' + torch.cuda.get_device_name(0) + ')' if torch.cuda.is_available() else 'CPU'}")
    print("=" * 60)

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(out_video_path), fourcc, fps, (width, height))

    # --- 狀態追蹤與診斷變數 ---
    track_history = defaultdict(lambda: deque(maxlen=WINDOW_SIZE))
    last_alert_time = {}
    recent_global_alerts = []
    confirmed_helmet_anchors = []  # 儲存最近已確認安全帽的空間與 ID 先驗記憶

    diag_total_boxes_raw = 0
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

    frame_idx = 0
    use_half = torch.cuda.is_available()

    print("⏳ 開始進行無人機防晃動追蹤、時空動態門檻與防洗版模擬分析...")
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frame_idx += 1
        vid_time = frame_idx / fps

        # 清除已過期或超過低信心連續上限的安全帽先驗記憶
        active_anchors = [
            a for a in confirmed_helmet_anchors
            if (frame_idx - a["frame"]) <= HELMET_MEMORY_FRAMES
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

        clean_frame = frame.copy()
        frame_has_raw_violation = False

        # 若開啟視覺化，繪製來自上一幀的淡青色先驗搜尋範圍圈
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

        boxes = results[0].boxes
        current_frame_helmets = []
        current_frame_no_helmets = []

        if boxes is not None and len(boxes) > 0:
            xyxys = boxes.xyxy.cpu().numpy()
            clss = boxes.cls.cpu().numpy().astype(int)
            confs = boxes.conf.cpu().numpy()
            ids = boxes.id.cpu().numpy().astype(int) if boxes.id is not None else [-1] * len(boxes)

            diag_total_boxes_raw += len(boxes)

            # --- 第 2 & 3 層：非對稱雙門檻 + 安全帽時空連續性降階門檻 ---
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
                x1, y1, x2, y2 = map(int, det["xyxy"])
                cls_id = det["cls_id"]
                conf = det["conf"]
                tid = det["tid"]
                cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0

                if cls_id == 0:  # helmet
                    bw, bh = max(x2 - x1, 1), max(y2 - y1, 1)
                    radius = max(max(bw, bh) * HELMET_PRIOR_RADIUS_SCALE, min_prior_radius_px)
                    current_frame_helmets.append({
                        "cx": cx,
                        "cy": cy,
                        "radius": radius,
                        "tid": tid,
                        "frame": frame_idx,
                        "low_streak": det["low_streak"],
                    })

                    if tid != -1:
                        track_history[tid].append(0)

                    if det["via_prior"]:
                        diag_helmet_prior_rescued += 1
                        color = (200, 230, 60)  # 青綠色：代表由時空降階門檻救回
                        tag = "Helmet*"
                    else:
                        diag_helmet_high_kept += 1
                        color = (46, 204, 113)  # 翠綠色：標準高門檻確認
                        tag = "Helmet"

                    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                    label = f"ID:{tid} {tag} {conf:.2f}" if tid != -1 else f"{tag} {conf:.2f}"
                    cv2.putText(frame, label, (x1, max(y1 - 8, 20)), cv2.FONT_HERSHEY_SIMPLEX, 0.58, color, 2)

                elif cls_id == 1:  # no_helmet
                    diag_no_helmet_kept += 1
                    frame_has_raw_violation = True
                    current_frame_no_helmets.append((cx, cy, tid))

                    if tid == -1:
                        suppressed_flicker += 1
                        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 180, 255), 2)
                        continue

                    # --- 第 4 層：時間滑動視窗與雙重冷卻 ---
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
                                # === 正式觸發告警並自動存證 ===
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
                                    f"VIOLATION ALERT #{alert_idx} | ID:{tid} | Conf:{conf:.2f} | Time:{vid_time:.1f}s",
                                    (20, 40),
                                    cv2.FONT_HERSHEY_SIMPLEX,
                                    0.9,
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

        # --- 更新安全帽時空先驗記憶 ---
        # 1. 保留本幀未更新、尚未過期、且沒被 no_helmet 覆寫的舊錨點
        retained_anchors = []
        for old_a in active_anchors:
            # 若該目標在本幀已被判定為未戴帽，立即撤銷其安全帽先驗
            revoked_by_violation = any(
                (nh_tid != -1 and nh_tid == old_a["tid"])
                or math.hypot(nh_cx - old_a["cx"], nh_cy - old_a["cy"]) <= old_a["radius"] * 0.75
                for nh_cx, nh_cy, nh_tid in current_frame_no_helmets
            )
            if revoked_by_violation:
                continue

            # 若本幀已有新安全帽接續此位置/ID，以本幀新座標取代舊錨點
            replaced_by_new = any(
                (new_h["tid"] != -1 and new_h["tid"] == old_a["tid"])
                or math.hypot(new_h["cx"] - old_a["cx"], new_h["cy"] - old_a["cy"]) <= old_a["radius"]
                for new_h in current_frame_helmets
            )
            if not replaced_by_new:
                retained_anchors.append(old_a)

        confirmed_helmet_anchors = retained_anchors + current_frame_helmets

        if frame_has_raw_violation:
            raw_violation_frames += 1
            raw_timeline.append(vid_time)

        # --- 繪製左上角 HUD 狀態比較面板 ---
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
        if frame_idx % 50 == 0 or frame_idx == total_frames:
            print(f"   處理進度: {frame_idx}/{total_frames} 幀 ({frame_idx / max(total_frames, 1) * 100:.1f}%)")

    cap.release()
    writer.release()

    final_reduction = (1 - len(official_alerts) / raw_violation_frames) * 100.0 if raw_violation_frames > 0 else 0.0
    video_duration = total_frames / fps if fps > 0 else 0.0

    generate_report_chart(
        out_chart_path,
        video_duration,
        raw_violation_frames,
        official_alerts,
        raw_timeline,
        final_reduction,
    )
    generate_professor_summary_txt(
        out_txt_path,
        MODEL_PATH,
        video_path,
        total_frames,
        fps,
        raw_violation_frames,
        suppressed_flicker,
        suppressed_cooldown,
        suppressed_id_switch,
        diag_helmet_high_kept,
        diag_helmet_prior_rescued,
        official_alerts,
        final_reduction,
    )

    print("\n" + "=" * 60)
    print("✅ 全部處理完成！報告用檔案已全數產出至：")
    print(f"   📁 {output_dir}")
    print("   1️⃣ 實測 HUD 影片：      1_drone_hud_demo.mp4")
    print("   2️⃣ 簡報專用對比圖表：   2_report_summary_chart.png")
    print(f"   3️⃣ 違規存證截圖資料夾： 3_alert_snapshots/ (共 {len(official_alerts)} 張)")
    print("   4️⃣ 報告現成文字數據：   4_professor_report_summary.txt")
    print(
        f"\n🔎 偵測診斷：原始回傳框 {diag_total_boxes_raw} 個 | "
        f"標準 Helmet: {diag_helmet_high_kept} | 時空先驗救回 Helmet*: {diag_helmet_prior_rescued} | "
        f"No-Helmet: {diag_no_helmet_kept}"
    )
    print(f"📊 本次實測摘要：原始逐幀告警 {raw_violation_frames} 次 ➔ 系統精準壓制為 {len(official_alerts)} 次（洗版抑制率 {final_reduction:.1f}%）")
    print("=" * 60)

if __name__ == "__main__":
    main()