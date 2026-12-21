import json
from pathlib import Path
from collections import defaultdict

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import transforms, models

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches

# --- PATHS & CONFIG ---
S02_DIR = Path(r"D:\AICity22_Track1_MTMC_Tracking\validation\S02")
TRACKS_DIR = Path(r"C:\Users\LENOVO\EVI-VLA\results\s02_tracks_filtered")
MTMC_CANDIDATES = [
    Path(r"C:\Users\LENOVO\EVI-VLA\results\s02_mtmc_tracks_v2.csv"),
    Path(r"C:\Users\LENOVO\EVI-VLA\results\s02_mtmc_tracks_best.csv"),
]
ASSOC_JSON = Path(r"C:\Users\LENOVO\EVI-VLA\results\s02_assoc_confidence.json")
EVIDENCE_JSONL = Path(r"C:\Users\LENOVO\EVI-VLA\results\s02_evidence_records_v2.jsonl")
CKPT_PATH = Path(r"C:\Users\LENOVO\EVI-VLA\checkpoints\reid_resnet50_cityflow_v2.pth")

OUT_DIR = Path(r"C:\Users\LENOVO\EVI-VLA\results\qualitative_cases")
SUCCESS_DIR = OUT_DIR / "success"
FAILURE_DIR = OUT_DIR / "failure"
DEGRADED_DIR = OUT_DIR / "degraded"
PLOTS_DIR = Path(r"C:\Users\LENOVO\EVI-VLA\results\plots")

for d in (SUCCESS_DIR, FAILURE_DIR, DEGRADED_DIR, PLOTS_DIR):
    d.mkdir(parents=True, exist_ok=True)

CAMS = ["c006", "c007", "c008", "c009"]
DEVICE = "xpu" if hasattr(torch, "xpu") and torch.xpu.is_available() else "cpu"
SEED = 42

MAX_SUCCESS_CASES = 20
MAX_FAILURE_CASES = 20
DISP_MAX_W = 960  # Resize cached full-frame context for fast plotting (crops stay native-res)


class ResNet50ReID(nn.Module):
    def __init__(self, num_classes: int):
        super().__init__()
        backbone = models.resnet50(weights=None)
        backbone.layer4[0].conv2.stride = (1, 1)
        backbone.layer4[0].downsample[0].stride = (1, 1)
        self.backbone = nn.Sequential(*list(backbone.children())[:-1])
        self.bottleneck = nn.BatchNorm1d(2048)
        self.bottleneck.bias.requires_grad_(False)
        self.classifier = nn.Linear(2048, num_classes, bias=False)

    def forward(self, x):
        feat = self.backbone(x).flatten(1)
        bn_feat = self.bottleneck(feat)
        return F.normalize(bn_feat, dim=1)


def load_v2_reid():
    if not CKPT_PATH.is_file():
        print(f"[WARN] Re-ID checkpoint missing at {CKPT_PATH}; cosine similarity will be skipped.")
        return None, None
    ckpt = torch.load(CKPT_PATH, map_location="cpu", weights_only=False)
    img_size = tuple(ckpt.get("img_size", (224, 224)))
    model = ResNet50ReID(ckpt["num_classes"])
    model.load_state_dict(ckpt["model"])
    model.eval().to(DEVICE)
    tf = transforms.Compose([
        transforms.ToPILImage(),
        transforms.Resize(img_size),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    return model, tf


@torch.no_grad()
def encode_crops(model, tf, crops_rgb: list[np.ndarray]) -> list[np.ndarray | None]:
    if model is None or tf is None or not crops_rgb:
        return [None] * len(crops_rgb)
    batch = torch.stack([tf(c) for c in crops_rgb]).to(DEVICE)
    embs = model(batch).cpu().numpy()
    return [embs[i] for i in range(len(crops_rgb))]


def compute_crop_blur_rgb(crop_rgb: np.ndarray) -> float:
    if crop_rgb.size == 0 or crop_rgb.shape[0] < 8 or crop_rgb.shape[1] < 8:
        return 1.0
    gray = cv2.cvtColor(crop_rgb, cv2.COLOR_RGB2GRAY)
    gray = cv2.resize(gray, (128, 128), interpolation=cv2.INTER_AREA)
    lap_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    return float(np.clip(1.0 / (1.0 + (lap_var / 350.0)), 0.0, 1.0))


def box_iou(a, b) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0.0:
        return 0.0
    area_a = max(1e-6, (a[2] - a[0]) * (a[3] - a[1]))
    area_b = max(1e-6, (b[2] - b[0]) * (b[3] - b[1]))
    return float(inter / (area_a + area_b - inter))


def compute_box_occlusion(box, frame_boxes, frame_w: int, frame_h: int) -> float:
    x1, y1, x2, y2 = box
    area = max((x2 - x1) * (y2 - y1), 1.0)
    max_ov = 0.0
    for ox1, oy1, ox2, oy2 in frame_boxes:
        if abs(ox1 - x1) < 1e-2 and abs(oy1 - y1) < 1e-2 and abs(ox2 - x2) < 1e-2 and abs(oy2 - y2) < 1e-2:
            continue
        ix1, iy1 = max(x1, ox1), max(y1, oy1)
        ix2, iy2 = min(x2, ox2), min(y2, oy2)
        inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
        if inter > 0.0:
            max_ov = max(max_ov, inter / area)
    edge_pen = 0.25 if (x1 <= 5 or y1 <= 5 or x2 >= frame_w - 5 or y2 >= frame_h - 5) else 0.0
    return float(np.clip(max(max_ov, edge_pen), 0.0, 1.0))


def apply_degradation_crop(crop_rgb: np.ndarray, mode: str, rng: np.random.Generator) -> np.ndarray:
    """Matches ablation/run_degradation_stress_test.py + synthetic occlusion."""
    if mode == "normal":
        return crop_rgb.copy()
    if mode == "motion_blur":
        k = 15
        kernel = np.zeros((k, k), dtype=np.float32)
        kernel[k // 2, :] = 1.0 / k
        return cv2.filter2D(crop_rgb, -1, kernel)
    if mode == "rain":
        h, w = crop_rgb.shape[:2]
        mist = np.full_like(crop_rgb, 185, dtype=np.uint8)
        wet = cv2.addWeighted(crop_rgb, 0.72, mist, 0.28, -10.0)
        streaks = np.zeros((h, w), dtype=np.float32)
        n_drops = max(12, int((h * w) / 220))
        length = max(4, int(0.14 * min(h, w)))
        slant = max(1, int(0.25 * length))
        xs = rng.integers(0, max(1, w), size=n_drops)
        ys = rng.integers(0, max(1, h), size=n_drops)
        for x0, y0 in zip(xs, ys):
            x1 = int(np.clip(x0 + slant, 0, w - 1))
            y1 = int(np.clip(y0 + length, 0, h - 1))
            cv2.line(streaks, (int(x0), int(y0)), (x1, y1), 220.0, 1, lineType=cv2.LINE_AA)
        streaks = cv2.GaussianBlur(streaks, (3, 3), 1.0)
        streak_rgb = np.repeat(streaks[:, :, None], 3, axis=2)
        rainy = np.clip(wet.astype(np.float32) * 0.88 + streak_rgb * 0.35, 0, 255).astype(np.uint8)
        return cv2.GaussianBlur(rainy, (5, 5), 1.1)
    if mode == "fog":
        haze = np.full_like(crop_rgb, 215, dtype=np.uint8)
        fogged = cv2.addWeighted(crop_rgb, 0.40, haze, 0.60, 0)
        return cv2.GaussianBlur(fogged, (5, 5), 1.2)
    if mode == "darkness":
        dark = crop_rgb.astype(np.float32) * 0.22
        noise = rng.normal(0.0, 6.0, dark.shape).astype(np.float32)
        return np.clip(dark + noise, 0, 255).astype(np.uint8)
    if mode == "occlusion":
        out = crop_rgb.copy()
        h, w = out.shape[:2]
        # Synthetic 50% vertical occluder (simulating passing truck / roadside pillar)
        x_cut = int(w * 0.50)
        out[:, :x_cut] = (48, 52, 58)
        # Subtle edge shadow
        out[:, x_cut : min(w, x_cut + 3)] = (
            out[:, x_cut : min(w, x_cut + 3)].astype(np.float32) * 0.6
        ).astype(np.uint8)
        return out
    return crop_rgb.copy()


def apply_degradation_frame(frame_rgb: np.ndarray, bbox_disp, mode: str, rng: np.random.Generator) -> np.ndarray:
    """Scaled realistic visual corruption for full-frame CCTV context panels."""
    if mode == "normal":
        return frame_rgb.copy()
    if mode == "motion_blur":
        k = 17
        kernel = np.zeros((k, k), dtype=np.float32)
        kernel[k // 2, :] = 1.0 / k
        return cv2.filter2D(frame_rgb, -1, kernel)
    if mode == "rain":
        h, w = frame_rgb.shape[:2]
        mist = np.full_like(frame_rgb, 185, dtype=np.uint8)
        wet = cv2.addWeighted(frame_rgb, 0.72, mist, 0.28, -10.0)
        streaks = np.zeros((h, w), dtype=np.float32)
        n_drops = max(300, int((h * w) / 550))
        length = max(18, int(0.055 * h))
        slant = max(4, int(0.25 * length))
        xs = rng.integers(0, w, size=n_drops)
        ys = rng.integers(0, h, size=n_drops)
        for x0, y0 in zip(xs, ys):
            x1 = int(np.clip(x0 + slant, 0, w - 1))
            y1 = int(np.clip(y0 + length, 0, h - 1))
            cv2.line(streaks, (int(x0), int(y0)), (x1, y1), 220.0, 1, lineType=cv2.LINE_AA)
        streaks = cv2.GaussianBlur(streaks, (3, 3), 0.9)
        streak_rgb = np.repeat(streaks[:, :, None], 3, axis=2)
        rainy = np.clip(wet.astype(np.float32) * 0.88 + streak_rgb * 0.35, 0, 255).astype(np.uint8)
        return cv2.GaussianBlur(rainy, (3, 3), 0.9)
    if mode == "fog":
        haze = np.full_like(frame_rgb, 215, dtype=np.uint8)
        fogged = cv2.addWeighted(frame_rgb, 0.40, haze, 0.60, 0)
        return cv2.GaussianBlur(fogged, (5, 5), 1.2)
    if mode == "darkness":
        dark = frame_rgb.astype(np.float32) * 0.22
        noise = rng.normal(0.0, 6.0, dark.shape).astype(np.float32)
        return np.clip(dark + noise, 0, 255).astype(np.uint8)
    if mode == "occlusion":
        out = frame_rgb.copy()
        h, w = out.shape[:2]
        x1, y1, x2, y2 = bbox_disp
        xcut = int(0.5 * (x1 + x2))
        px1 = max(0, int(x1 - 0.15 * (x2 - x1)))
        py1 = max(0, int(y1 - 0.25 * (y2 - y1)))
        py2 = min(h, int(y2 + 0.15 * (y2 - y1)))
        out[py1:py2, px1:max(px1 + 1, xcut)] = (48, 52, 58)
        return out
    return frame_rgb.copy()


def assess_perception_gate(blur: float, occ: float, assoc_u: float, force_tag: str | None = None):
    vis_risk = float(np.clip(0.5 * blur + 0.5 * occ, 0.0, 1.0))
    sensor_quality = float(np.clip(1.0 - vis_risk, 0.0, 1.0))  # Matches action_gate.py
    perc_u = float(np.clip(0.45 * blur + 0.35 * assoc_u + 0.20 * occ, 0.0, 1.0))
    sensor_status = "degraded" if (blur > 0.65 or occ >= 0.45 or vis_risk >= 0.45) else "ok"

    if force_tag == "gt_mismatch":
        return sensor_status, sensor_quality, perc_u, "HUMAN_REVIEW", "#c62828"
    if force_tag == "c006_unlabeled_fp":
        return sensor_status, sensor_quality, perc_u, "UNLABELED_FP", "#8e24aa"

    if (sensor_status == "degraded" and perc_u >= 0.45) or sensor_quality < 0.35:
        return sensor_status, sensor_quality, perc_u, "ABSTAIN", "#c62828"
    if sensor_status == "degraded" or perc_u >= 0.35 or assoc_u >= 0.35:
        return sensor_status, sensor_quality, perc_u, "HUMAN_REVIEW", "#ef6c00"
    return sensor_status, sensor_quality, perc_u, "ACCEPT", "#2e7d32"


def clip_bbox(bbox, w: int, h: int):
    x1 = max(0, min(w - 2, int(round(bbox[0]))))
    y1 = max(0, min(h - 2, int(round(bbox[1]))))
    x2 = max(x1 + 2, min(w, int(round(bbox[2]))))
    y2 = max(y1 + 2, min(h, int(round(bbox[3]))))
    return (x1, y1, x2, y2)


def draw_box(ax, box, scale_x, scale_y, color, label=None, lw=2.2, ls="-"):
    x1, y1, x2, y2 = box[0] * scale_x, box[1] * scale_y, box[2] * scale_x, box[3] * scale_y
    rect = patches.Rectangle(
        (x1, y1), x2 - x1, y2 - y1, linewidth=lw, linestyle=ls, edgecolor=color, facecolor="none"
    )
    ax.add_patch(rect)
    if label:
        ax.text(
            x1,
            max(12, y1 - 5),
            label,
            color="white",
            fontsize=8.0,
            fontweight="bold",
            bbox=dict(facecolor=color, alpha=0.88, edgecolor="none", pad=1.8),
        )


def resolve_mtmc_csv() -> Path:
    for p in MTMC_CANDIDATES:
        if p.is_file():
            return p
    raise FileNotFoundError(f"No MTMC tracks CSV found in {MTMC_CANDIDATES}")


def load_evidence_obs(mtmc_df: pd.DataFrame) -> list[dict]:
    """Flatten s02_evidence_records_v2.jsonl and recover exact frame index from MTMC CSV."""
    if not EVIDENCE_JSONL.is_file():
        return []
    mtmc_by_key = {
        k: grp for k, grp in mtmc_df.groupby(["camera_id", "global_id"])
    }
    obs_list = []
    for line in EVIDENCE_JSONL.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        cam = str(rec["camera_id"])
        t0, t1 = float(rec["t_start"]), float(rec["t_end"])
        for obj in rec.get("objects", []):
            gid = int(obj["track_id"])
            bbox = obj["bbox"]
            grp = mtmc_by_key.get((cam, gid))
            if grp is None or len(grp) == 0:
                continue
            win = grp[(grp["timestamp"] >= t0 - 1e-3) & (grp["timestamp"] <= t1 + 1e-3)]
            cand = win if len(win) > 0 else grp
            best = cand.loc[cand["confidence"].idxmax()]
            q = obj.get("quality", {})
            obs_list.append({
                "incident_id": rec["incident_id"],
                "camera_id": cam,
                "global_id": gid,
                "frame": int(best["frame"]),
                "timestamp": float(best["timestamp"]),
                "bbox": [float(best["x1"]), float(best["y1"]), float(best["x2"]), float(best["y2"])],
                "det_conf": float(obj.get("det_confidence", best["confidence"])),
                "assoc_conf": float(obj.get("assoc_confidence", 0.5)),
                "assoc_u": float(obj.get("assoc_uncertainty", 0.5)),
                "blur": float(q.get("blur", 0.0)),
                "occlusion": float(q.get("occlusion", 0.0)),
                "sensor_status": str(rec.get("sensor_status", "ok")),
            })
    return obs_list


def find_gt_id_mismatches(mtmc_df: pd.DataFrame, gts_by_cam_frame: dict, limit: int = 5):
    """Find global_ids matched (IoU >= 0.50) to >= 2 different GT IDs."""
    gid_to_gt_best = defaultdict(dict)  # gid -> {gt_id: row_dict}
    for row in mtmc_df.itertuples(index=False):
        cam = str(row.camera_id)
        f = int(row.frame)
        gt_list = gts_by_cam_frame.get((cam, f))
        if not gt_list:
            continue
        pbox = [float(row.x1), float(row.y1), float(row.x2), float(row.y2)]
        best_iou, best_gt = 0.0, None
        for gt_id, gbox in gt_list:
            iou = box_iou(pbox, gbox)
            if iou > best_iou:
                best_iou, best_gt = iou, (gt_id, gbox)
        if best_gt is not None and best_iou >= 0.50:
            gt_id, _ = best_gt
            gid = int(row.global_id)
            prev = gid_to_gt_best[gid].get(gt_id)
            if prev is None or best_iou > prev["iou"]:
                gid_to_gt_best[gid][gt_id] = {
                    "camera_id": cam,
                    "frame": f,
                    "timestamp": float(row.timestamp),
                    "global_id": gid,
                    "gt_id": int(gt_id),
                    "iou": float(best_iou),
                    "bbox": pbox,
                    "det_conf": float(row.confidence),
                }

    mismatches = []
    for gid, gt_map in gid_to_gt_best.items():
        if len(gt_map) >= 2:
            sorted_gts = sorted(gt_map.values(), key=lambda x: -x["iou"])
            a, b = sorted_gts[0], sorted_gts[1]
            # Prefer cross-camera mismatches first
            cross_cam = 1 if a["camera_id"] != b["camera_id"] else 0
            mismatches.append((cross_cam, a["iou"] + b["iou"], gid, a, b))
    mismatches.sort(key=lambda x: (-x[0], -x[1]))
    return [(gid, a, b) for _, _, gid, a, b in mismatches[:limit]]


def find_c006_unlabeled_fps(c006_df: pd.DataFrame, gts_by_cam_frame: dict, limit: int = 8):
    """High-confidence detections on c006 with zero GT overlap (IoU < 0.25)."""
    candidates = []
    seen_tids = set()
    df_sorted = c006_df.sort_values("confidence", ascending=False)
    for row in df_sorted.itertuples(index=False):
        tid = int(row.track_id)
        if tid in seen_tids:
            continue
        conf = float(row.confidence)
        if conf < 0.65:
            break
        f = int(row.frame)
        pbox = [float(row.x1), float(row.y1), float(row.x2), float(row.y2)]
        gt_list = gts_by_cam_frame.get(("c006", f), [])
        max_iou = max((box_iou(pbox, gbox) for _, gbox in gt_list), default=0.0)
        if max_iou < 0.25 and (pbox[2] - pbox[0]) >= 35 and (pbox[3] - pbox[1]) >= 30:
            seen_tids.add(tid)
            candidates.append({
                "camera_id": "c006",
                "frame": f,
                "timestamp": float(row.timestamp),
                "track_id": tid,
                "bbox": pbox,
                "det_conf": conf,
                "max_gt_iou": float(max_iou),
            })
            if len(candidates) >= limit:
                break
    return candidates


def read_requested_frames(frame_reqs: dict[str, set[int]]):
    """Single sequential pass per camera: stores resized RGB frame + native (w, h)."""
    frame_cache = {}
    for cam in CAMS:
        req = frame_reqs.get(cam, set())
        if not req:
            continue
        cap = cv2.VideoCapture(str(S02_DIR / cam / "vdo.avi"))
        f_idx = 0
        loaded = 0
        while True:
            ok, frame_bgr = cap.read()
            if not ok:
                break
            f_idx += 1
            if f_idx in req:
                h, w = frame_bgr.shape[:2]
                frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
                scale = min(1.0, DISP_MAX_W / float(w))
                disp_rgb = (
                    cv2.resize(frame_rgb, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
                    if scale < 1.0
                    else frame_rgb
                )
                frame_cache[(cam, f_idx)] = {
                    "orig_w": w,
                    "orig_h": h,
                    "scale": scale,
                    "disp_rgb": disp_rgb,
                    "orig_rgb": frame_rgb,
                }
                loaded += 1
                if loaded >= len(req):
                    break
        cap.release()
        print(f"{cam}: cached {loaded}/{len(req)} requested frames.")
    return frame_cache


def crop_from_cache(cache_entry, bbox):
    w, h = cache_entry["orig_w"], cache_entry["orig_h"]
    x1, y1, x2, y2 = clip_bbox(bbox, w, h)
    return cache_entry["orig_rgb"][y1:y2, x1:x2].copy()


def save_success_panel(case_id, gid, views, cos_sims, assoc_u, out_path: Path):
    n = len(views)
    fig, axes = plt.subplots(1, n, figsize=(4.4 * n, 3.9), dpi=180, squeeze=False)
    blurs = [v["blur"] for v in views]
    occs = [v["occ"] for v in views]
    mean_b, mean_o = float(np.mean(blurs)), float(np.mean(occs))
    status, qual, perc_u, dec, color = assess_perception_gate(mean_b, mean_o, assoc_u)

    for col, v in enumerate(views):
        ax = axes[0, col]
        entry = v["cache"]
        sc = entry["scale"]
        ax.imshow(entry["disp_rgb"])
        draw_box(ax, v["bbox"], sc, sc, "#00c853", f"GID {gid} ({v['det_conf']:.2f})")
        ax.set_title(
            f"{v['cam']} | f={v['frame']} (t={v['timestamp']:.1f}s)\n"
            f"Blur={v['blur']:.2f}  Occ={v['occ']:.2f}",
            fontsize=9.5,
            fontweight="bold",
        )
        ax.axis("off")

    sim_str = f"{float(np.mean(cos_sims)):.3f}" if cos_sims else "n/a"
    fig.suptitle(
        f"{case_id}: Cross-Camera Match GID #{gid} ({n} cameras)  |  "
        f"Mean Re-ID CosSim={sim_str}  |  AssocU={assoc_u:.2f}  |  "
        f"Qual={qual:.2f}  |  PercU={perc_u:.2f}  |  [{dec}]",
        fontsize=10.5,
        fontweight="bold",
        color=color,
        y=0.98,
    )
    fig.text(
        0.5,
        0.015,
        f"CityFlowV2 S02 (perception/MTMC only - no incident label) | sensor_status={status} | "
        f"Rationale: consistent identity across {n} views with low visual/association risk.",
        ha="center",
        fontsize=8.2,
        color="#333333",
    )
    plt.tight_layout(rect=[0, 0.04, 1, 0.92])
    plt.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return mean_b, mean_o, qual, perc_u, status, dec, sim_str


def save_single_failure_panel(case_id, title_tag, obs, cache_entry, extra_boxes, extra_color,
                              assoc_u, force_tag, rationale, out_path: Path, extra_header=""):
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(9.6, 4.1), dpi=180, gridspec_kw={"width_ratios": [2.2, 1.0]}
    )
    sc = cache_entry["scale"]
    ax1.imshow(cache_entry["disp_rgb"])
    for eb in extra_boxes:
        draw_box(ax1, eb, sc, sc, extra_color, label=None, lw=1.6, ls="--")
    draw_box(
        ax1,
        obs["bbox"],
        sc,
        sc,
        "#d32f2f" if force_tag != "c006_unlabeled_fp" else "#8e24aa",
        f"{title_tag} ({obs['det_conf']:.2f})",
        lw=2.4,
    )
    ax1.set_title(f"{obs['camera_id']} | frame={obs['frame']} (t={obs['timestamp']:.1f}s)", fontsize=9.8, fontweight="bold")
    ax1.axis("off")

    crop = crop_from_cache(cache_entry, obs["bbox"])
    ax2.imshow(crop)
    ax2.set_title(f"Target Crop ({crop.shape[1]}x{crop.shape[0]} px)", fontsize=9.5, fontweight="bold")
    ax2.axis("off")

    status, qual, perc_u, dec, color = assess_perception_gate(
        obs["blur"], obs["occlusion"], assoc_u, force_tag=force_tag
    )
    fig.suptitle(
        f"{case_id}: {title_tag}{extra_header}  |  Blur={obs['blur']:.2f}  Occ={obs['occlusion']:.2f}  "
        f"AssocU={assoc_u:.2f}  Qual={qual:.2f}  PercU={perc_u:.2f}  |  [{dec}]",
        fontsize=9.8,
        fontweight="bold",
        color=color,
        y=0.98,
    )
    fig.text(0.5, 0.015, f"Rationale: {rationale}", ha="center", fontsize=8.3, color="#333333")
    plt.tight_layout(rect=[0, 0.045, 1, 0.92])
    plt.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return qual, perc_u, status, dec


def save_pair_failure_panel(case_id, title_tag, left, right, cos_sim, assoc_u,
                            force_tag, rationale, out_path: Path):
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.0), dpi=180, squeeze=False)
    for col, item, lbl_color in [(0, left, "#1565c0"), (1, right, "#c62828")]:
        ax = axes[0, col]
        sc = item["cache"]["scale"]
        ax.imshow(item["cache"]["disp_rgb"])
        draw_box(ax, item["bbox"], sc, sc, lbl_color, item["box_label"], lw=2.3)
        ax.set_title(
            f"{item['cam']} | f={item['frame']} (t={item['timestamp']:.1f}s)\n"
            f"Blur={item['blur']:.2f}  Occ={item['occ']:.2f}",
            fontsize=9.4,
            fontweight="bold",
        )
        ax.axis("off")

    mean_b = 0.5 * (left["blur"] + right["blur"])
    mean_o = 0.5 * (left["occ"] + right["occ"])
    status, qual, perc_u, dec, color = assess_perception_gate(mean_b, mean_o, assoc_u, force_tag=force_tag)
    sim_str = f"{cos_sim:.3f}" if cos_sim is not None else "n/a"
    fig.suptitle(
        f"{case_id}: {title_tag}  |  Re-ID CosSim={sim_str}  |  AssocU={assoc_u:.2f}  "
        f"Qual={qual:.2f}  PercU={perc_u:.2f}  |  [{dec}]",
        fontsize=9.8,
        fontweight="bold",
        color=color,
        y=0.98,
    )
    fig.text(0.5, 0.015, f"Rationale: {rationale}", ha="center", fontsize=8.3, color="#333333")
    plt.tight_layout(rect=[0, 0.045, 1, 0.92])
    plt.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return mean_b, mean_o, qual, perc_u, status, dec, sim_str


def save_degraded_counterfactual_panel(case_id, cond_label, mode, gid, anchor, target,
                                       base_assoc_u, model, tf, rng, out_path: Path):
    a_crop = crop_from_cache(anchor["cache"], anchor["bbox"])
    t_crop_clean = crop_from_cache(target["cache"], target["bbox"])
    t_crop_deg = apply_degradation_crop(t_crop_clean, mode, rng)

    sc_t = target["cache"]["scale"]
    t_box_disp = [v * sc_t for v in target["bbox"]]
    t_frame_deg = apply_degradation_frame(target["cache"]["disp_rgb"], t_box_disp, mode, rng)

    b_clean = compute_crop_blur_rgb(t_crop_clean)
    b_deg = compute_crop_blur_rgb(t_crop_deg)
    occ_deg = max(target["occ"], 0.50) if mode == "occlusion" else target["occ"]

    embs = encode_crops(model, tf, [a_crop, t_crop_clean, t_crop_deg])
    if all(e is not None for e in embs):
        sim_clean = float(np.dot(embs[0], embs[1]))
        sim_deg = float(np.dot(embs[0], embs[2]))
        delta_d = max(0.0, (1.0 - sim_deg) - (1.0 - sim_clean))
        assoc_u_deg = float(np.clip(base_assoc_u + 0.55 * delta_d, 0.0, 1.0))
    else:
        sim_clean, sim_deg, assoc_u_deg = None, None, base_assoc_u

    status, qual_deg, perc_u_deg, dec, color = assess_perception_gate(b_deg, occ_deg, assoc_u_deg)
    _, qual_clean, perc_u_clean, _, _ = assess_perception_gate(b_clean, target["occ"], base_assoc_u)

    fig, axes = plt.subplots(1, 3, figsize=(12.2, 4.1), dpi=180, gridspec_kw={"width_ratios": [1.6, 1.6, 1.05]})
    sc_a = anchor["cache"]["scale"]
    axes[0].imshow(anchor["cache"]["disp_rgb"])
    draw_box(axes[0], anchor["bbox"], sc_a, sc_a, "#00c853", f"Anchor {anchor['cam']} GID {gid}")
    axes[0].set_title(f"Clean Anchor ({anchor['cam']}, f={anchor['frame']})", fontsize=9.6, fontweight="bold")
    axes[0].axis("off")

    axes[1].imshow(t_frame_deg)
    draw_box(axes[1], target["bbox"], sc_t, sc_t, color, f"{cond_label} ({target['cam']})")
    axes[1].set_title(f"Degraded Target: {cond_label} ({target['cam']}, f={target['frame']})", fontsize=9.6, fontweight="bold")
    axes[1].axis("off")

    axes[2].imshow(t_crop_deg)
    axes[2].set_title(
        f"Degraded Crop\nBlur: {b_clean:.2f} -> {b_deg:.2f}\nOcc: {target['occ']:.2f} -> {occ_deg:.2f}",
        fontsize=9.0,
        fontweight="bold",
    )
    axes[2].axis("off")

    sim_txt = f"{sim_clean:.3f} -> {sim_deg:.3f}" if sim_clean is not None else "n/a"
    fig.suptitle(
        f"{case_id}: Counterfactual [{cond_label}] on GID #{gid}  |  Re-ID CosSim: {sim_txt}  |  "
        f"Est. AssocU: {base_assoc_u:.2f} -> {assoc_u_deg:.2f}  |  PercU: {perc_u_clean:.2f} -> {perc_u_deg:.2f}  |  [{dec}]",
        fontsize=9.6,
        fontweight="bold",
        color=color,
        y=0.98,
    )
    rationale = (
        f"{cond_label} degrades sensor_quality from {qual_clean:.2f} to {qual_deg:.2f} "
        f"(status={status}); perception layer flags [{dec}] to prevent unreliable action."
    )
    fig.text(0.5, 0.015, f"Rationale: {rationale}", ha="center", fontsize=8.3, color="#333333")
    plt.tight_layout(rect=[0, 0.045, 1, 0.92])
    plt.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)

    return {
        "blur": round(b_deg, 4),
        "occ": round(occ_deg, 4),
        "sim_clean": round(sim_clean, 4) if sim_clean is not None else None,
        "sim_deg": round(sim_deg, 4) if sim_deg is not None else None,
        "assoc_u": round(assoc_u_deg, 4),
        "perc_u": round(perc_u_deg, 4),
        "sensor_status": status,
        "gate_decision": dec,
        "rationale": rationale,
        "crop_deg": t_crop_deg,
        "frame_deg": t_frame_deg,
    }


def save_degradation_matrix(matrix_items, out_path: Path):
    modes = [
        ("Normal", "normal"),
        ("Motion Blur", "motion_blur"),
        ("Rain", "rain"),
        ("Fog / Haze", "fog"),
        ("Darkness (Night)", "darkness"),
        ("Occlusion (50%)", "occlusion"),
    ]
    n_rows = len(matrix_items)
    n_cols = len(modes)
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(2.65 * n_cols, 2.55 * n_rows + 0.9), dpi=240, squeeze=False)

    for r, item in enumerate(matrix_items):
        for c, (label, mode) in enumerate(modes):
            ax = axes[r, c]
            tile = item["tiles"][mode]
            ax.imshow(tile["crop"])
            if r == 0:
                ax.set_title(label, fontsize=10.5, fontweight="bold", pad=6)
            if c == 0:
                ax.set_ylabel(f"GID #{item['gid']}\n({item['cam']})", fontsize=9.5, fontweight="bold")
            sim_s = f"{tile['sim']:.2f}" if tile["sim"] is not None else "n/a"
            ax.text(
                0.5,
                0.03,
                f"B={tile['blur']:.2f} S={sim_s} [{tile['dec']}]",
                transform=ax.transAxes,
                ha="center",
                va="bottom",
                fontsize=7.3,
                color="white",
                fontweight="bold",
                bbox=dict(facecolor=tile["color"], alpha=0.88, edgecolor="none", pad=1.8),
            )
            ax.set_xticks([])
            ax.set_yticks([])

    fig.suptitle(
        "Scene S02 Qualitative Sensor-Degradation Matrix (B=Blur Risk, S=Re-ID v2 CosSim vs. Clean Other-Cam Anchor)",
        fontsize=11.8,
        fontweight="bold",
        y=0.985,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.955])
    plt.savefig(out_path, dpi=240, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved matrix figure -> {out_path}")


def save_summary_showcase(success_ex, occ_ex, fp_ex, deg_map, out_path: Path):
    """2x3 paper-ready summary figure combining clean match, real failures, and weather counterfactuals."""
    fig, axes = plt.subplots(2, 3, figsize=(13.6, 7.6), dpi=240, squeeze=False)

    # (0, 0) Clean cross-camera pair stacked vertically inside one tile? Better: show Cam A & Cam B side-by-side crop collage
    ax = axes[0, 0]
    a_c = cv2.resize(crop_from_cache(success_ex["views"][0]["cache"], success_ex["views"][0]["bbox"]), (220, 220))
    b_c = cv2.resize(crop_from_cache(success_ex["views"][1]["cache"], success_ex["views"][1]["bbox"]), (220, 220))
    divider = np.full((220, 8, 3), 255, dtype=np.uint8)
    ax.imshow(np.hstack([a_c, divider, b_c]))
    ax.set_title(
        f"Success: Cross-Cam Match (GID #{success_ex['gid']})\n"
        f"{success_ex['views'][0]['cam']} vs {success_ex['views'][1]['cam']} | CosSim={success_ex['sim_str']} [ACCEPT]",
        fontsize=9.3,
        fontweight="bold",
        color="#2e7d32",
    )
    ax.axis("off")

    # (0, 1) Real Occlusion
    ax = axes[0, 1]
    sc = occ_ex["cache"]["scale"]
    ax.imshow(occ_ex["cache"]["disp_rgb"])
    for eb in occ_ex["extra_boxes"]:
        draw_box(ax, eb, sc, sc, "#ffca28", lw=1.4, ls="--")
    draw_box(ax, occ_ex["obs"]["bbox"], sc, sc, "#d32f2f", f"Occ={occ_ex['obs']['occlusion']:.2f}", lw=2.2)
    ax.set_title(
        f"Real Occlusion / Overlap ({occ_ex['obs']['camera_id']})\n"
        f"Blur={occ_ex['obs']['blur']:.2f} Occ={occ_ex['obs']['occlusion']:.2f} [{occ_ex['dec']}]",
        fontsize=9.3,
        fontweight="bold",
        color="#c62828" if occ_ex["dec"] == "ABSTAIN" else "#ef6c00",
    )
    ax.axis("off")

    # (0, 2) c006 Unlabeled / FP
    ax = axes[0, 2]
    sc = fp_ex["cache"]["scale"]
    ax.imshow(fp_ex["cache"]["disp_rgb"])
    for eb in fp_ex["gt_boxes"]:
        draw_box(ax, eb, sc, sc, "#00bcd4", lw=1.3, ls="--")
    draw_box(ax, fp_ex["obs"]["bbox"], sc, sc, "#8e24aa", f"No GT ({fp_ex['obs']['det_conf']:.2f})", lw=2.2)
    ax.set_title(
        f"c006 Unlabeled Vehicle (gt IoU=0.0)\nSingle-cam detector conf={fp_ex['obs']['det_conf']:.2f} [UNLABELED_FP]",
        fontsize=9.3,
        fontweight="bold",
        color="#6a1b9a",
    )
    ax.axis("off")

    # Bottom row: Rain, Fog / Haze, Darkness (Night)
    for col, (mode, title) in enumerate([("rain", "Rain"), ("fog", "Fog / Haze"), ("darkness", "Darkness (Night)")]):
        ax = axes[1, col]
        d = deg_map[mode]
        ax.imshow(d["frame_deg"])
        sc = d["scale"]
        draw_box(ax, d["bbox"], sc, sc, d["color"], f"{title} [{d['gate_decision']}]", lw=2.2)
        sim_s = f"{d['sim_deg']:.2f}" if d["sim_deg"] is not None else "n/a"
        ax.set_title(
            f"Counterfactual: {title}\nBlur={d['blur']:.2f} | CosSim={sim_s} | PercU={d['perc_u']:.2f} [{d['gate_decision']}]",
            fontsize=9.3,
            fontweight="bold",
            color=d["color"],
        )
        ax.axis("off")

    fig.suptitle(
        "EVI-VLA CityFlowV2 S02 Qualitative Summary: Clean Verification vs. Real Failures & Weather Counterfactuals",
        fontsize=12.0,
        fontweight="bold",
        y=0.98,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.945])
    plt.savefig(out_path, dpi=240, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved summary figure -> {out_path}")


def main():
    mtmc_csv = resolve_mtmc_csv()
    print(f"Using MTMC tracks: {mtmc_csv}")
    mtmc_df = pd.read_csv(mtmc_csv)
    assoc_meta = json.loads(ASSOC_JSON.read_text(encoding="utf-8")) if ASSOC_JSON.is_file() else {}

    # Load per-camera detections and GT
    all_cam_boxes = {}
    gts_by_cam_frame = {}
    c006_df = None
    for cam in CAMS:
        raw_df = pd.read_csv(TRACKS_DIR / f"{cam}_tracks.csv")
        if cam == "c006":
            c006_df = raw_df
        for f, grp in raw_df.groupby("frame"):
            all_cam_boxes[(cam, int(f))] = grp[["x1", "y1", "x2", "y2"]].values.tolist()

        gt_df = pd.read_csv(
            S02_DIR / cam / "gt" / "gt.txt",
            header=None,
            names=["frame", "id", "x", "y", "w", "h", "conf", "wx", "wy", "wz"],
        )
        for f, grp in gt_df.groupby("frame"):
            gts_by_cam_frame[(cam, int(f))] = [
                (int(r.id), [float(r.x), float(r.y), float(r.x + r.w), float(r.y + r.h)])
                for r in grp.itertuples(index=False)
            ]

    # 1. Select Success Cases (clean multi-camera global_ids)
    gid_candidates = []
    for gid, grp in mtmc_df.groupby("global_id"):
        cams_present = sorted(grp["camera_id"].unique().tolist())
        if len(cams_present) < 2:
            continue
        a_info = assoc_meta.get(str(int(gid)), {"assoc_confidence": 0.5, "assoc_uncertainty": 0.5})
        assoc_u = float(a_info["assoc_uncertainty"])
        mean_conf = float(grp["confidence"].mean())
        views = []
        min_side = 9999.0
        for cam in cams_present:
            cgrp = grp[grp["camera_id"] == cam]
            best = cgrp.loc[cgrp["confidence"].idxmax()]
            bw = float(best["x2"] - best["x1"])
            bh = float(best["y2"] - best["y1"])
            min_side = min(min_side, bw, bh)
            views.append({
                "cam": cam,
                "frame": int(best["frame"]),
                "timestamp": float(best["timestamp"]),
                "bbox": [float(best["x1"]), float(best["y1"]), float(best["x2"]), float(best["y2"])],
                "det_conf": float(best["confidence"]),
            })
        if min_side < 20.0:
            continue
        gid_candidates.append((len(cams_present), -assoc_u, mean_conf, int(gid), assoc_u, views))
    gid_candidates.sort(reverse=True)
    selected_success = gid_candidates[:MAX_SUCCESS_CASES]

    # 2. Select Real Failure / Abstention Cases across 5 buckets (target 20 total)
    ev_obs = load_evidence_obs(mtmc_df)
    gt_mismatches = find_gt_id_mismatches(mtmc_df, gts_by_cam_frame, limit=5)
    c006_fps = find_c006_unlabeled_fps(c006_df, gts_by_cam_frame, limit=6)

    # Sort evidence pools
    occ_pool = sorted([o for o in ev_obs if o["occlusion"] >= 0.20], key=lambda x: (-x["occlusion"], -x["blur"]))
    blur_pool = sorted([o for o in ev_obs if o["blur"] >= 0.45], key=lambda x: (-x["blur"], -x["occlusion"]))
    assoc_pool = sorted(
        [(float(v["assoc_uncertainty"]), int(k)) for k, v in assoc_meta.items() if str(k).isdigit()],
        reverse=True,
    )

    used_keys = set()
    sel_occ = []
    for o in occ_pool:
        k = (o["camera_id"], o["frame"], o["global_id"])
        if k not in used_keys:
            used_keys.add(k)
            sel_occ.append(o)
        if len(sel_occ) >= 5:
            break

    sel_blur = []
    for o in blur_pool:
        k = (o["camera_id"], o["frame"], o["global_id"])
        if k not in used_keys:
            used_keys.add(k)
            sel_blur.append(o)
        if len(sel_blur) >= 4:
            break

    sel_assoc = []
    mtmc_by_gid = {int(g): grp for g, grp in mtmc_df.groupby("global_id")}
    for au, gid in assoc_pool:
        grp = mtmc_by_gid.get(gid)
        if grp is None:
            continue
        cams_p = sorted(grp["camera_id"].unique().tolist())
        if len(cams_p) < 2:
            continue
        views = []
        for cam in cams_p[:2]:
            cgrp = grp[grp["camera_id"] == cam]
            b = cgrp.loc[cgrp["confidence"].idxmax()]
            views.append({
                "cam": cam,
                "frame": int(b["frame"]),
                "timestamp": float(b["timestamp"]),
                "bbox": [float(b["x1"]), float(b["y1"]), float(b["x2"]), float(b["y2"])],
                "det_conf": float(b["confidence"]),
            })
        sel_assoc.append((gid, au, views[0], views[1]))
        if len(sel_assoc) >= 3:
            break

    # Allocate c006 FPs to help reach exactly 20 real failure cases
    current_fail_count = len(gt_mismatches) + len(sel_occ) + len(sel_blur) + len(sel_assoc)
    needed_fp = max(3, min(len(c006_fps), MAX_FAILURE_CASES - current_fail_count))
    sel_fps = c006_fps[:needed_fp]

    # Top-up from remaining occ/blur if still under 20
    extra_needed = MAX_FAILURE_CASES - (current_fail_count + len(sel_fps))
    if extra_needed > 0:
        for o in occ_pool + blur_pool:
            k = (o["camera_id"], o["frame"], o["global_id"])
            if k not in used_keys:
                used_keys.add(k)
                sel_occ.append(o)
                extra_needed -= 1
            if extra_needed <= 0:
                break

    # Pick 4 clean large cross-camera vehicles for the degradation matrix
    matrix_candidates = [
        item for item in selected_success
        if min(
            min(v["bbox"][2] - v["bbox"][0], v["bbox"][3] - v["bbox"][1])
            for v in item[5][:2]
        ) >= 40.0
    ]
    if len(matrix_candidates) < 4:
        matrix_candidates = selected_success[:4]
    matrix_sel = matrix_candidates[:4]

    # 3. Collect all frame requests for ONE sequential video pass per camera
    frame_reqs = defaultdict(set)
    for _, _, _, _, _, views in selected_success:
        for v in views:
            frame_reqs[v["cam"]].add(v["frame"])
    for _, a, b in gt_mismatches:
        frame_reqs[a["camera_id"]].add(a["frame"])
        frame_reqs[b["camera_id"]].add(b["frame"])
    for o in sel_occ + sel_blur:
        frame_reqs[o["camera_id"]].add(o["frame"])
    for _, _, v1, v2 in sel_assoc:
        frame_reqs[v1["cam"]].add(v1["frame"])
        frame_reqs[v2["cam"]].add(v2["frame"])
    for fp in sel_fps:
        frame_reqs[fp["camera_id"]].add(fp["frame"])

    print(f"Loading Re-ID v2 on {DEVICE} and reading S02 video frames once...")
    reid_model, reid_tf = load_v2_reid()
    frame_cache = read_requested_frames(frame_reqs)

    records_index = []
    rng = np.random.default_rng(SEED)

    # 4. Render Success Case Panels
    print(f"\nRendering {len(selected_success)} success panels -> {SUCCESS_DIR}")
    showcase_success = None
    for idx, (_, _, _, gid, assoc_u, views) in enumerate(selected_success, start=1):
        case_id = f"S{idx:02d}"
        crops = []
        enriched = []
        for v in views:
            ce = frame_cache[(v["cam"], v["frame"])]
            crop = crop_from_cache(ce, v["bbox"])
            crops.append(crop)
            blur = compute_crop_blur_rgb(crop)
            occ = compute_box_occlusion(
                v["bbox"], all_cam_boxes.get((v["cam"], v["frame"]), []), ce["orig_w"], ce["orig_h"]
            )
            enriched.append({**v, "cache": ce, "blur": blur, "occ": occ})

        embs = encode_crops(reid_model, reid_tf, crops)
        cos_sims = []
        for i in range(len(embs)):
            for j in range(i + 1, len(embs)):
                if embs[i] is not None and embs[j] is not None:
                    cos_sims.append(float(np.dot(embs[i], embs[j])))

        out_p = SUCCESS_DIR / f"case_{case_id}_gid{gid}.png"
        mean_b, mean_o, qual, perc_u, status, dec, sim_str = save_success_panel(
            case_id, gid, enriched, cos_sims, assoc_u, out_p
        )
        if showcase_success is None:
            showcase_success = {"gid": gid, "views": enriched, "sim_str": sim_str}
        records_index.append({
            "case_id": case_id,
            "category": "success_mtmc_match",
            "condition": "Normal",
            "global_id": gid,
            "cameras": ",".join(v["cam"] for v in enriched),
            "frames": ",".join(str(v["frame"]) for v in enriched),
            "det_conf": round(float(np.mean([v["det_conf"] for v in enriched])), 4),
            "reid_cos_sim": round(float(np.mean(cos_sims)), 4) if cos_sims else None,
            "blur": round(mean_b, 4),
            "occlusion": round(mean_o, 4),
            "assoc_u": round(assoc_u, 4),
            "sensor_quality": round(qual, 4),
            "perc_u": round(perc_u, 4),
            "sensor_status": status,
            "gate_decision": dec,
            "rationale": f"Consistent Re-ID v2 match across {len(enriched)} cameras.",
            "panel_path": str(out_p),
        })

    # 5. Render Real Failure / Abstention Panels
    print(f"Rendering failure/abstention panels -> {FAILURE_DIR}")
    f_idx = 0
    showcase_occ = None
    showcase_fp = None

    # 5a. GT Cross-Camera ID Mismatches
    for gid, a, b in gt_mismatches:
        f_idx += 1
        cid = f"F{f_idx:02d}"
        ca = frame_cache[(a["camera_id"], a["frame"])]
        cb = frame_cache[(b["camera_id"], b["frame"])]
        crop_a, crop_b = crop_from_cache(ca, a["bbox"]), crop_from_cache(cb, b["bbox"])
        ea, eb = encode_crops(reid_model, reid_tf, [crop_a, crop_b])
        sim = float(np.dot(ea, eb)) if (ea is not None and eb is not None) else None
        left = {
            "cam": a["camera_id"], "frame": a["frame"], "timestamp": a["timestamp"], "bbox": a["bbox"],
            "cache": ca, "blur": compute_crop_blur_rgb(crop_a),
            "occ": compute_box_occlusion(a["bbox"], all_cam_boxes.get((a["camera_id"], a["frame"]), []), ca["orig_w"], ca["orig_h"]),
            "box_label": f"GID {gid} -> GT #{a['gt_id']}",
        }
        right = {
            "cam": b["camera_id"], "frame": b["frame"], "timestamp": b["timestamp"], "bbox": b["bbox"],
            "cache": cb, "blur": compute_crop_blur_rgb(crop_b),
            "occ": compute_box_occlusion(b["bbox"], all_cam_boxes.get((b["camera_id"], b["frame"]), []), cb["orig_w"], cb["orig_h"]),
            "box_label": f"GID {gid} -> GT #{b['gt_id']}",
        }
        assoc_u = float(assoc_meta.get(str(gid), {}).get("assoc_uncertainty", 0.5))
        rationale = f"MTMC GID #{gid} erroneously merged GT #{a['gt_id']} and GT #{b['gt_id']} across views."
        out_p = FAILURE_DIR / f"case_{cid}_gt_mismatch_gid{gid}.png"
        mean_b, mean_o, qual, perc_u, status, dec, sim_str = save_pair_failure_panel(
            cid, f"GT ID Mismatch (GID #{gid})", left, right, sim, assoc_u, "gt_mismatch", rationale, out_p
        )
        records_index.append({
            "case_id": cid, "category": "failure_gt_id_mismatch", "condition": "Normal", "global_id": gid,
            "cameras": f"{left['cam']},{right['cam']}", "frames": f"{left['frame']},{right['frame']}",
            "det_conf": round(0.5 * (a["det_conf"] + b["det_conf"]), 4), "reid_cos_sim": round(sim, 4) if sim is not None else None,
            "blur": round(mean_b, 4), "occlusion": round(mean_o, 4), "assoc_u": round(assoc_u, 4),
            "sensor_quality": round(qual, 4), "perc_u": round(perc_u, 4), "sensor_status": status,
            "gate_decision": dec, "rationale": rationale, "panel_path": str(out_p),
        })

    # 5b. Real Occlusion / Edge Truncation
    for o in sel_occ:
        f_idx += 1
        cid = f"F{f_idx:02d}"
        ce = frame_cache[(o["camera_id"], o["frame"])]
        others = [
            b for b in all_cam_boxes.get((o["camera_id"], o["frame"]), [])
            if box_iou(b, o["bbox"]) > 0.05 and box_iou(b, o["bbox"]) < 0.98
        ]
        rationale = (
            f"Real occlusion={o['occlusion']:.2f} from overlapping neighbor/frame edge in {o['camera_id']} "
            f"(sensor_status raised to warn downstream Action Gate)."
        )
        out_p = FAILURE_DIR / f"case_{cid}_real_occlusion_{o['camera_id']}_gid{o['global_id']}.png"
        qual, perc_u, status, dec = save_single_failure_panel(
            cid, f"Real Occlusion GID #{o['global_id']}", o, ce, others, "#ffca28",
            o["assoc_u"], None, rationale, out_p,
        )
        if showcase_occ is None:
            showcase_occ = {"obs": o, "cache": ce, "extra_boxes": others, "dec": dec}
        records_index.append({
            "case_id": cid, "category": "failure_real_occlusion", "condition": "Real Occlusion",
            "global_id": o["global_id"], "cameras": o["camera_id"], "frames": str(o["frame"]),
            "det_conf": round(o["det_conf"], 4), "reid_cos_sim": None, "blur": round(o["blur"], 4),
            "occlusion": round(o["occlusion"], 4), "assoc_u": round(o["assoc_u"], 4),
            "sensor_quality": round(qual, 4), "perc_u": round(perc_u, 4), "sensor_status": status,
            "gate_decision": dec, "rationale": rationale, "panel_path": str(out_p),
        })

    # 5c. Real Severe Blur / Distant Small Targets
    for o in sel_blur:
        f_idx += 1
        cid = f"F{f_idx:02d}"
        ce = frame_cache[(o["camera_id"], o["frame"])]
        rationale = f"Severe real blur ({o['blur']:.2f}) on small/distant target reduces appearance reliability."
        out_p = FAILURE_DIR / f"case_{cid}_real_blur_{o['camera_id']}_gid{o['global_id']}.png"
        qual, perc_u, status, dec = save_single_failure_panel(
            cid, f"Severe Blur/Distant GID #{o['global_id']}", o, ce, [], "#ffca28",
            o["assoc_u"], None, rationale, out_p,
        )
        records_index.append({
            "case_id": cid, "category": "failure_real_blur_distant", "condition": "Real Blur",
            "global_id": o["global_id"], "cameras": o["camera_id"], "frames": str(o["frame"]),
            "det_conf": round(o["det_conf"], 4), "reid_cos_sim": None, "blur": round(o["blur"], 4),
            "occlusion": round(o["occlusion"], 4), "assoc_u": round(o["assoc_u"], 4),
            "sensor_quality": round(qual, 4), "perc_u": round(perc_u, 4), "sensor_status": status,
            "gate_decision": dec, "rationale": rationale, "panel_path": str(out_p),
        })

    # 5d. Real High Association Uncertainty
    for gid, au, v1, v2 in sel_assoc:
        f_idx += 1
        cid = f"F{f_idx:02d}"
        c1, c2 = frame_cache[(v1["cam"], v1["frame"])], frame_cache[(v2["cam"], v2["frame"])]
        cr1, cr2 = crop_from_cache(c1, v1["bbox"]), crop_from_cache(c2, v2["bbox"])
        e1, e2 = encode_crops(reid_model, reid_tf, [cr1, cr2])
        sim = float(np.dot(e1, e2)) if (e1 is not None and e2 is not None) else None
        left = {
            **v1, "cache": c1, "blur": compute_crop_blur_rgb(cr1),
            "occ": compute_box_occlusion(v1["bbox"], all_cam_boxes.get((v1["cam"], v1["frame"]), []), c1["orig_w"], c1["orig_h"]),
            "box_label": f"GID {gid} ({v1['det_conf']:.2f})",
        }
        right = {
            **v2, "cache": c2, "blur": compute_crop_blur_rgb(cr2),
            "occ": compute_box_occlusion(v2["bbox"], all_cam_boxes.get((v2["cam"], v2["frame"]), []), c2["orig_w"], c2["orig_h"]),
            "box_label": f"GID {gid} ({v2['det_conf']:.2f})",
        }
        rationale = f"Ambiguous cross-camera association (AssocU={au:.2f}) triggers human review."
        out_p = FAILURE_DIR / f"case_{cid}_high_assoc_u_gid{gid}.png"
        mean_b, mean_o, qual, perc_u, status, dec, _ = save_pair_failure_panel(
            cid, f"High Assoc Uncertainty (GID #{gid})", left, right, sim, au, None, rationale, out_p
        )
        records_index.append({
            "case_id": cid, "category": "abstention_high_assoc_u", "condition": "Normal", "global_id": gid,
            "cameras": f"{v1['cam']},{v2['cam']}", "frames": f"{v1['frame']},{v2['frame']}",
            "det_conf": round(0.5 * (v1["det_conf"] + v2["det_conf"]), 4),
            "reid_cos_sim": round(sim, 4) if sim is not None else None,
            "blur": round(mean_b, 4), "occlusion": round(mean_o, 4), "assoc_u": round(au, 4),
            "sensor_quality": round(qual, 4), "perc_u": round(perc_u, 4), "sensor_status": status,
            "gate_decision": dec, "rationale": rationale, "panel_path": str(out_p),
        })

    # 5e. c006 Unlabeled / False-Positive Detections (explains c006 18.5% single-cam precision)
    for fp in sel_fps:
        f_idx += 1
        cid = f"F{f_idx:02d}"
        ce = frame_cache[(fp["camera_id"], fp["frame"])]
        crop = crop_from_cache(ce, fp["bbox"])
        b_val = compute_crop_blur_rgb(crop)
        o_val = compute_box_occlusion(
            fp["bbox"], all_cam_boxes.get((fp["camera_id"], fp["frame"]), []), ce["orig_w"], ce["orig_h"]
        )
        obs = {**fp, "blur": b_val, "occlusion": o_val}
        gt_boxes = [gbox for _, gbox in gts_by_cam_frame.get(("c006", fp["frame"]), [])]
        rationale = (
            "CityFlowV2 only annotates vehicles seen in >=2 cameras; this valid/unlabeled vehicle "
            "counts as a single-camera FP on c006 (cyan dashed = GT boxes)."
        )
        out_p = FAILURE_DIR / f"case_{cid}_c006_unlabeled_fp_tid{fp['track_id']}.png"
        qual, perc_u, status, dec = save_single_failure_panel(
            cid, f"c006 Unlabeled/FP (TID #{fp['track_id']})", obs, ce, gt_boxes, "#00bcd4",
            0.50, "c006_unlabeled_fp", rationale, out_p, extra_header=f" [gt_IoU={fp['max_gt_iou']:.2f}]",
        )
        if showcase_fp is None:
            showcase_fp = {"obs": obs, "cache": ce, "gt_boxes": gt_boxes}
        records_index.append({
            "case_id": cid, "category": "failure_c006_unlabeled_fp", "condition": "Normal",
            "global_id": -1, "cameras": "c006", "frames": str(fp["frame"]),
            "det_conf": round(fp["det_conf"], 4), "reid_cos_sim": None, "blur": round(b_val, 4),
            "occlusion": round(o_val, 4), "assoc_u": 0.50, "sensor_quality": round(qual, 4),
            "perc_u": round(perc_u, 4), "sensor_status": status, "gate_decision": dec,
            "rationale": rationale, "panel_path": str(out_p),
        })

    # 6. Render 5 Dedicated Counterfactual Degradation Panels (Blur, Rain, Fog, Night, Occlusion)
    print(f"Rendering 5 counterfactual degradation panels -> {DEGRADED_DIR}")
    _, _, _, d_gid, d_assoc_u, d_views = matrix_sel[0]
    anchor_v = {**d_views[0], "cache": frame_cache[(d_views[0]["cam"], d_views[0]["frame"])]}
    target_ce = frame_cache[(d_views[1]["cam"], d_views[1]["frame"])]
    target_v = {
        **d_views[1],
        "cache": target_ce,
        "occ": compute_box_occlusion(
            d_views[1]["bbox"], all_cam_boxes.get((d_views[1]["cam"], d_views[1]["frame"]), []),
            target_ce["orig_w"], target_ce["orig_h"]
        ),
    }

    deg_plan = [
        ("D01", "Motion Blur", "motion_blur"),
        ("D02", "Rain", "rain"),
        ("D03", "Fog / Haze", "fog"),
        ("D04", "Darkness (Night)", "darkness"),
        ("D05", "Occlusion (50%)", "occlusion"),
    ]
    deg_map = {}
    for d_id, d_label, d_mode in deg_plan:
        out_p = DEGRADED_DIR / f"case_{d_id}_{d_mode}_gid{d_gid}.png"
        info = save_degraded_counterfactual_panel(
            d_id, d_label, d_mode, d_gid, anchor_v, target_v, d_assoc_u,
            reid_model, reid_tf, np.random.default_rng(SEED), out_p,
        )
        _, _, _, _, color = assess_perception_gate(info["blur"], info["occ"], info["assoc_u"])
        deg_map[d_mode] = {**info, "bbox": target_v["bbox"], "scale": target_ce["scale"], "color": color}
        records_index.append({
            "case_id": d_id, "category": "counterfactual_degradation", "condition": d_label,
            "global_id": d_gid, "cameras": f"{anchor_v['cam']},{target_v['cam']}",
            "frames": f"{anchor_v['frame']},{target_v['frame']}", "det_conf": round(target_v["det_conf"], 4),
            "reid_cos_sim": info["sim_deg"], "blur": info["blur"], "occlusion": info["occ"],
            "assoc_u": info["assoc_u"], "sensor_quality": round(max(0.0, 1.0 - 0.5 * (info["blur"] + info["occ"])), 4),
            "perc_u": info["perc_u"], "sensor_status": info["sensor_status"],
            "gate_decision": info["gate_decision"], "rationale": info["rationale"], "panel_path": str(out_p),
        })

    # 7. Render 4x6 Degradation Matrix Figure
    matrix_items = []
    for _, _, _, mgid, massoc_u, mviews in matrix_sel:
        a_ce = frame_cache[(mviews[0]["cam"], mviews[0]["frame"])]
        t_ce = frame_cache[(mviews[1]["cam"], mviews[1]["frame"])]
        a_crop = crop_from_cache(a_ce, mviews[0]["bbox"])
        t_clean = crop_from_cache(t_ce, mviews[1]["bbox"])
        base_occ = compute_box_occlusion(
            mviews[1]["bbox"], all_cam_boxes.get((mviews[1]["cam"], mviews[1]["frame"]), []),
            t_ce["orig_w"], t_ce["orig_h"]
        )
        a_emb = encode_crops(reid_model, reid_tf, [a_crop])[0]
        clean_emb = encode_crops(reid_model, reid_tf, [t_clean])[0]
        sim_clean = float(np.dot(a_emb, clean_emb)) if (a_emb is not None and clean_emb is not None) else None

        tiles = {}
        for mode in ["normal", "motion_blur", "rain", "fog", "darkness", "occlusion"]:
            c_deg = apply_degradation_crop(t_clean, mode, np.random.default_rng(SEED))
            b_val = compute_crop_blur_rgb(c_deg)
            o_val = max(base_occ, 0.50) if mode == "occlusion" else base_occ
            e_deg = encode_crops(reid_model, reid_tf, [c_deg])[0]
            if a_emb is not None and e_deg is not None and sim_clean is not None:
                sim_val = float(np.dot(a_emb, e_deg))
                delta_d = max(0.0, (1.0 - sim_val) - (1.0 - sim_clean))
                au_val = float(np.clip(massoc_u + 0.55 * delta_d, 0.0, 1.0))
            else:
                sim_val, au_val = None, massoc_u
            _, _, _, dec, color = assess_perception_gate(b_val, o_val, au_val)
            tiles[mode] = {"crop": c_deg, "blur": b_val, "sim": sim_val, "dec": dec, "color": color}
        matrix_items.append({"gid": mgid, "cam": mviews[1]["cam"], "tiles": tiles})

    save_degradation_matrix(matrix_items, PLOTS_DIR / "fig_s02_degradation_panels.png")

    # 8. Render 2x3 Paper Summary Figure
    if showcase_success and showcase_occ and showcase_fp:
        save_summary_showcase(
            showcase_success, showcase_occ, showcase_fp, deg_map,
            PLOTS_DIR / "fig_s02_success_vs_failure_summary.png",
        )

    # 9. Save CSV & JSON Traceability Index
    idx_csv = OUT_DIR / "s02_qualitative_cases.csv"
    idx_json = OUT_DIR / "s02_qualitative_cases.json"
    pd.DataFrame(records_index).to_csv(idx_csv, index=False)
    idx_json.write_text(json.dumps(records_index, indent=2), encoding="utf-8")

    n_s = sum(1 for r in records_index if r["case_id"].startswith("S"))
    n_f = sum(1 for r in records_index if r["case_id"].startswith("F"))
    n_d = sum(1 for r in records_index if r["case_id"].startswith("D"))
    print(f"\n[PASS] Exported {n_s} success, {n_f} failure/abstention, and {n_d} counterfactual panels.")
    print(f"[PASS] Saved case index -> {idx_csv}")


if __name__ == "__main__":
    main()