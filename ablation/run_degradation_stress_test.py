import numpy as np
if not hasattr(np, "asfarray"):
    np.asfarray = lambda a, dtype=float: np.asarray(a, dtype=dtype)

import cv2
import torch
import torch.nn as nn
import torch.nn.functional as F
import pandas as pd
import motmetrics as mm
import matplotlib.pyplot as plt
from pathlib import Path
from itertools import combinations
from collections import defaultdict
from scipy.optimize import linear_sum_assignment
from torchvision import transforms, models

# --- PATHS & CONFIG ---
S02_DIR = Path(r"D:\AICity22_Track1_MTMC_Tracking\validation\S02")
TRACKS_DIR = Path(r"C:\Users\LENOVO\EVI-VLA\results\s02_tracks_filtered")
CKPT_PATH = Path(r"C:\Users\LENOVO\EVI-VLA\checkpoints\reid_resnet50_cityflow_v2.pth")
OUT_CSV = Path(r"C:\Users\LENOVO\EVI-VLA\results\s02_degradation_stress_test.csv")
PLOTS_DIR = Path(r"C:\Users\LENOVO\EVI-VLA\results\plots")
PLOTS_DIR.mkdir(parents=True, exist_ok=True)

CAMS = ["c006", "c007", "c008", "c009"]
DEVICE = "xpu" if hasattr(torch, "xpu") and torch.xpu.is_available() else "cpu"
SAMPLES_PER_TRACK = 8
BATCH_SIZE = 64
MAX_GPS = 18.0
MAX_REID = 0.75
SEED = 42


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


def compute_crop_blur_rgb(crop_rgb: np.ndarray) -> float:
    if crop_rgb.size == 0 or crop_rgb.shape[0] < 8 or crop_rgb.shape[1] < 8:
        return 1.0
    gray = cv2.cvtColor(crop_rgb, cv2.COLOR_RGB2GRAY)
    gray = cv2.resize(gray, (128, 128), interpolation=cv2.INTER_AREA)
    lap_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    return float(np.clip(1.0 / (1.0 + (lap_var / 350.0)), 0.0, 1.0))


def apply_degradation(crop_rgb: np.ndarray, mode: str, rng: np.random.Generator) -> np.ndarray:
    if mode == "normal":
        return crop_rgb
    elif mode == "motion_blur":
        k = 15
        kernel = np.zeros((k, k), dtype=np.float32)
        kernel[k // 2, :] = 1.0 / k
        return cv2.filter2D(crop_rgb, -1, kernel)
    elif mode == "rain":
        h, w = crop_rgb.shape[:2]
        # Overcast wet-weather contrast drop + light atmospheric mist
        mist = np.full_like(crop_rgb, 185, dtype=np.uint8)
        wet = cv2.addWeighted(crop_rgb, 0.72, mist, 0.28, -10.0)
        # Translucent slanted rain streaks scaled to vehicle crop size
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
    elif mode == "fog":
        haze = np.full_like(crop_rgb, 215, dtype=np.uint8)
        fogged = cv2.addWeighted(crop_rgb, 0.40, haze, 0.60, 0)
        return cv2.GaussianBlur(fogged, (5, 5), 1.2)
    elif mode == "darkness":
        dark = (crop_rgb.astype(np.float32) * 0.22)
        noise = rng.normal(0.0, 6.0, dark.shape).astype(np.float32)
        return np.clip(dark + noise, 0, 255).astype(np.uint8)
    return crop_rgb


@torch.no_grad()
def encode_crops(model, tf, crops_rgb):
    feats = []
    for i in range(0, len(crops_rgb), BATCH_SIZE):
        batch = torch.stack([tf(c) for c in crops_rgb[i : i + BATCH_SIZE]]).to(DEVICE)
        emb = model(batch)
        feats.append(emb.cpu().numpy())
    return np.vstack(feats)


def load_img_to_gps_homography(cam_id: str) -> np.ndarray:
    cal_path = S02_DIR / cam_id / "calibration.txt"
    H = None
    for line in cal_path.read_text().splitlines():
        if ";" in line:
            rhs = line.split(":", 1)[1] if ":" in line else line
            rows = [list(map(float, r.strip().split())) for r in rhs.strip().split(";") if r.strip()]
            if len(rows) == 3 and all(len(r) == 3 for r in rows):
                H = np.array(rows, dtype=np.float64)
                break
    pt = np.array([500.0, 500.0, 1.0])
    p_fwd = H @ pt
    p_fwd = p_fwd[:2] / p_fwd[2]
    if 20.0 < abs(p_fwd[0]) < 90.0 and 50.0 < abs(p_fwd[1]) < 180.0:
        return H
    return np.linalg.inv(H)


def project_bottom_center_to_gps(df: pd.DataFrame, H_img2gps: np.ndarray):
    cx = (df["x1"].values + df["x2"].values) / 2.0
    by = df["y2"].values
    pts = np.vstack([cx, by, np.ones_like(cx)])
    world = H_img2gps @ pts
    return world[0] / world[2], world[1] / world[2]


def gps_dist_meters(lat1, lon1, lat2, lon2):
    lat_mean = np.radians((lat1 + lat2) * 0.5)
    dlat = (lat1 - lat2) * 111320.0
    dlon = (lon1 - lon2) * 111320.0 * np.cos(lat_mean)
    return np.hypot(dlat, dlon)


def compute_track_gps_distance(tr1, tr2):
    t1, lat1, lon1 = tr1
    t2, lat2, lon2 = tr2
    idx = np.clip(np.searchsorted(t2, t1), 0, len(t2) - 1)
    mask = np.abs(t1 - t2[idx]) <= 0.15
    if mask.sum() >= 3:
        dists = gps_dist_meters(lat1[mask], lon1[mask], lat2[idx[mask]], lon2[idx[mask]])
        return float(np.median(dists)), True
    return 1e6, False


def box_iou_matrix(gt_xywh, pr_xywh):
    if len(gt_xywh) == 0 or len(pr_xywh) == 0:
        return np.zeros((len(gt_xywh), len(pr_xywh)), dtype=np.float64)
    g_x1, g_y1 = gt_xywh[:, 0:1], gt_xywh[:, 1:2]
    g_x2, g_y2 = g_x1 + gt_xywh[:, 2:3], g_y1 + gt_xywh[:, 3:4]
    p_x1, p_y1 = pr_xywh[:, 0:1].T, pr_xywh[:, 1:2].T
    p_x2, p_y2 = p_x1 + pr_xywh[:, 2:3].T, p_y1 + pr_xywh[:, 3:4].T
    ix1, iy1 = np.maximum(g_x1, p_x1), np.maximum(g_y1, p_y1)
    ix2, iy2 = np.minimum(g_x2, p_x2), np.minimum(g_y2, p_y2)
    inter = np.maximum(0.0, ix2 - ix1) * np.maximum(0.0, iy2 - iy1)
    area_g = gt_xywh[:, 2:3] * gt_xywh[:, 3:4]
    area_p = (pr_xywh[:, 2:3] * pr_xywh[:, 3:4]).T
    return inter / np.maximum(area_g + area_p - inter, 1e-8)


def compute_hota(gts, mtmc_all):
    alphas = np.arange(0.05, 0.96, 0.05)
    frame_pairs = []
    gt_counts, pr_counts = defaultdict(int), defaultdict(int)
    for cam in CAMS:
        gt = gts[cam]
        pr = mtmc_all[mtmc_all["camera_id"] == cam].copy()
        if len(pr) > 0:
            pr["w"] = pr["x2"] - pr["x1"]
            pr["h"] = pr["y2"] - pr["y1"]
        for gid in gt["id"].values:
            gt_counts[int(gid)] += 1
        if len(pr) > 0:
            for pid in pr["global_id"].values:
                pr_counts[int(pid)] += 1
        gt_by_f = {f: grp for f, grp in gt.groupby("frame")}
        pr_by_f = {f: grp for f, grp in pr.groupby("frame")} if len(pr) > 0 else {}
        for f in sorted(set(gt_by_f.keys()) | set(pr_by_f.keys())):
            g_f, p_f = gt_by_f.get(f), pr_by_f.get(f)
            g_ids = g_f["id"].values.astype(int) if g_f is not None else np.array([], dtype=int)
            p_ids = p_f["global_id"].values.astype(int) if p_f is not None else np.array([], dtype=int)
            g_boxes = g_f[["x", "y", "w", "h"]].values if g_f is not None else np.empty((0, 4))
            p_boxes = p_f[["x1", "y1", "w", "h"]].values if p_f is not None else np.empty((0, 4))
            frame_pairs.append((g_ids, p_ids, box_iou_matrix(g_boxes, p_boxes)))
    total_gt, total_pr = sum(gt_counts.values()), sum(pr_counts.values())
    hotas = []
    for alpha in alphas:
        tp = 0
        tpa = defaultdict(int)
        for g_ids, p_ids, iou in frame_pairs:
            if iou.size == 0:
                continue
            cost = np.where(iou >= alpha, 1.0 - iou, 1e6)
            r_ind, c_ind = linear_sum_assignment(cost)
            for r, c in zip(r_ind, c_ind):
                if iou[r, c] >= alpha:
                    tp += 1
                    tpa[(int(g_ids[r]), int(p_ids[c]))] += 1
        deta = tp / max(tp + (total_pr - tp) + (total_gt - tp), 1)
        assa = (
            sum(cnt * (cnt / (gt_counts[g] + pr_counts[p] - cnt)) for (g, p), cnt in tpa.items()) / tp
            if tp > 0 else 0.0
        )
        hotas.append(np.sqrt(deta * assa))
    return float(np.mean(hotas))


def evaluate_condition(name, cam_ids, track_ids, embs, track_blurs, tracks, gts, base_gps_mats, dropout_rate=0.0):
    rng = np.random.default_rng(SEED)

    # Apply random camera-frame dropout if requested
    eff_tracks = {}
    for cam in CAMS:
        df = tracks[cam].copy()
        if dropout_rate > 0.0:
            unique_frames = df["frame"].unique()
            keep_mask = rng.random(len(unique_frames)) >= dropout_rate
            kept_frames = set(unique_frames[keep_mask])
            df = df[df["frame"].isin(kept_frames)].copy()
        eff_tracks[cam] = df

    # Run Homography + Re-ID Hungarian matching
    candidate_edges = []
    for (c1, c2), (idx1, idx2, gps_mat, ovlp_mat) in base_gps_mats.items():
        reid_mat = 1.0 - (embs[idx1] @ embs[idx2].T)
        valid = (gps_mat <= MAX_GPS) & (reid_mat <= MAX_REID) & ovlp_mat
        cost = np.where(valid, 0.55 * (gps_mat / MAX_GPS) + 0.45 * reid_mat, 100.0)
        row_ind, col_ind = linear_sum_assignment(cost)
        for r, c in zip(row_ind, col_ind):
            if valid[r, c]:
                row_other = np.delete(cost[r], c)
                col_other = np.delete(cost[:, c], r)
                second_best = min(
                    float(row_other.min()) if len(row_other) else 1.0,
                    float(col_other.min()) if len(col_other) else 1.0,
                    1.0,
                )
                margin = max(0.0, second_best - float(cost[r, c]))
                candidate_edges.append((float(cost[r, c]), int(idx1[r]), int(idx2[c]), margin))

    candidate_edges.sort(key=lambda x: x[0])
    parent = list(range(len(cam_ids)))
    cluster_cams = [{cam_ids[i]} for i in range(len(cam_ids))]
    accepted_edges = []

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for cost_val, u, v, margin in candidate_edges:
        ru, rv = find(u), find(v)
        if ru != rv and cluster_cams[ru].isdisjoint(cluster_cams[rv]):
            parent[rv] = ru
            cluster_cams[ru] |= cluster_cams[rv]
            accepted_edges.append((u, v, cost_val, margin))

    clusters = defaultdict(list)
    for i in range(len(cam_ids)):
        clusters[find(i)].append(i)

    local_to_global = {}
    gid = 0
    for root, members in clusters.items():
        if len(cluster_cams[root]) >= 2:
            gid += 1
            for m in members:
                local_to_global[(str(cam_ids[m]), int(track_ids[m]))] = gid

    # Compute Association Uncertainty across accepted edges (plus dropout penalty)
    edge_uncertainties = []
    for _, _, cost_val, margin in accepted_edges:
        assoc_conf = float(np.clip(0.6 * (1.0 - cost_val) + 0.4 * min(margin / 0.3, 1.0), 0.0, 1.0))
        edge_uncertainties.append(1.0 - assoc_conf)
    mean_assoc_u = float(np.mean(edge_uncertainties)) if edge_uncertainties else 1.0

    # Combine visual blur + association uncertainty + dropout rate into overall perception uncertainty
    mean_blur = float(np.mean(track_blurs))
    sensor_risk = float(np.clip(0.45 * mean_blur + 0.35 * mean_assoc_u + 0.20 * dropout_rate, 0.0, 1.0))
    degraded_pct = float(np.mean((track_blurs > 0.65) | (dropout_rate >= 0.25)) * 100.0)

    # Evaluate MTMC metrics
    mtmc_dfs = []
    acc = mm.MOTAccumulator(auto_id=True)
    for cam in CAMS:
        gt = gts[cam]
        pred = eff_tracks[cam].copy()
        pred["global_id"] = pred["track_id"].map(lambda tid: local_to_global.get((cam, int(tid)), -1))
        pred = pred[pred["global_id"] != -1]
        mtmc_dfs.append(pred)
        if len(pred) > 0:
            pred["w"] = pred["x2"] - pred["x1"]
            pred["h"] = pred["y2"] - pred["y1"]

        all_frames = sorted(set(gt["frame"].unique()).union(set(pred["frame"].unique()) if len(pred) else set()))
        for f in all_frames:
            g_f = gt[gt["frame"] == f]
            p_f = pred[pred["frame"] == f] if len(pred) else pred
            p_boxes = p_f[["x1", "y1", "w", "h"]].values if len(p_f) else np.empty((0, 4))
            dists = mm.distances.iou_matrix(g_f[["x", "y", "w", "h"]].values, p_boxes, max_iou=0.5)
            acc.update(g_f["id"].tolist(), p_f["global_id"].tolist() if len(p_f) else [], dists)

    mtmc_all = pd.concat(mtmc_dfs, ignore_index=True)
    mh = mm.metrics.create()
    m = mh.compute(acc, metrics=["idf1", "mota", "num_switches", "recall", "precision"]).iloc[0]
    hota = compute_hota(gts, mtmc_all)

    return {
        "condition": name,
        "idf1": round(float(m["idf1"]) * 100.0, 2),
        "hota": round(hota * 100.0, 2),
        "mota": round(float(m["mota"]) * 100.0, 2),
        "idsw": int(m["num_switches"]),
        "recall": round(float(m["recall"]) * 100.0, 2),
        "precision": round(float(m["precision"]) * 100.0, 2),
        "mean_blur": round(mean_blur, 4),
        "assoc_uncertainty": round(mean_assoc_u, 4),
        "perception_uncertainty": round(sensor_risk, 4),
        "degraded_flag_pct": round(degraded_pct, 1),
    }


def plot_degradation_results(df: pd.DataFrame):
    plt.rcParams.update({"font.size": 10.5, "axes.grid": True, "grid.alpha": 0.3})
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.2, 5.1), dpi=300)

    x = np.arange(len(df))
    labels = df["condition"].tolist()
    width = 0.35

    # Left panel: Tracking Performance Degradation (IDF1 & HOTA)
    b1 = ax1.bar(x - width / 2, df["idf1"], width, label="IDF1 (%)", color="#1f77b4", edgecolor="black", linewidth=0.5)
    b2 = ax1.bar(x + width / 2, df["hota"], width, label="HOTA (%)", color="#2ca02c", edgecolor="black", linewidth=0.5)
    ax1.set_title("Tracking Accuracy Under Sensor Degradation (S02)", fontweight="bold")
    ax1.set_ylabel("Score (%)")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, rotation=22, ha="right")
    ax1.set_ylim(0, 50)
    ax1.legend(loc="upper right", frameon=True)
    for bar in list(b1) + list(b2):
        h = bar.get_height()
        ax1.annotate(
            f"{h:.1f}",
            (bar.get_x() + bar.get_width() / 2, h),
            ha="center",
            va="bottom",
            fontsize=8.5,
            xytext=(0, 2),
            textcoords="offset points",
        )

    # Right panel: Uncertainty & Quality Risk Response (Proving EVI-VLA Early Warning)
    ax2.plot(x, df["mean_blur"], "o-", linewidth=2.3, color="#d62728", label="Visual Blur Risk (0-1)")
    ax2.plot(x, df["assoc_uncertainty"], "s--", linewidth=2.2, color="#ff7f0e", label="Association Uncertainty (0-1)")
    ax2.plot(x, df["perception_uncertainty"], "^-", linewidth=2.5, color="#9467bd", label="Combined Perception Uncertainty")
    ax2.set_title("Uncertainty Signal Response Under Degradation", fontweight="bold")
    ax2.set_ylabel("Uncertainty / Risk Score (0-1)")
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, rotation=22, ha="right")
    ax2.set_ylim(0, 1.05)
    ax2.legend(loc="upper left", frameon=True)

    plt.tight_layout()
    out_path = PLOTS_DIR / "fig_performance_vs_degradation.png"
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved figure -> {out_path}")


def main():
    print(f"Loading Re-ID v2 checkpoint on {DEVICE}...")
    model, tf = load_v2_reid()

    # 1. Load tracks, GPS projections, GT, and extract clean crops ONCE into RAM
    tracks, gts, track_gps = {}, {}, {}
    track_crops_clean = {}   # (cam, tid) -> list of RGB crops

    for cam in CAMS:
        H = load_img_to_gps_homography(cam)
        df = pd.read_csv(TRACKS_DIR / f"{cam}_tracks.csv")
        lat, lon = project_bottom_center_to_gps(df, H)
        df["lat"], df["lon"] = lat, lon
        tracks[cam] = df

        frame_requests = {}
        for tid, grp in df.groupby("track_id"):
            grp = grp.sort_values("timestamp")
            track_gps[(cam, int(tid))] = (grp["timestamp"].values, grp["lat"].values, grp["lon"].values)
            idxs = np.linspace(0, len(grp) - 1, min(SAMPLES_PER_TRACK, len(grp)), dtype=int)
            for _, row in grp.iloc[idxs].iterrows():
                frame_requests.setdefault(int(row["frame"]), []).append(
                    (int(tid), int(row["x1"]), int(row["y1"]), int(row["x2"]), int(row["y2"]))
                )

        cap = cv2.VideoCapture(str(S02_DIR / cam / "vdo.avi"))
        f_idx = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            f_idx += 1
            if f_idx in frame_requests:
                h, w = frame.shape[:2]
                for tid, x1, y1, x2, y2 in frame_requests[f_idx]:
                    x1, y1, x2, y2 = max(0, x1), max(0, y1), min(w, x2), min(h, y2)
                    if x2 - x1 >= 10 and y2 - y1 >= 10:
                        crop_rgb = cv2.cvtColor(frame[y1:y2, x1:x2], cv2.COLOR_BGR2RGB)
                        track_crops_clean.setdefault((cam, tid), []).append(crop_rgb)
        cap.release()
        gts[cam] = pd.read_csv(
            S02_DIR / cam / "gt" / "gt.txt",
            header=None,
            names=["frame", "id", "x", "y", "w", "h", "conf", "wx", "wy", "wz"],
        )
        print(f"{cam}: cached clean crops for {sum(1 for k in track_crops_clean if k[0] == cam)} tracklets.")

    track_keys = sorted(track_crops_clean.keys())
    cam_ids = np.array([k[0] for k in track_keys])
    track_ids = np.array([k[1] for k in track_keys])

    # Precompute pairwise GPS distance matrices once
    cam_to_indices = {c: np.where(cam_ids == c)[0] for c in CAMS}
    base_gps_mats = {}
    for c1, c2 in combinations(CAMS, 2):
        idx1, idx2 = cam_to_indices[c1], cam_to_indices[c2]
        gps_mat = np.full((len(idx1), len(idx2)), 1e6, dtype=np.float64)
        ovlp_mat = np.zeros((len(idx1), len(idx2)), dtype=bool)
        for i, a in enumerate(idx1):
            tr1 = track_gps[(c1, int(track_ids[a]))]
            for j, b in enumerate(idx2):
                tr2 = track_gps[(c2, int(track_ids[b]))]
                d, ovlp = compute_track_gps_distance(tr1, tr2)
                gps_mat[i, j], ovlp_mat[i, j] = d, ovlp
        base_gps_mats[(c1, c2)] = (idx1, idx2, gps_mat, ovlp_mat)

    def build_embs_and_blurs(visual_mode: str):
        rng = np.random.default_rng(SEED)
        flat_crops, flat_tidx = [], []
        for idx, key in enumerate(track_keys):
            for c in track_crops_clean[key]:
                flat_crops.append(apply_degradation(c, visual_mode, rng))
                flat_tidx.append(idx)

        crop_blurs = [compute_crop_blur_rgb(c) for c in flat_crops]
        crop_embs = encode_crops(model, tf, flat_crops)

        embs = np.zeros((len(track_keys), crop_embs.shape[1]), dtype=np.float32)
        blurs = np.zeros(len(track_keys), dtype=np.float32)
        by_t = defaultdict(list)
        blur_by_t = defaultdict(list)
        for tidx, emb, b in zip(flat_tidx, crop_embs, crop_blurs):
            by_t[tidx].append(emb)
            blur_by_t[tidx].append(b)
        for tidx in range(len(track_keys)):
            m_emb = np.mean(by_t[tidx], axis=0)
            embs[tidx] = m_emb / (np.linalg.norm(m_emb) + 1e-8)
            blurs[tidx] = float(np.mean(blur_by_t[tidx]))
        return embs, blurs

    # 2. Evaluate all 7 conditions (Section 11 full camera degradation matrix)
    clean_embs, clean_blurs = build_embs_and_blurs("normal")

    test_plan = [
        ("Normal",            "normal",      0.00),
        ("10% Cam Dropout",   "normal",      0.10),
        ("30% Cam Dropout",   "normal",      0.30),
        ("Motion Blur",       "motion_blur", 0.00),
        ("Rain",              "rain",        0.00),
        ("Fog / Haze",        "fog",         0.00),
        ("Darkness (Night)",  "darkness",    0.00),
    ]

    results = []
    print(f"\n{'Condition':<18} | {'IDF1':>6} {'HOTA':>6} {'MOTA':>7} {'IDSW':>5} | {'Blur':>6} {'AssocU':>7} {'PercU':>7} {'Deg%':>6}")
    print("-" * 82)

    for label, vmode, drop_p in test_plan:
        if vmode == "normal":
            embs, blurs = clean_embs, clean_blurs
        else:
            embs, blurs = build_embs_and_blurs(vmode)

        res = evaluate_condition(label, cam_ids, track_ids, embs, blurs, tracks, gts, base_gps_mats, dropout_rate=drop_p)
        results.append(res)
        print(
            f"{res['condition']:<18} | {res['idf1']:5.1f}% {res['hota']:5.1f}% {res['mota']:6.1f}% {res['idsw']:5d} | "
            f"{res['mean_blur']:6.3f} {res['assoc_uncertainty']:7.3f} {res['perception_uncertainty']:7.3f} {res['degraded_flag_pct']:5.1f}%"
        )

    df_res = pd.DataFrame(results)
    df_res.to_csv(OUT_CSV, index=False)
    print(f"\nSaved stress-test table -> {OUT_CSV}")
    plot_degradation_results(df_res)


if __name__ == "__main__":
    main()