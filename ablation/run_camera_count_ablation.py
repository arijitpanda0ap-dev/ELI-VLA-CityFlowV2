import numpy as np
if not hasattr(np, "asfarray"):
    np.asfarray = lambda a, dtype=float: np.asarray(a, dtype=dtype)

import pandas as pd
import motmetrics as mm
import matplotlib.pyplot as plt
from pathlib import Path
from itertools import combinations
from collections import defaultdict
from scipy.optimize import linear_sum_assignment

# --- PATHS & BEST PHASE A CONFIG ---
S02_DIR = Path(r"D:\AICity22_Track1_MTMC_Tracking\validation\S02")
TRACKS_DIR = Path(r"C:\Users\LENOVO\EVI-VLA\results\s02_tracks_filtered")
FEAT_NPZ = Path(r"C:\Users\LENOVO\EVI-VLA\results\s02_reid_v2_features.npz")
OUT_CSV = Path(r"C:\Users\LENOVO\EVI-VLA\results\s02_camera_ablation.csv")
PLOTS_DIR = Path(r"C:\Users\LENOVO\EVI-VLA\results\plots")
PLOTS_DIR.mkdir(parents=True, exist_ok=True)

CAMS = ["c006", "c007", "c008", "c009"]
MAX_GPS = 18.0
MAX_REID = 0.75
OVLP_ONLY = True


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


def compute_hota_subset(sub_cams, gts, mtmc_all):
    alphas = np.arange(0.05, 0.96, 0.05)
    frame_pairs = []
    gt_counts, pr_counts = defaultdict(int), defaultdict(int)

    for cam in sub_cams:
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


def eval_subset(sub_cams, cam_ids, track_ids, tracks, gts, pair_mats):
    if len(sub_cams) == 1:
        cam = sub_cams[0]
        df = tracks[cam].copy()
        df["global_id"] = df["track_id"].astype(int)
        mtmc_all = df
    else:
        candidate_edges = []
        for c1, c2 in combinations(sub_cams, 2):
            key = (c1, c2) if (c1, c2) in pair_mats else (c2, c1)
            idx1, idx2, reid_mat, gps_mat, ovlp_mat = pair_mats[key]
            valid = (gps_mat <= MAX_GPS) & (reid_mat <= MAX_REID)
            if OVLP_ONLY:
                valid = valid & ovlp_mat
            cost = np.where(valid, 0.55 * (gps_mat / MAX_GPS) + 0.45 * reid_mat, 100.0)
            row_ind, col_ind = linear_sum_assignment(cost)
            for r, c in zip(row_ind, col_ind):
                if valid[r, c]:
                    candidate_edges.append((float(cost[r, c]), int(idx1[r]), int(idx2[c])))

        candidate_edges.sort(key=lambda x: x[0])
        parent = list(range(len(cam_ids)))
        cluster_cams = [{cam_ids[i]} for i in range(len(cam_ids))]

        def find(x):
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        for _, u, v in candidate_edges:
            ru, rv = find(u), find(v)
            if ru != rv and cluster_cams[ru].isdisjoint(cluster_cams[rv]):
                parent[rv] = ru
                cluster_cams[ru] |= cluster_cams[rv]

        clusters = defaultdict(list)
        for i in range(len(cam_ids)):
            if cam_ids[i] in sub_cams:
                clusters[find(i)].append(i)

        local_to_global = {}
        gid = 0
        for root, members in clusters.items():
            if len(cluster_cams[root]) >= 2:
                gid += 1
                for m in members:
                    local_to_global[(str(cam_ids[m]), int(track_ids[m]))] = gid

        dfs = []
        for cam in sub_cams:
            df = tracks[cam].copy()
            df["global_id"] = df["track_id"].map(lambda tid: local_to_global.get((cam, int(tid)), -1))
            dfs.append(df[df["global_id"] != -1])
        mtmc_all = pd.concat(dfs, ignore_index=True)

    # Evaluate MOT metrics on sub_cams
    acc = mm.MOTAccumulator(auto_id=True)
    for cam in sub_cams:
        gt = gts[cam]
        pred = mtmc_all[mtmc_all["camera_id"] == cam].copy()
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

    mh = mm.metrics.create()
    m = mh.compute(acc, metrics=["idf1", "mota", "num_switches", "recall", "precision"]).iloc[0]
    hota = compute_hota_subset(sub_cams, gts, mtmc_all)

    return {
        "num_cameras": len(sub_cams),
        "subset": "+".join(sub_cams),
        "idf1": float(m["idf1"]) * 100.0,
        "hota": hota * 100.0,
        "mota": float(m["mota"]) * 100.0,
        "idsw": int(m["num_switches"]),
        "recall": float(m["recall"]) * 100.0,
        "precision": float(m["precision"]) * 100.0,
    }


def plot_performance_vs_cameras(summary_df: pd.DataFrame):
    plt.rcParams.update({"font.size": 11, "axes.grid": True, "grid.alpha": 0.3})
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 4.8), dpi=300)

    ks = summary_df["num_cameras"].values

    # Left panel: IDF1, HOTA, Recall, Precision
    for col, label, marker, color in [
        ("idf1", "IDF1 (%)", "o", "#1f77b4"),
        ("hota", "HOTA (%)", "s", "#2ca02c"),
        ("precision", "Precision (%)", "^", "#ff7f0e"),
        ("recall", "Recall (%)", "D", "#9467bd"),
    ]:
        ax1.errorbar(
            ks, summary_df[f"{col}_mean"], yerr=summary_df[f"{col}_std"],
            label=label, marker=marker, linewidth=2.2, capsize=4, color=color
        )
    ax1.set_title("Tracking Accuracy vs. Number of Cameras (S02)", fontweight="bold")
    ax1.set_xlabel("Number of Cameras (K)")
    ax1.set_ylabel("Score (%)")
    ax1.set_xticks(ks)
    ax1.set_ylim(0, 75)
    ax1.legend(loc="best", frameon=True)

    # Right panel: MOTA (left y-axis) & IDSW (right y-axis)
    color_mota = "#d62728"
    color_idsw = "#17becf"
    l1 = ax2.errorbar(
        ks, summary_df["mota_mean"], yerr=summary_df["mota_std"],
        label="MOTA (%) ↑", marker="o", linewidth=2.2, capsize=4, color=color_mota
    )
    ax2.axhline(0, color="gray", linestyle="--", linewidth=1.0, alpha=0.7)
    ax2.set_xlabel("Number of Cameras (K)")
    ax2.set_ylabel("MOTA (%)", color=color_mota)
    ax2.tick_params(axis="y", labelcolor=color_mota)
    ax2.set_xticks(ks)

    ax2_r = ax2.twinx()
    ax2_r.grid(False)
    l2 = ax2_r.errorbar(
        ks, summary_df["idsw_mean"], yerr=summary_df["idsw_std"],
        label="ID Switches ↓", marker="s", linestyle="--", linewidth=2.2, capsize=4, color=color_idsw
    )
    ax2_r.set_ylabel("ID Switches (IDSW)", color=color_idsw)
    ax2_r.tick_params(axis="y", labelcolor=color_idsw)
    ax2.set_title("MOTA & Identity Switches vs. Cameras (S02)", fontweight="bold")

    lines = [l1, l2]
    labels = [l.get_label() for l in lines]
    ax2.legend(lines, labels, loc="center right", frameon=True)

    plt.tight_layout()
    out_path = PLOTS_DIR / "fig_performance_vs_cameras.png"
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved figure -> {out_path}")


def plot_reid_training_loss():
    # Exact logged training curves from ResNet50-ReID v1 (15 ep) and v2 (10 ep, 5x coverage + BF16)
    ep_v1 = np.arange(1, 16)
    tot_v1 = [7.0399, 6.4043, 6.0355, 5.6089, 5.0490, 4.5524, 4.1052, 3.6858, 3.2759, 3.0253, 2.8293, 2.6626, 2.5995, 2.5241, 2.4561]
    id_v1  = [6.2419, 5.9206, 5.5424, 5.1201, 4.5616, 4.0822, 3.6461, 3.2599, 2.9007, 2.6593, 2.4889, 2.3482, 2.2757, 2.1989, 2.1605]
    tri_v1 = [0.7980, 0.4837, 0.4932, 0.4888, 0.4874, 0.4702, 0.4592, 0.4259, 0.3751, 0.3660, 0.3403, 0.3144, 0.3238, 0.3251, 0.2956]

    ep_v2 = np.arange(1, 11)
    tot_v2 = [6.3964, 4.3925, 2.4826, 1.7622, 1.5611, 1.4598, 1.3934, 1.3155, 1.2701, 1.2403]
    id_v2  = [5.7664, 3.9145, 2.1556, 1.5447, 1.3922, 1.3144, 1.2678, 1.2134, 1.1841, 1.1653]
    tri_v2 = [0.6300, 0.4780, 0.3270, 0.2176, 0.1690, 0.1454, 0.1257, 0.1021, 0.0860, 0.0750]

    plt.rcParams.update({"font.size": 11, "axes.grid": True, "grid.alpha": 0.3})
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 4.6), dpi=300)

    # Left: Total Loss comparison
    ax1.plot(ep_v1, tot_v1, "o--", linewidth=2.0, color="#ff7f0e", label="Re-ID v1 Total (27 batches/ep)")
    ax1.plot(ep_v2, tot_v2, "s-", linewidth=2.4, color="#1f77b4", label="Re-ID v2 Total (135 batches/ep, BF16)")
    ax1.set_title("Vehicle Re-ID Total Training Loss vs. Epoch", fontweight="bold")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Total Loss (ID + Triplet)")
    ax1.set_xticks(np.arange(1, 16, 2))
    ax1.legend(loc="upper right", frameon=True)

    # Right: Loss components (ID vs Triplet)
    ax2.plot(ep_v1, id_v1, "^--", linewidth=1.8, color="#d62728", alpha=0.75, label="v1 ID Loss")
    ax2.plot(ep_v2, id_v2, "^-", linewidth=2.2, color="#d62728", label="v2 ID Loss")
    ax2.plot(ep_v1, tri_v1, "v--", linewidth=1.8, color="#2ca02c", alpha=0.75, label="v1 Triplet Loss")
    ax2.plot(ep_v2, tri_v2, "v-", linewidth=2.2, color="#2ca02c", label="v2 Triplet Loss")
    ax2.set_title("ID Cross-Entropy & Batch-Hard Triplet Loss", fontweight="bold")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Component Loss")
    ax2.set_xticks(np.arange(1, 16, 2))
    ax2.legend(loc="upper right", frameon=True)

    plt.tight_layout()
    out_path = PLOTS_DIR / "fig_reid_training_loss.png"
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved figure -> {out_path}")


def main():
    data = np.load(FEAT_NPZ, allow_pickle=True)
    cam_ids, track_ids, embs = data["cam_ids"], data["track_ids"], data["embeddings"]

    tracks, gts, track_gps = {}, {}, {}
    for cam in CAMS:
        H = load_img_to_gps_homography(cam)
        df = pd.read_csv(TRACKS_DIR / f"{cam}_tracks.csv")
        lat, lon = project_bottom_center_to_gps(df, H)
        df["lat"], df["lon"] = lat, lon
        tracks[cam] = df
        for tid, grp in df.groupby("track_id"):
            grp = grp.sort_values("timestamp")
            track_gps[(cam, int(tid))] = (grp["timestamp"].values, grp["lat"].values, grp["lon"].values)
        gts[cam] = pd.read_csv(
            S02_DIR / cam / "gt" / "gt.txt", header=None,
            names=["frame", "id", "x", "y", "w", "h", "conf", "wx", "wy", "wz"]
        )

    cam_to_indices = {c: np.where(cam_ids == c)[0] for c in CAMS}
    pair_mats = {}
    for c1, c2 in combinations(CAMS, 2):
        idx1, idx2 = cam_to_indices[c1], cam_to_indices[c2]
        reid_mat = 1.0 - (embs[idx1] @ embs[idx2].T)
        gps_mat = np.full((len(idx1), len(idx2)), 1e6, dtype=np.float64)
        ovlp_mat = np.zeros((len(idx1), len(idx2)), dtype=bool)
        for i, a in enumerate(idx1):
            tr1 = track_gps[(c1, int(track_ids[a]))]
            for j, b in enumerate(idx2):
                tr2 = track_gps[(c2, int(track_ids[b]))]
                d, ovlp = compute_track_gps_distance(tr1, tr2)
                gps_mat[i, j], ovlp_mat[i, j] = d, ovlp
        pair_mats[(c1, c2)] = (idx1, idx2, reid_mat, gps_mat, ovlp_mat)

    rows = []
    print(f"{'K':>2} {'Subset':<20} | {'IDF1':>6} {'HOTA':>6} {'MOTA':>8} {'IDSW':>5} {'Rec':>6} {'Prec':>6}")
    print("-" * 72)
    for k in [1, 2, 3, 4]:
        for sub_cams in combinations(CAMS, k):
            res = eval_subset(list(sub_cams), cam_ids, track_ids, tracks, gts, pair_mats)
            rows.append(res)
            print(
                f"{k:2d} {res['subset']:<20} | {res['idf1']:5.1f}% {res['hota']:5.1f}% "
                f"{res['mota']:7.1f}% {res['idsw']:5d} {res['recall']:5.1f}% {res['precision']:5.1f}%"
            )

    df_all = pd.DataFrame(rows)
    df_all.to_csv(OUT_CSV, index=False)
    print(f"\nSaved full subset results -> {OUT_CSV}")

    # Aggregate Mean ± Std by camera count K
    summary_rows = []
    print("\n=== Camera-Count Ablation Summary (Mean ± Std across subsets) ===")
    print(f"{'K':>2} | {'IDF1 (%)':>14} {'HOTA (%)':>14} {'MOTA (%)':>16} {'IDSW':>11} {'Recall (%)':>14} {'Prec (%)':>14}")
    print("-" * 92)
    for k, grp in df_all.groupby("num_cameras"):
        s = {"num_cameras": int(k)}
        for col in ["idf1", "hota", "mota", "idsw", "recall", "precision"]:
            s[f"{col}_mean"] = float(grp[col].mean())
            s[f"{col}_std"] = float(grp[col].std(ddof=0))
        summary_rows.append(s)
        print(
            f"{k:2d} | {s['idf1_mean']:5.1f} ± {s['idf1_std']:4.1f}   "
            f"{s['hota_mean']:5.1f} ± {s['hota_std']:4.1f}   "
            f"{s['mota_mean']:6.1f} ± {s['mota_std']:5.1f}   "
            f"{s['idsw_mean']:4.1f} ± {s['idsw_std']:3.1f}   "
            f"{s['recall_mean']:5.1f} ± {s['recall_std']:4.1f}   "
            f"{s['precision_mean']:5.1f} ± {s['precision_std']:4.1f}"
        )

    summary_df = pd.DataFrame(summary_rows)
    plot_performance_vs_cameras(summary_df)
    plot_reid_training_loss()


if __name__ == "__main__":
    main()