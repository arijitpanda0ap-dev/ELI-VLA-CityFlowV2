import json
import numpy as np
if not hasattr(np, "asfarray"):
    np.asfarray = lambda a, dtype=float: np.asarray(a, dtype=dtype)

import pandas as pd
import motmetrics as mm
from pathlib import Path
from itertools import combinations
from collections import defaultdict
from scipy.optimize import linear_sum_assignment

S02_DIR = Path(r"D:\AICity22_Track1_MTMC_Tracking\validation\S02")
TRACKS_DIR = Path(r"C:\Users\LENOVO\EVI-VLA\results\s02_tracks_filtered")
FEAT_NPZ = Path(r"C:\Users\LENOVO\EVI-VLA\results\s02_reid_v2_features.npz")
OUT_CSV = Path(r"C:\Users\LENOVO\EVI-VLA\results\s02_mtmc_tracks_v2.csv")
OUT_ASSOC = Path(r"C:\Users\LENOVO\EVI-VLA\results\s02_assoc_confidence.json")
CAMS = ["c006", "c007", "c008", "c009"]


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


def compute_track_gps_distance(tr1, tr2, max_time_gap=15.0):
    t1, lat1, lon1 = tr1
    t2, lat2, lon2 = tr2

    idx = np.searchsorted(t2, t1)
    idx = np.clip(idx, 0, len(t2) - 1)
    dt = np.abs(t1 - t2[idx])
    mask = dt <= 0.15

    if mask.sum() >= 3:
        dists = gps_dist_meters(lat1[mask], lon1[mask], lat2[idx[mask]], lon2[idx[mask]])
        return float(np.median(dists)), True

    if t1[-1] < t2[0]:
        gap = t2[0] - t1[-1]
        if gap <= max_time_gap:
            d = float(gps_dist_meters(lat1[-1], lon1[-1], lat2[0], lon2[0]))
            if d / max(gap, 0.5) <= 30.0:
                return d / max(gap, 1.0), False
    elif t2[-1] < t1[0]:
        gap = t1[0] - t2[-1]
        if gap <= max_time_gap:
            d = float(gps_dist_meters(lat2[-1], lon2[-1], lat1[0], lon1[0]))
            if d / max(gap, 0.5) <= 30.0:
                return d / max(gap, 1.0), False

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
    """Computes standard HOTA, DetA, and AssA averaged over IoU thresholds 0.05..0.95."""
    alphas = np.arange(0.05, 0.96, 0.05)
    frame_pairs = []
    gt_counts = defaultdict(int)
    pr_counts = defaultdict(int)

    for cam in CAMS:
        gt = gts[cam]
        pr = mtmc_all[mtmc_all["camera_id"] == cam].copy()
        pr["w"] = pr["x2"] - pr["x1"]
        pr["h"] = pr["y2"] - pr["y1"]

        for gid in gt["id"].values:
            gt_counts[int(gid)] += 1
        for pid in pr["global_id"].values:
            pr_counts[int(pid)] += 1

        gt_by_f = {f: grp for f, grp in gt.groupby("frame")}
        pr_by_f = {f: grp for f, grp in pr.groupby("frame")}
        all_frames = sorted(set(gt_by_f.keys()) | set(pr_by_f.keys()))

        for f in all_frames:
            g_f = gt_by_f.get(f)
            p_f = pr_by_f.get(f)
            g_ids = g_f["id"].values.astype(int) if g_f is not None else np.array([], dtype=int)
            p_ids = p_f["global_id"].values.astype(int) if p_f is not None else np.array([], dtype=int)
            g_boxes = g_f[["x", "y", "w", "h"]].values if g_f is not None else np.empty((0, 4))
            p_boxes = p_f[["x1", "y1", "w", "h"]].values if p_f is not None else np.empty((0, 4))
            iou = box_iou_matrix(g_boxes, p_boxes)
            frame_pairs.append((g_ids, p_ids, iou))

    total_gt = sum(gt_counts.values())
    total_pr = sum(pr_counts.values())
    hotas, detas, assas = [], [], []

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

        fp = total_pr - tp
        fn = total_gt - tp
        deta = tp / max(tp + fp + fn, 1)
        if tp > 0:
            assa = sum(
                cnt * (cnt / (gt_counts[g] + pr_counts[p] - cnt))
                for (g, p), cnt in tpa.items()
            ) / tp
        else:
            assa = 0.0
        detas.append(deta)
        assas.append(assa)
        hotas.append(np.sqrt(deta * assa))

    return float(np.mean(hotas)), float(np.mean(detas)), float(np.mean(assas))


def main():
    data = np.load(FEAT_NPZ, allow_pickle=True)
    cam_ids = data["cam_ids"]
    track_ids = data["track_ids"]
    embs = data["embeddings"]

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
                gps_mat[i, j] = d
                ovlp_mat[i, j] = ovlp
        pair_mats[(c1, c2)] = (idx1, idx2, reid_mat, gps_mat, ovlp_mat)

    print(f"{'GPS(m)':>7} {'ReID':>6} {'Ovlp':>5} {'Vehs':>5} {'Trks':>5} | {'IDF1':>7} {'MOTA':>8} {'IDSW':>5} {'Rec':>7} {'Prec':>7}")
    print("-" * 78)

    best_idf1 = -1.0
    best_map, best_cfg, best_edge_meta = None, None, None

    for ovlp_only in [True, False]:
        for max_gps in [12.0, 18.0, 25.0]:
            for max_reid in [0.45, 0.55, 0.65, 0.75]:
                candidate_edges = []
                for (c1, c2), (idx1, idx2, reid_mat, gps_mat, ovlp_mat) in pair_mats.items():
                    valid = (gps_mat <= max_gps) & (reid_mat <= max_reid)
                    if ovlp_only:
                        valid = valid & ovlp_mat
                    cost = np.where(valid, 0.55 * (gps_mat / max_gps) + 0.45 * reid_mat, 100.0)
                    row_ind, col_ind = linear_sum_assignment(cost)
                    for r, c in zip(row_ind, col_ind):
                        if valid[r, c]:
                            # Margin to second-best candidate in row/col for Phase B association uncertainty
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

                for dist, u, v, margin in candidate_edges:
                    ru, rv = find(u), find(v)
                    if ru != rv and cluster_cams[ru].isdisjoint(cluster_cams[rv]):
                        parent[rv] = ru
                        cluster_cams[ru] |= cluster_cams[rv]
                        accepted_edges.append((u, v, dist, margin))

                clusters = {}
                for i in range(len(cam_ids)):
                    clusters.setdefault(find(i), []).append(i)

                local_to_global = {}
                gid = 0
                for root, members in clusters.items():
                    if len(cluster_cams[root]) >= 2:
                        gid += 1
                        for m in members:
                            local_to_global[(str(cam_ids[m]), int(track_ids[m]))] = gid

                acc = mm.MOTAccumulator(auto_id=True)
                for cam in CAMS:
                    gt = gts[cam]
                    pred = tracks[cam].copy()
                    pred["global_id"] = pred["track_id"].map(lambda tid: local_to_global.get((cam, int(tid)), -1))
                    pred = pred[pred["global_id"] != -1]
                    pred["w"] = pred["x2"] - pred["x1"]
                    pred["h"] = pred["y2"] - pred["y1"]

                    all_frames = sorted(set(gt["frame"].unique()).union(set(pred["frame"].unique())))
                    for f in all_frames:
                        g_f = gt[gt["frame"] == f]
                        p_f = pred[pred["frame"] == f]
                        dists = mm.distances.iou_matrix(
                            g_f[["x", "y", "w", "h"]].values,
                            p_f[["x1", "y1", "w", "h"]].values,
                            max_iou=0.5,
                        )
                        acc.update(g_f["id"].tolist(), p_f["global_id"].tolist(), dists)

                mh = mm.metrics.create()
                m = mh.compute(acc, metrics=["idf1", "mota", "num_switches", "recall", "precision"]).iloc[0]
                print(
                    f"{max_gps:7.1f} {max_reid:6.2f} {str(ovlp_only):>5} {gid:5d} {len(local_to_global):5d} | "
                    f"{m['idf1']*100:6.1f}% {m['mota']*100:7.1f}% {int(m['num_switches']):5d} "
                    f"{m['recall']*100:6.1f}% {m['precision']*100:6.1f}%"
                )

                if m["idf1"] > best_idf1:
                    best_idf1 = float(m["idf1"])
                    best_map = local_to_global
                    best_cfg = (max_gps, max_reid, ovlp_only, m)
                    best_edge_meta = accepted_edges

    # Save best MTMC tracks CSV
    mtmc_dfs = []
    for cam in CAMS:
        df = tracks[cam].drop(columns=["lat", "lon"]).copy()
        df["global_id"] = df["track_id"].map(lambda tid: best_map.get((cam, int(tid)), -1))
        df = df[df["global_id"] != -1]
        mtmc_dfs.append(df)
    mtmc_all = pd.concat(mtmc_dfs, ignore_index=True)
    mtmc_all.to_csv(OUT_CSV, index=False)

    # Save per-global-ID association confidence & uncertainty for Phase B
    gid_edges = defaultdict(list)
    for u, v, cost, margin in best_edge_meta:
        g = best_map.get((str(cam_ids[u]), int(track_ids[u])))
        if g is not None:
            gid_edges[g].append({"cost": round(cost, 4), "margin": round(margin, 4)})

    assoc_summary = {}
    for g, edges in gid_edges.items():
        mean_cost = float(np.mean([e["cost"] for e in edges]))
        mean_margin = float(np.mean([e["margin"] for e in edges]))
        # Higher confidence = low match cost + clear margin over 2nd-best candidate
        assoc_conf = float(np.clip(0.6 * (1.0 - mean_cost) + 0.4 * min(mean_margin / 0.3, 1.0), 0.0, 1.0))
        assoc_summary[str(g)] = {
            "assoc_confidence": round(assoc_conf, 4),
            "assoc_uncertainty": round(1.0 - assoc_conf, 4),
            "mean_cost": round(mean_cost, 4),
            "mean_margin": round(mean_margin, 4),
            "num_links": len(edges),
        }
    OUT_ASSOC.write_text(json.dumps(assoc_summary, indent=2), encoding="utf-8")

    # Compute official HOTA on the best MTMC result
    hota, deta, assa = compute_hota(gts, mtmc_all)
    max_gps, max_reid, ovlp_only, m = best_cfg
    print("\n=== FINAL PHASE A RESULT (Scene S02 — Re-ID v2 + Homography) ===")
    print(f"Best Config : GPS<={max_gps}m, ReID<={max_reid}, OvlpOnly={ovlp_only}")
    print(
        f"Metrics     : IDF1={m['idf1']*100:.1f}% | HOTA={hota*100:.1f}% (DetA={deta*100:.1f}%, AssA={assa*100:.1f}%) | "
        f"MOTA={m['mota']*100:.1f}% | IDSW={int(m['num_switches'])} | "
        f"Recall={m['recall']*100:.1f}% | Precision={m['precision']*100:.1f}%"
    )
    print(f"Saved tracks -> {OUT_CSV}")
    print(f"Saved Phase B association uncertainty -> {OUT_ASSOC}")


if __name__ == "__main__":
    main()