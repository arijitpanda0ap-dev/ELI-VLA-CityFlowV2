import numpy as np
if not hasattr(np, "asfarray"):
    np.asfarray = lambda a, dtype=float: np.asarray(a, dtype=dtype)

import pandas as pd
import motmetrics as mm
from pathlib import Path
from itertools import combinations
from scipy.optimize import linear_sum_assignment

S02_DIR = Path(r"D:\AICity22_Track1_MTMC_Tracking\validation\S02")
TRACKS_DIR = Path(r"C:\Users\LENOVO\EVI-VLA\results\s02_tracks_filtered")
FEAT_NPZ = Path(r"C:\Users\LENOVO\EVI-VLA\results\s02_reid_trained_features.npz")
OUT_CSV = Path(r"C:\Users\LENOVO\EVI-VLA\results\s02_mtmc_tracks_best.csv")
CAMS = ["c006", "c007", "c008", "c009"]


def load_img_to_gps_homography(cam_id: str) -> np.ndarray:
    """Loads CityFlowV2 calibration.txt and returns the 3x3 image->GPS homography."""
    cal_path = S02_DIR / cam_id / "calibration.txt"
    text = cal_path.read_text()
    H = None
    for line in text.splitlines():
        if ";" in line:
            rhs = line.split(":", 1)[1] if ":" in line else line
            rows = [list(map(float, r.strip().split())) for r in rhs.strip().split(";") if r.strip()]
            if len(rows) == 3 and all(len(r) == 3 for r in rows):
                H = np.array(rows, dtype=np.float64)
                break
    if H is None:
        raise ValueError(f"Could not parse homography matrix in {cal_path}")

    # Auto-detect direction: test projecting pixel (500, 500)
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
    lat = world[0] / world[2]
    lon = world[1] / world[2]
    return lat, lon


def gps_dist_meters(lat1, lon1, lat2, lon2):
    lat_mean = np.radians((lat1 + lat2) * 0.5)
    dlat = (lat1 - lat2) * 111320.0
    dlon = (lon1 - lon2) * 111320.0 * np.cos(lat_mean)
    return np.hypot(dlat, dlon)


def compute_track_gps_distance(tr1, tr2, max_time_gap=15.0):
    """Returns (gps_dist_meters, has_time_overlap) between two tracklets."""
    t1, lat1, lon1 = tr1
    t2, lat2, lon2 = tr2

    # 1. Check overlapping timestamps (within 0.15s)
    idx = np.searchsorted(t2, t1)
    idx = np.clip(idx, 0, len(t2) - 1)
    dt = np.abs(t1 - t2[idx])
    mask = dt <= 0.15

    if mask.sum() >= 3:
        dists = gps_dist_meters(lat1[mask], lon1[mask], lat2[idx[mask]], lon2[idx[mask]])
        return float(np.median(dists)), True

    # 2. Sequential handoff (non-overlapping): check if exit->entry speed is plausible
    if t1[-1] < t2[0]:
        gap = t2[0] - t1[-1]
        if gap <= max_time_gap:
            d = float(gps_dist_meters(lat1[-1], lon1[-1], lat2[0], lon2[0]))
            speed = d / max(gap, 0.5)
            if speed <= 30.0:  # <= 108 km/h
                return d / max(gap, 1.0), False
    elif t2[-1] < t1[0]:
        gap = t1[0] - t2[-1]
        if gap <= max_time_gap:
            d = float(gps_dist_meters(lat2[-1], lon2[-1], lat1[0], lon1[0]))
            speed = d / max(gap, 0.5)
            if speed <= 30.0:
                return d / max(gap, 1.0), False

    return 1e6, False


def main():
    data = np.load(FEAT_NPZ, allow_pickle=True)
    cam_ids = data["cam_ids"]
    track_ids = data["track_ids"]
    embs = data["embeddings"]

    tracks = {}
    gts = {}
    track_gps = {}

    for cam in CAMS:
        H = load_img_to_gps_homography(cam)
        df = pd.read_csv(TRACKS_DIR / f"{cam}_tracks.csv")
        lat, lon = project_bottom_center_to_gps(df, H)
        df["lat"] = lat
        df["lon"] = lon
        tracks[cam] = df
        print(f"{cam}: GPS sample ({lat[0]:.5f}, {lon[0]:.5f})")

        for tid, grp in df.groupby("track_id"):
            grp = grp.sort_values("timestamp")
            track_gps[(cam, int(tid))] = (
                grp["timestamp"].values,
                grp["lat"].values,
                grp["lon"].values,
            )

        gts[cam] = pd.read_csv(
            S02_DIR / cam / "gt" / "gt.txt", header=None,
            names=["frame", "id", "x", "y", "w", "h", "conf", "wx", "wy", "wz"]
        )

    # Precompute pairwise GPS & Re-ID matrices across camera pairs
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

    print(f"\n{'GPS(m)':>7} {'ReID':>6} {'Ovlp':>5} {'Vehs':>5} {'Trks':>5} | {'IDF1':>7} {'MOTA':>8} {'IDSW':>5} {'Rec':>7} {'Prec':>7}")
    print("-" * 78)

    best_idf1 = -1.0
    best_map = None
    best_cfg = None

    for ovlp_only in [True, False]:
        for max_gps in [8.0, 12.0, 18.0]:
            for max_reid in [0.45, 0.55, 0.65]:
                candidate_edges = []
                for (c1, c2), (idx1, idx2, reid_mat, gps_mat, ovlp_mat) in pair_mats.items():
                    valid = (gps_mat <= max_gps) & (reid_mat <= max_reid)
                    if ovlp_only:
                        valid = valid & ovlp_mat
                    # Combined normalized cost: 60% ground-plane geometry + 40% Re-ID
                    cost = np.where(valid, 0.6 * (gps_mat / max_gps) + 0.4 * reid_mat, 100.0)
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

                for dist, u, v in candidate_edges:
                    ru, rv = find(u), find(v)
                    if ru != rv and cluster_cams[ru].isdisjoint(cluster_cams[rv]):
                        parent[rv] = ru
                        cluster_cams[ru] |= cluster_cams[rv]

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

    # Save best tracks
    mtmc_dfs = []
    for cam in CAMS:
        df = tracks[cam].drop(columns=["lat", "lon"]).copy()
        df["global_id"] = df["track_id"].map(lambda tid: best_map.get((cam, int(tid)), -1))
        df = df[df["global_id"] != -1]
        mtmc_dfs.append(df)
    pd.concat(mtmc_dfs, ignore_index=True).to_csv(OUT_CSV, index=False)

    max_gps, max_reid, ovlp_only, m = best_cfg
    print(
        f"\nBest Homography + Re-ID Config: GPS<={max_gps}m, ReID<={max_reid}, OvlpOnly={ovlp_only} "
        f"-> IDF1={m['idf1']*100:.1f}%, MOTA={m['mota']*100:.1f}%, "
        f"IDSW={int(m['num_switches'])}, Recall={m['recall']*100:.1f}%, Precision={m['precision']*100:.1f}%"
    )
    print(f"Saved best MTMC tracks -> {OUT_CSV}")


if __name__ == "__main__":
    main()