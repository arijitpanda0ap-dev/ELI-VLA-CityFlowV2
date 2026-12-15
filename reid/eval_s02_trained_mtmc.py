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
OUT_CSV = Path(r"C:\Users\LENOVO\EVI-VLA\results\s02_mtmc_tracks_trained.csv")
CAMS = ["c006", "c007", "c008", "c009"]


def load_data():
    data = np.load(FEAT_NPZ, allow_pickle=True)
    tracks = {c: pd.read_csv(TRACKS_DIR / f"{c}_tracks.csv") for c in CAMS}
    gts = {
        c: pd.read_csv(
            S02_DIR / c / "gt" / "gt.txt", header=None,
            names=["frame", "id", "x", "y", "w", "h", "conf", "wx", "wy", "wz"]
        )
        for c in CAMS
    }
    return data, tracks, gts


def match_and_eval(data, tracks, gts, dist_thresh: float, max_time_gap: float):
    cam_ids = data["cam_ids"]
    track_ids = data["track_ids"]
    t_starts = data["t_starts"]
    t_ends = data["t_ends"]
    embs = data["embeddings"]

    cam_to_indices = {c: np.where(cam_ids == c)[0] for c in CAMS}
    candidate_edges = []

    for c1, c2 in combinations(CAMS, 2):
        idx1, idx2 = cam_to_indices[c1], cam_to_indices[c2]
        cost = 1.0 - (embs[idx1] @ embs[idx2].T)

        for i, a in enumerate(idx1):
            for j, b in enumerate(idx2):
                gap = max(0.0, max(t_starts[a], t_starts[b]) - min(t_ends[a], t_ends[b]))
                if gap > max_time_gap:
                    cost[i, j] = 10.0

        row_ind, col_ind = linear_sum_assignment(cost)
        for r, c in zip(row_ind, col_ind):
            if cost[r, c] <= dist_thresh:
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
    res = mh.compute(acc, metrics=["idf1", "mota", "num_switches", "recall", "precision"])
    return gid, len(local_to_global), local_to_global, res.iloc[0]


def main():
    data, tracks, gts = load_data()
    print(f"{'Dist':>6} {'Gap(s)':>7} {'Vehs':>5} {'Trks':>5} | {'IDF1':>7} {'MOTA':>8} {'IDSW':>5} {'Rec':>7} {'Prec':>7}")
    print("-" * 70)

    best_idf1 = -1.0
    best_cfg = None
    best_map = None

    for gap in [5.0, 15.0, 30.0]:
        for thresh in [0.25, 0.30, 0.35, 0.40, 0.45, 0.50]:
            vehs, trks, l2g, m = match_and_eval(data, tracks, gts, thresh, gap)
            print(
                f"{thresh:6.2f} {gap:7.1f} {vehs:5d} {trks:5d} | "
                f"{m['idf1']*100:6.1f}% {m['mota']*100:7.1f}% {int(m['num_switches']):5d} "
                f"{m['recall']*100:6.1f}% {m['precision']*100:6.1f}%"
            )
            if m["idf1"] > best_idf1:
                best_idf1 = float(m["idf1"])
                best_cfg = (thresh, gap, vehs, trks, m)
                best_map = l2g

    # Save best MTMC tracks to CSV
    mtmc_dfs = []
    for cam in CAMS:
        df = tracks[cam].copy()
        df["global_id"] = df["track_id"].map(lambda tid: best_map.get((cam, int(tid)), -1))
        df = df[df["global_id"] != -1]
        mtmc_dfs.append(df)
    pd.concat(mtmc_dfs, ignore_index=True).to_csv(OUT_CSV, index=False)

    thresh, gap, vehs, trks, m = best_cfg
    print(
        f"\nBest Trained Re-ID Config: Dist={thresh:.2f}, Gap={gap:.1f}s "
        f"-> IDF1={m['idf1']*100:.1f}%, MOTA={m['mota']*100:.1f}%, "
        f"IDSW={int(m['num_switches'])}, Recall={m['recall']*100:.1f}%, Precision={m['precision']*100:.1f}%"
    )
    print(f"Saved best MTMC tracks -> {OUT_CSV}")


if __name__ == "__main__":
    main()