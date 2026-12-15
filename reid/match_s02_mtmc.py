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
FEAT_NPZ = Path(r"C:\Users\LENOVO\EVI-VLA\results\s02_reid_features.npz")
OUT_CSV = Path(r"C:\Users\LENOVO\EVI-VLA\results\s02_mtmc_tracks.csv")

# Matching hyperparameters (tune on validation)
MAX_TIME_GAP = 45.0     # Max seconds between tracklets across two cameras in S02
DIST_THRESH = 0.42      # Max cosine distance (0 = identical, 1 = orthogonal)
MIN_CAMERAS = 2         # CityFlowV2 MTMC rule: keep vehicles seen in >= 2 cameras


def main():
    data = np.load(FEAT_NPZ, allow_pickle=True)
    cam_ids = data["cam_ids"]
    track_ids = data["track_ids"]
    t_starts = data["t_starts"]
    t_ends = data["t_ends"]
    embs = data["embeddings"]

    cams = ["c006", "c007", "c008", "c009"]
    cam_to_indices = {c: np.where(cam_ids == c)[0] for c in cams}

    # 1. Pairwise Hungarian matching with cosine distance + temporal constraints
    candidate_edges = []
    for c1, c2 in combinations(cams, 2):
        idx1, idx2 = cam_to_indices[c1], cam_to_indices[c2]
        sim = embs[idx1] @ embs[idx2].T
        cost = 1.0 - sim

        # Mask temporally impossible pairs
        for i, a in enumerate(idx1):
            for j, b in enumerate(idx2):
                gap = max(0.0, max(t_starts[a], t_starts[b]) - min(t_ends[a], t_ends[b]))
                if gap > MAX_TIME_GAP:
                    cost[i, j] = 10.0

        row_ind, col_ind = linear_sum_assignment(cost)
        for r, c in zip(row_ind, col_ind):
            if cost[r, c] <= DIST_THRESH:
                candidate_edges.append((float(cost[r, c]), int(idx1[r]), int(idx2[c])))

    # 2. Greedy Union-Find (best matches first; never merge two tracks from the same camera)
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

    # 3. Assign global IDs to multi-camera clusters
    clusters = {}
    for i in range(len(cam_ids)):
        clusters.setdefault(find(i), []).append(i)

    local_to_global = {}
    gid = 0
    for root, members in clusters.items():
        if len(cluster_cams[root]) >= MIN_CAMERAS:
            gid += 1
            for m in members:
                local_to_global[(str(cam_ids[m]), int(track_ids[m]))] = gid

    print(f"Matched {gid} multi-camera vehicles across {len(local_to_global)} camera tracklets.")

    # 4. Build combined MTMC output CSV
    mtmc_dfs = []
    for cam in cams:
        df = pd.read_csv(TRACKS_DIR / f"{cam}_tracks.csv")
        df["global_id"] = df["track_id"].map(lambda tid: local_to_global.get((cam, int(tid)), -1))
        df = df[df["global_id"] != -1].copy()
        mtmc_dfs.append(df)

    mtmc_all = pd.concat(mtmc_dfs, ignore_index=True)
    mtmc_all.to_csv(OUT_CSV, index=False)
    print(f"Saved MTMC tracks ({len(mtmc_all)} boxes) -> {OUT_CSV}")

    # 5. Official Multi-Camera (MTMC) Evaluation across all 4 cameras combined
    acc = mm.MOTAccumulator(auto_id=True)
    for cam in cams:
        gt = pd.read_csv(
            S02_DIR / cam / "gt" / "gt.txt", header=None,
            names=["frame", "id", "x", "y", "w", "h", "conf", "wx", "wy", "wz"]
        )
        pred = mtmc_all[mtmc_all["camera_id"] == cam].copy()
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
    summary = mh.compute(
        acc,
        metrics=["idf1", "mota", "num_switches", "recall", "precision"],
        name="S02_MTMC",
    )
    print("\n=== Scene S02 Multi-Camera (MTMC) Results (YOLO26-m + ByteTrack + DINOv2) ===")
    print(mm.io.render_summary(
        summary,
        formatters=mh.formatters,
        namemap={"idf1": "IDF1", "mota": "MOTA", "num_switches": "IDSW", "recall": "Recall", "precision": "Precision"}
    ))


if __name__ == "__main__":
    main()