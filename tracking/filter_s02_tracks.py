import numpy as np
if not hasattr(np, "asfarray"):
    np.asfarray = lambda a, dtype=float: np.asarray(a, dtype=dtype)

import cv2
import pandas as pd
import motmetrics as mm
from pathlib import Path

S02_DIR = Path(r"D:\AICity22_Track1_MTMC_Tracking\validation\S02")
IN_DIR = Path(r"C:\Users\LENOVO\EVI-VLA\results\s02_tracks")
OUT_DIR = Path(r"C:\Users\LENOVO\EVI-VLA\results\s02_tracks_filtered")
OUT_DIR.mkdir(parents=True, exist_ok=True)

MIN_TRACK_FRAMES = 5      # Drop tiny 1-4 frame flicker detections
MIN_MOVE_PIXELS = 40.0    # Drop parked/stationary vehicles


def filter_camera(cam_id: str):
    df = pd.read_csv(IN_DIR / f"{cam_id}_tracks.csv")
    roi_path = S02_DIR / cam_id / "roi.jpg"

    # 1. Apply official CityFlowV2 ROI mask
    if roi_path.exists():
        roi = cv2.imread(str(roi_path), cv2.IMREAD_GRAYSCALE)
        h, w = roi.shape[:2]
        cx = ((df["x1"] + df["x2"]) / 2.0).clip(0, w - 1).astype(int)
        cy = ((df["y1"] + df["y2"]) / 2.0).clip(0, h - 1).astype(int)
        in_roi = roi[cy, cx] > 127
        df = df[in_roi].copy()

    # 2. Remove very short tracks and parked/stationary vehicles
    df["cx"] = (df["x1"] + df["x2"]) / 2.0
    df["cy"] = (df["y1"] + df["y2"]) / 2.0

    valid_ids = []
    for tid, grp in df.groupby("track_id"):
        if len(grp) < MIN_TRACK_FRAMES:
            continue
        dx = grp["cx"].max() - grp["cx"].min()
        dy = grp["cy"].max() - grp["cy"].min()
        if np.hypot(dx, dy) >= MIN_MOVE_PIXELS:
            valid_ids.append(tid)

    df_clean = df[df["track_id"].isin(valid_ids)].drop(columns=["cx", "cy"])
    df_clean.to_csv(OUT_DIR / f"{cam_id}_tracks.csv", index=False)
    return df_clean


def eval_camera(cam_id: str, pred: pd.DataFrame):
    gt = pd.read_csv(
        S02_DIR / cam_id / "gt" / "gt.txt", header=None,
        names=["frame", "id", "x", "y", "w", "h", "conf", "wx", "wy", "wz"]
    )
    pred = pred.copy()
    pred["w"] = pred["x2"] - pred["x1"]
    pred["h"] = pred["y2"] - pred["y1"]

    acc = mm.MOTAccumulator(auto_id=True)
    all_frames = sorted(set(gt["frame"].unique()).union(set(pred["frame"].unique())))
    for f in all_frames:
        g_f = gt[gt["frame"] == f]
        p_f = pred[pred["frame"] == f]
        dists = mm.distances.iou_matrix(
            g_f[["x", "y", "w", "h"]].values,
            p_f[["x1", "y1", "w", "h"]].values,
            max_iou=0.5,
        )
        acc.update(g_f["id"].tolist(), p_f["track_id"].tolist(), dists)
    return acc


def main():
    cams = ["c006", "c007", "c008", "c009"]
    accs = []
    for cam in cams:
        df_clean = filter_camera(cam)
        print(f"{cam}: kept {len(df_clean)} detections ({df_clean['track_id'].nunique()} moving tracks)")
        accs.append(eval_camera(cam, df_clean))

    mh = mm.metrics.create()
    summary = mh.compute_many(
        accs,
        metrics=["idf1", "mota", "num_switches", "recall", "precision"],
        names=cams,
        generate_overall=True,
    )
    print("\n=== Scene S02 After ROI + Parked-Vehicle Filtering ===")
    print(mm.io.render_summary(
        summary,
        formatters=mh.formatters,
        namemap={"idf1": "IDF1", "mota": "MOTA", "num_switches": "IDSW", "recall": "Recall", "precision": "Precision"}
    ))


if __name__ == "__main__":
    main()