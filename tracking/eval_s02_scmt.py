import numpy as np
# Compatibility shim for motmetrics on NumPy 2.x
if not hasattr(np, "asfarray"):
    np.asfarray = lambda a, dtype=float: np.asarray(a, dtype=dtype)

import pandas as pd
import motmetrics as mm
from pathlib import Path

S02_DIR = Path(r"D:\AICity22_Track1_MTMC_Tracking\validation\S02")
TRACKS_DIR = Path(r"C:\Users\LENOVO\EVI-VLA\results\s02_tracks")

def evaluate_camera(cam_id: str):
    gt_path = S02_DIR / cam_id / "gt" / "gt.txt"
    pred_path = TRACKS_DIR / f"{cam_id}_tracks.csv"

    gt = pd.read_csv(
        gt_path, header=None,
        names=["frame", "id", "x", "y", "w", "h", "conf", "wx", "wy", "wz"]
    )
    pred = pd.read_csv(pred_path)
    pred["w"] = pred["x2"] - pred["x1"]
    pred["h"] = pred["y2"] - pred["y1"]

    acc = mm.MOTAccumulator(auto_id=True)
    all_frames = sorted(set(gt["frame"].unique()).union(set(pred["frame"].unique())))

    for f in all_frames:
        g_f = gt[gt["frame"] == f]
        p_f = pred[pred["frame"] == f]

        g_ids = g_f["id"].tolist()
        p_ids = p_f["track_id"].tolist()
        g_boxes = g_f[["x", "y", "w", "h"]].values
        p_boxes = p_f[["x1", "y1", "w", "h"]].values

        dists = mm.distances.iou_matrix(g_boxes, p_boxes, max_iou=0.5)
        acc.update(g_ids, p_ids, dists)

    return acc

def main():
    cams = ["c006", "c007", "c008", "c009"]
    accs = [evaluate_camera(c) for c in cams]

    mh = mm.metrics.create()
    summary = mh.compute_many(
        accs,
        metrics=["idf1", "mota", "num_switches", "recall", "precision"],
        names=cams,
        generate_overall=True,
    )
    print("\n=== Scene S02 Single-Camera Tracking Baseline (YOLO26-m + ByteTrack) ===")
    print(mm.io.render_summary(
        summary,
        formatters=mh.formatters,
        namemap={"idf1": "IDF1", "mota": "MOTA", "num_switches": "IDSW", "recall": "Recall", "precision": "Precision"}
    ))

if __name__ == "__main__":
    main()