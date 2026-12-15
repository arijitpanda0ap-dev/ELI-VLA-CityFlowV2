import json
import cv2
import numpy as np
import pandas as pd
from pathlib import Path

S02_DIR = Path(r"D:\AICity22_Track1_MTMC_Tracking\validation\S02")
FILTERED_DIR = Path(r"C:\Users\LENOVO\EVI-VLA\results\s02_tracks_filtered")
MTMC_CSV = Path(r"C:\Users\LENOVO\EVI-VLA\results\s02_mtmc_tracks_v2.csv")
ASSOC_JSON = Path(r"C:\Users\LENOVO\EVI-VLA\results\s02_assoc_confidence.json")

OUT_JSONL = Path(r"C:\Users\LENOVO\EVI-VLA\results\s02_evidence_records_v2.jsonl")
SAMPLE_JSON = Path(r"C:\Users\LENOVO\EVI-VLA\results\s02_evidence_sample_v2.json")

WINDOW_SEC = 2.0
BLUR_LAP_REF = 300.0   # Laplacian variance >= 300 is treated as crisp (blur ~ 0.0)


def compute_crop_blur(crop_bgr: np.ndarray) -> float:
    """Returns smoothly calibrated blur score in (0, 1] (lower = sharper, higher = blurrier)."""
    if crop_bgr.size == 0 or crop_bgr.shape[0] < 8 or crop_bgr.shape[1] < 8:
        return 1.0
    gray = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY)
    gray = cv2.resize(gray, (128, 128), interpolation=cv2.INTER_AREA)
    lap_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    blur = 1.0 / (1.0 + (lap_var / 350.0))
    return round(float(np.clip(blur, 0.0, 1.0)), 4)


def compute_box_occlusion(box, all_boxes_in_frame, frame_w: int, frame_h: int) -> float:
    """Estimates occlusion in [0, 1] from overlap with other vehicles + frame-edge truncation."""
    x1, y1, x2, y2 = box
    area = max((x2 - x1) * (y2 - y1), 1.0)

    # 1. Max intersection ratio with any other vehicle box in the same frame
    max_overlap = 0.0
    for ox1, oy1, ox2, oy2 in all_boxes_in_frame:
        if abs(ox1 - x1) < 1e-2 and abs(oy1 - y1) < 1e-2 and abs(ox2 - x2) < 1e-2 and abs(oy2 - y2) < 1e-2:
            continue
        ix1, iy1 = max(x1, ox1), max(y1, oy1)
        ix2, iy2 = min(x2, ox2), min(y2, oy2)
        inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
        if inter > 0:
            max_overlap = max(max_overlap, inter / area)

    # 2. Edge truncation penalty if vehicle is clipped by camera frame boundary
    edge_penalty = 0.0
    if x1 <= 5 or y1 <= 5 or x2 >= frame_w - 5 or y2 >= frame_h - 5:
        edge_penalty = 0.25

    occ = max(max_overlap, edge_penalty)
    return round(float(np.clip(occ, 0.0, 1.0)), 4)


def main():
    mtmc_df = pd.read_csv(MTMC_CSV)
    assoc_meta = json.loads(ASSOC_JSON.read_text(encoding="utf-8"))
    mtmc_df["window_id"] = (mtmc_df["timestamp"] // WINDOW_SEC).astype(int)

    # Load full per-camera detections so occlusion checks against ALL vehicles in each frame
    all_cam_boxes = {}
    for cam in sorted(mtmc_df["camera_id"].unique()):
        raw_df = pd.read_csv(FILTERED_DIR / f"{cam}_tracks.csv")
        by_frame = {}
        for f, grp in raw_df.groupby("frame"):
            by_frame[int(f)] = grp[["x1", "y1", "x2", "y2"]].values.tolist()
        all_cam_boxes[cam] = by_frame

    # Pick one representative detection (highest confidence) per (camera, window, global_id)
    rep_rows = (
        mtmc_df.sort_values("confidence", ascending=False)
        .groupby(["camera_id", "window_id", "global_id"], as_index=False)
        .first()
    )

    # Single sequential video pass per camera to compute real blur & occlusion on representative boxes
    quality_lookup = {}
    for cam, cam_reps in rep_rows.groupby("camera_id"):
        video_path = S02_DIR / cam / "vdo.avi"
        frame_reqs = {}
        for _, r in cam_reps.iterrows():
            f_idx = int(r["frame"])
            frame_reqs.setdefault(f_idx, []).append(
                (int(r["window_id"]), int(r["global_id"]), float(r["x1"]), float(r["y1"]), float(r["x2"]), float(r["y2"]))
            )

        cap = cv2.VideoCapture(str(video_path))
        f_idx = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            f_idx += 1
            if f_idx in frame_reqs:
                h, w = frame.shape[:2]
                frame_boxes = all_cam_boxes[cam].get(f_idx, [])
                for win_id, gid, x1, y1, x2, y2 in frame_reqs[f_idx]:
                    ix1, iy1 = max(0, int(x1)), max(0, int(y1))
                    ix2, iy2 = min(w, int(x2)), min(h, int(y2))
                    blur = compute_crop_blur(frame[iy1:iy2, ix1:ix2])
                    occ = compute_box_occlusion((x1, y1, x2, y2), frame_boxes, w, h)
                    quality_lookup[(cam, win_id, gid)] = (blur, occ)
        cap.release()
        print(f"{cam}: computed real blur & occlusion for {len(cam_reps)} object-window observations.")

    # Build final shared JSONL evidence records
    records = []
    all_blurs, all_occs, all_assoc_u = [], [], []

    for (win_id, cam_id), grp in mtmc_df.groupby(["window_id", "camera_id"]):
        t_start = round(float(grp["timestamp"].min()), 3)
        t_end = round(float(grp["timestamp"].max()), 3)

        objects = []
        win_blurs, win_occs, win_assoc_u = [], [], []

        for gid, obj_grp in grp.groupby("global_id"):
            best = obj_grp.loc[obj_grp["confidence"].idxmax()]
            blur, occ = quality_lookup.get((cam_id, int(win_id), int(gid)), (0.5, 0.0))
            a_info = assoc_meta.get(str(int(gid)), {"assoc_confidence": 0.5, "assoc_uncertainty": 0.5})

            win_blurs.append(blur)
            win_occs.append(occ)
            win_assoc_u.append(float(a_info["assoc_uncertainty"]))

            objects.append({
                "track_id": int(gid),
                "class": str(best["class"]),
                "bbox": [
                    round(float(best["x1"]), 1),
                    round(float(best["y1"]), 1),
                    round(float(best["x2"]), 1),
                    round(float(best["y2"]), 1),
                ],
                "det_confidence": round(float(best["confidence"]), 4),
                "assoc_confidence": a_info["assoc_confidence"],
                "assoc_uncertainty": a_info["assoc_uncertainty"],
                "quality": {"blur": blur, "occlusion": occ},
            })

        mean_blur = round(float(np.mean(win_blurs)), 4)
        mean_occ = round(float(np.mean(win_occs)), 4)
        mean_assoc_u = round(float(np.mean(win_assoc_u)), 4)
        mean_conf = round(float(grp["confidence"].mean()), 4)

        all_blurs.extend(win_blurs)
        all_occs.extend(win_occs)
        all_assoc_u.extend(win_assoc_u)

        sensor_status = "degraded" if (mean_blur > 0.70 or mean_occ > 0.50) else "ok"

        record = {
            "incident_id": f"cityflow_S02_w{int(win_id):04d}",
            "dataset": "cityflowv2",
            "camera_id": str(cam_id),
            "t_start": t_start,
            "t_end": t_end,
            "incident_type": "normal_traffic",
            "observation": f"{len(objects)} cross-camera tracked vehicle(s) observed in {cam_id}",
            "stance": "supports",
            "objects": objects,
            "confidence": mean_conf,
            "quality": {"blur": mean_blur, "occlusion": mean_occ},
            "uncertainty": {
                "association_uncertainty": mean_assoc_u,
                "visual_quality_risk": round(float(0.5 * mean_blur + 0.5 * mean_occ), 4),
            },
            "sensor_status": sensor_status,
            "model": "yolo26m+bytetrack+resnet50_reid_v2+homography",
        }
        records.append(record)

    with OUT_JSONL.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec) + "\n")

    SAMPLE_JSON.write_text(json.dumps(records[:3], indent=2), encoding="utf-8")

    degraded_cnt = sum(1 for r in records if r["sensor_status"] == "degraded")
    print(f"\nExported {len(records)} uncertainty-aware evidence records -> {OUT_JSONL}")
    print(
        f"Summary Stats | Mean Blur: {np.mean(all_blurs):.3f} | "
        f"Mean Occlusion: {np.mean(all_occs):.3f} | "
        f"Mean Assoc Uncertainty: {np.mean(all_assoc_u):.3f} | "
        f"Degraded Windows: {degraded_cnt}/{len(records)}"
    )
    print(f"\nSample Record:\n{json.dumps(records[0], indent=2)}")


if __name__ == "__main__":
    main()