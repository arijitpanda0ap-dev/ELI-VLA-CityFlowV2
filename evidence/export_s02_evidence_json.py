import json
import pandas as pd
from pathlib import Path

IN_CSV = Path(r"C:\Users\LENOVO\EVI-VLA\results\s02_mtmc_tracks_best.csv")
OUT_JSONL = Path(r"C:\Users\LENOVO\EVI-VLA\results\s02_evidence_records.jsonl")
SAMPLE_JSON = Path(r"C:\Users\LENOVO\EVI-VLA\results\s02_evidence_sample.json")

WINDOW_SEC = 2.0  # 2-second synchronized clips per camera


def main():
    df = pd.read_csv(IN_CSV)
    df["window_id"] = (df["timestamp"] // WINDOW_SEC).astype(int)

    records = []
    for (win_id, cam_id), grp in df.groupby(["window_id", "camera_id"]):
        t_start = round(float(grp["timestamp"].min()), 3)
        t_end = round(float(grp["timestamp"].max()), 3)

        # Representative detection (highest confidence box) per global cross-camera vehicle in this window
        objects = []
        for gid, obj_grp in grp.groupby("global_id"):
            best_row = obj_grp.loc[obj_grp["confidence"].idxmax()]
            objects.append({
                "track_id": int(gid),
                "class": str(best_row["class"]),
                "bbox": [
                    round(float(best_row["x1"]), 1),
                    round(float(best_row["y1"]), 1),
                    round(float(best_row["x2"]), 1),
                    round(float(best_row["y2"]), 1),
                ],
            })

        mean_conf = round(float(grp["confidence"].mean()), 4)
        record = {
            "incident_id": f"cityflow_S02_w{int(win_id):04d}",
            "dataset": "cityflowv2",
            "camera_id": str(cam_id),
            "t_start": t_start,
            "t_end": t_end,
            "incident_type": "normal_traffic",  # CityFlowV2 has no accident labels; VLM fills this on WTS/CARLA
            "observation": f"{len(objects)} cross-camera tracked vehicle(s) observed in {cam_id}",
            "stance": "supports",               # supports | contradicts | not_visible
            "objects": objects,
            "confidence": mean_conf,
            "quality": {"blur": 0.0, "occlusion": 0.0},
            "sensor_status": "ok",              # ok | degraded | missing
            "model": "yolo26m+bytetrack+resnet50_reid+homography",
        }
        records.append(record)

    with OUT_JSONL.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec) + "\n")

    # Save first 3 records pretty-printed so you can inspect and share with the team
    SAMPLE_JSON.write_text(json.dumps(records[:3], indent=2), encoding="utf-8")

    print(f"Exported {len(records)} shared evidence records -> {OUT_JSONL}")
    print(f"Sample preview saved -> {SAMPLE_JSON}\n")
    print(json.dumps(records[0], indent=2))


if __name__ == "__main__":
    main()