import time
import cv2
import pandas as pd
from pathlib import Path
from ultralytics import YOLO

# --- CONFIGURATION ---
S02_DIR = Path(r"D:\AICity22_Track1_MTMC_Tracking\validation\S02")
OUT_DIR = Path(r"C:\Users\LENOVO\EVI-VLA\results\s02_tracks_1280")
DEVICE = "xpu"
IMGSZ = 1280                    # High-res input to catch small/distant vehicles
CONF = 0.20                     # Slightly lower conf; ByteTrack + ROI filter clean noise
VEHICLE_CLASSES = [2, 3, 5, 7]  # COCO: car, motorcycle, bus, truck
FPS_DEFAULT = 10.0

OUT_DIR.mkdir(parents=True, exist_ok=True)


def load_cam_offsets(s02_dir: Path) -> dict:
    offsets = {}
    for candidate in [
        s02_dir.parent.parent / "cam_timestamp" / "S02.txt",
        s02_dir.parent / "cam_timestamp" / "S02.txt",
    ]:
        if candidate.exists():
            for line in candidate.read_text().splitlines():
                parts = line.strip().split()
                if len(parts) == 2:
                    offsets[parts[0]] = float(parts[1])
            print(f"Loaded camera time offsets from: {candidate}")
            break
    return offsets


def main():
    offsets = load_cam_offsets(S02_DIR)
    cam_dirs = sorted([d for d in S02_DIR.iterdir() if d.is_dir() and d.name.startswith("c")])

    for cam_dir in cam_dirs:
        cam_id = cam_dir.name
        video_path = cam_dir / "vdo.avi"
        if not video_path.exists():
            continue

        cap = cv2.VideoCapture(str(video_path))
        fps = cap.get(cv2.CAP_PROP_FPS) or FPS_DEFAULT
        cap.release()
        t_offset = offsets.get(cam_id, 0.0)

        model = YOLO("yolo26m.pt")
        print(f"\n--- Tracking {cam_id} @ imgsz={IMGSZ} (offset={t_offset:.3f}s) ---")

        rows = []
        t0 = time.time()
        frame_idx = 0

        results = model.track(
            source=str(video_path),
            tracker="bytetrack.yaml",
            imgsz=IMGSZ,
            conf=CONF,
            classes=VEHICLE_CLASSES,
            device=DEVICE,
            stream=True,
            persist=True,
            verbose=False,
        )

        for res in results:
            frame_idx += 1
            timestamp = round(t_offset + (frame_idx - 1) / fps, 3)

            if res.boxes is not None and res.boxes.id is not None:
                boxes = res.boxes.xyxy.cpu().numpy()
                ids = res.boxes.id.int().cpu().tolist()
                clss = res.boxes.cls.int().cpu().tolist()
                confs = res.boxes.conf.cpu().tolist()

                for box, tid, cls_id, conf in zip(boxes, ids, clss, confs):
                    x1, y1, x2, y2 = [round(float(v), 2) for v in box]
                    rows.append({
                        "camera_id": cam_id,
                        "frame": frame_idx,
                        "timestamp": timestamp,
                        "track_id": tid,
                        "class": model.names[cls_id],
                        "x1": x1, "y1": y1, "x2": x2, "y2": y2,
                        "confidence": round(float(conf), 4),
                    })

        elapsed = time.time() - t0
        run_fps = frame_idx / max(elapsed, 1e-6)
        out_csv = OUT_DIR / f"{cam_id}_tracks.csv"
        pd.DataFrame(rows).to_csv(out_csv, index=False)
        print(f"Saved {len(rows)} detections across {frame_idx} frames -> {out_csv} ({run_fps:.2f} FPS)")


if __name__ == "__main__":
    main()