import cv2
import torch
import numpy as np
import pandas as pd
from pathlib import Path
from torchvision import transforms

S02_DIR = Path(r"D:\AICity22_Track1_MTMC_Tracking\validation\S02")
TRACKS_DIR = Path(r"C:\Users\LENOVO\EVI-VLA\results\s02_tracks_filtered")
OUT_NPZ = Path(r"C:\Users\LENOVO\EVI-VLA\results\s02_reid_features.npz")

DEVICE = "xpu" if hasattr(torch, "xpu") and torch.xpu.is_available() else "cpu"
SAMPLES_PER_TRACK = 5
BATCH_SIZE = 64

TRANSFORM = transforms.Compose([
    transforms.ToPILImage(),
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])


def load_dinov2():
    print(f"Loading DINOv2 (dinov2_vits14) on {DEVICE}...")
    model = torch.hub.load("facebookresearch/dinov2", "dinov2_vits14")
    model.eval().to(DEVICE)
    return model


@torch.no_grad()
def encode_crops(model, crops_rgb):
    feats = []
    for i in range(0, len(crops_rgb), BATCH_SIZE):
        batch = torch.stack([TRANSFORM(c) for c in crops_rgb[i : i + BATCH_SIZE]]).to(DEVICE)
        emb = model(batch)
        emb = torch.nn.functional.normalize(emb, dim=1)
        feats.append(emb.cpu().numpy())
    return np.vstack(feats)


def main():
    model = load_dinov2()
    cams = ["c006", "c007", "c008", "c009"]

    all_cam_ids, all_track_ids, all_t_starts, all_t_ends, all_embs = [], [], [], [], []

    for cam in cams:
        df = pd.read_csv(TRACKS_DIR / f"{cam}_tracks.csv")
        video_path = S02_DIR / cam / "vdo.avi"

        # Pick up to 5 evenly spaced frames per tracklet
        frame_requests = {}
        track_meta = {}
        for tid, grp in df.groupby("track_id"):
            grp = grp.sort_values("frame")
            track_meta[tid] = (float(grp["timestamp"].min()), float(grp["timestamp"].max()))
            idxs = np.linspace(0, len(grp) - 1, min(SAMPLES_PER_TRACK, len(grp)), dtype=int)
            for _, row in grp.iloc[idxs].iterrows():
                f_idx = int(row["frame"])
                frame_requests.setdefault(f_idx, []).append(
                    (int(tid), int(row["x1"]), int(row["y1"]), int(row["x2"]), int(row["y2"]))
                )

        # Single sequential pass over vdo.avi to grab crops cleanly
        cap = cv2.VideoCapture(str(video_path))
        crop_list, crop_tids = [], []
        f_idx = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            f_idx += 1
            if f_idx in frame_requests:
                h, w = frame.shape[:2]
                for tid, x1, y1, x2, y2 in frame_requests[f_idx]:
                    x1, y1 = max(0, x1), max(0, y1)
                    x2, y2 = min(w, x2), min(h, y2)
                    if x2 - x1 >= 10 and y2 - y1 >= 10:
                        crop_rgb = cv2.cvtColor(frame[y1:y2, x1:x2], cv2.COLOR_BGR2RGB)
                        crop_list.append(crop_rgb)
                        crop_tids.append(tid)
        cap.release()

        print(f"{cam}: extracted {len(crop_list)} vehicle crops for {len(track_meta)} tracklets -> encoding...")
        crop_embs = encode_crops(model, crop_list)

        # Average & re-normalize embeddings per tracklet
        tid_to_embs = {}
        for tid, emb in zip(crop_tids, crop_embs):
            tid_to_embs.setdefault(tid, []).append(emb)

        for tid, emb_list in sorted(tid_to_embs.items()):
            mean_emb = np.mean(emb_list, axis=0)
            mean_emb = mean_emb / (np.linalg.norm(mean_emb) + 1e-8)
            t_start, t_end = track_meta[tid]
            all_cam_ids.append(cam)
            all_track_ids.append(tid)
            all_t_starts.append(t_start)
            all_t_ends.append(t_end)
            all_embs.append(mean_emb)

    np.savez(
        OUT_NPZ,
        cam_ids=np.array(all_cam_ids),
        track_ids=np.array(all_track_ids),
        t_starts=np.array(all_t_starts),
        t_ends=np.array(all_t_ends),
        embeddings=np.vstack(all_embs),
    )
    print(f"\nSaved {len(all_embs)} tracklet embeddings to {OUT_NPZ}")


if __name__ == "__main__":
    main()