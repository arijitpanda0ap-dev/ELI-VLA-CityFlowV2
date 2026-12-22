import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import cv2
import numpy as np
import pandas as pd
import torch
from ultralytics import YOLO

# Ensure project root (C:\Users\LENOVO\EVI-VLA) is importable for evaluation.metrics
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from evaluation.metrics import (
    compute_brier_score,
    compute_classification_metrics,
    compute_coverage,
    compute_ece,
    compute_risk_coverage_curve,
    compute_selective_risk,
    compute_unsafe_action_rate,
    plot_reliability_diagram,
)

# COCO classes used for urban traffic scenes (vehicles + pedestrians)
PERSON_CLS = {0}
VEHICLE_CLS = {2, 3, 5, 7}  # car, motorcycle, bus, truck
TRACK_CLASSES = sorted(PERSON_CLS | VEHICLE_CLS)

# Pre-specified, un-tuned Baseline B1 thresholds (NEVER tuned on test.json)
VV_IOU_SAT = 0.30          # max vehicle-vehicle IoU mapped to 1.0 (0.50 score at IoU=0.15)
VP_IOU_SAT = 0.10          # max vehicle-pedestrian IoU mapped to 1.0 (0.50 score at IoU=0.05)
DECEL_WEIGHT = 0.70        # caps abrupt-deceleration-only score
DECEL_MIN_PREV_PX_S = 25.0 # ignore stationary/parked vehicles (px/s)
DECISION_THRESHOLD = 0.50  # neutral threshold for binary incident prediction
BLACK_FRAME_MEAN_THRESH = 2.0


def select_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if hasattr(torch, "xpu") and torch.xpu.is_available():
        return "xpu"
    return "cpu"


def compute_crop_blur_bgr(crop_bgr: np.ndarray) -> float:
    """Calibrated blur score in (0, 1] matching Student 1 CityFlowV2 pipeline."""
    if crop_bgr.size == 0 or crop_bgr.shape[0] < 8 or crop_bgr.shape[1] < 8:
        return 1.0
    gray = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY)
    gray = cv2.resize(gray, (128, 128), interpolation=cv2.INTER_AREA)
    lap_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    return float(np.clip(1.0 / (1.0 + (lap_var / 350.0)), 0.0, 1.0))


def box_iou(a, b) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0.0:
        return 0.0
    area_a = max(1e-6, (a[2] - a[0]) * (a[3] - a[1]))
    area_b = max(1e-6, (b[2] - b[0]) * (b[3] - b[1]))
    return float(inter / (area_a + area_b - inter))


def compute_box_occlusion(box, frame_boxes, frame_w: int, frame_h: int) -> float:
    x1, y1, x2, y2 = box
    area = max((x2 - x1) * (y2 - y1), 1.0)
    max_ov = 0.0
    for ox1, oy1, ox2, oy2 in frame_boxes:
        if abs(ox1 - x1) < 1e-2 and abs(oy1 - y1) < 1e-2 and abs(ox2 - x2) < 1e-2 and abs(oy2 - y2) < 1e-2:
            continue
        ix1, iy1 = max(x1, ox1), max(y1, oy1)
        ix2, iy2 = min(x2, ox2), min(y2, oy2)
        inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
        if inter > 0.0:
            max_ov = max(max_ov, inter / area)
    edge_pen = 0.25 if (x1 <= 5 or y1 <= 5 or x2 >= frame_w - 5 or y2 >= frame_h - 5) else 0.0
    return float(np.clip(max(max_ov, edge_pen), 0.0, 1.0))


def reset_ultralytics_trackers(model: YOLO) -> None:
    """Prevent ByteTrack ID / Kalman state from bleeding across episodes."""
    predictor = getattr(model, "predictor", None)
    if predictor is None:
        return
    trackers = getattr(predictor, "trackers", None)
    if not trackers:
        return
    for trk in trackers:
        try:
            trk.reset()
        except Exception:
            model.predictor = None
            return


def parse_frame_number(path: Path, fallback_idx: int) -> int:
    try:
        return int(path.stem)
    except ValueError:
        return fallback_idx


def evaluate_episode(
    model: YOLO,
    ep: dict,
    data_root: Path,
    camera_id: str,
    device: str,
    imgsz: int,
    conf_thresh: float,
) -> dict:
    t0 = time.perf_counter()
    ep_rel = str(ep["episode_dir"]).replace("\\", "/")
    ep_dir = data_root / ep_rel
    cam_dir = ep_dir / camera_id

    fps = 10.0
    meta_path = ep_dir / "metadata.json"
    if meta_path.is_file():
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            fps = float(meta.get("fps", 10.0))
        except Exception:
            fps = 10.0

    frame_paths = sorted(cam_dir.glob("*.png")) if cam_dir.is_dir() else []
    if not frame_paths and cam_dir.is_dir():
        frame_paths = sorted(cam_dir.glob("*.jpg"))

    reset_ultralytics_trackers(model)

    total_frames = len(frame_paths)
    valid_frames = 0
    bad_frames = 0
    total_dets = 0

    max_vv_iou = 0.0
    max_vp_iou = 0.0
    min_vp_dist_norm = 99.0
    max_decel_ratio = 0.0
    stopped_after_motion_tracks = set()

    det_confs = []
    crop_blurs = []
    box_occs = []

    # Per-track trajectory: tid -> list of (frame_num, cx, cy, diag, cls_id)
    track_hist = defaultdict(list)
    # Smoothed speed state per track: tid -> list of (frame_num, speed_px_s)
    track_speeds = defaultdict(list)
    track_moved_fast = set()

    for idx, fp in enumerate(frame_paths):
        frame = cv2.imread(str(fp))
        if frame is None or frame.size == 0 or float(frame.mean()) < BLACK_FRAME_MEAN_THRESH:
            bad_frames += 1
            continue

        valid_frames += 1
        h, w = frame.shape[:2]
        f_num = parse_frame_number(fp, idx)

        results = model.track(
            frame,
            persist=True,
            tracker="bytetrack.yaml",
            classes=TRACK_CLASSES,
            conf=conf_thresh,
            imgsz=imgsz,
            device=device,
            verbose=False,
        )

        boxes = results[0].boxes if results else None
        if boxes is None or len(boxes) == 0:
            continue

        xyxy = boxes.xyxy.cpu().numpy()
        confs = boxes.conf.cpu().numpy()
        clss = boxes.cls.cpu().numpy().astype(int)
        tids = (
            boxes.id.cpu().numpy().astype(int)
            if boxes.id is not None
            else np.array([-1] * len(xyxy), dtype=int)
        )

        all_boxes_list = xyxy.tolist()
        veh_boxes = []
        ped_boxes = []

        for box, c, cls_id, tid in zip(xyxy, confs, clss, tids):
            total_dets += 1
            det_confs.append(float(c))

            ix1, iy1 = max(0, int(box[0])), max(0, int(box[1]))
            ix2, iy2 = min(w, int(box[2])), min(h, int(box[3]))
            crop_blurs.append(compute_crop_blur_bgr(frame[iy1:iy2, ix1:ix2]))
            box_occs.append(compute_box_occlusion(box, all_boxes_list, w, h))

            bw, bh = max(1.0, float(box[2] - box[0])), max(1.0, float(box[3] - box[1]))
            cx, cy = 0.5 * float(box[0] + box[2]), 0.5 * float(box[1] + box[3])
            diag = float(np.hypot(bw, bh))

            if cls_id in VEHICLE_CLS:
                veh_boxes.append((box, cx, cy, diag))
            elif cls_id in PERSON_CLS:
                ped_boxes.append((box, cx, cy, diag))

            if tid >= 0 and cls_id in VEHICLE_CLS:
                hist = track_hist[int(tid)]
                if hist:
                    prev_f, prev_cx, prev_cy, _, _ = hist[-1]
                    df = max(1, f_num - prev_f)
                    dt = df / max(fps, 1e-6)
                    speed_px_s = float(np.hypot(cx - prev_cx, cy - prev_cy) / dt)
                    sp_list = track_speeds[int(tid)]
                    sp_list.append((f_num, speed_px_s))

                    if speed_px_s >= DECEL_MIN_PREV_PX_S:
                        track_moved_fast.add(int(tid))

                    if len(sp_list) >= 4:
                        prev_win = float(np.mean([s for _, s in sp_list[-4:-2]]))
                        curr_win = float(np.mean([s for _, s in sp_list[-2:]]))
                        if prev_win >= DECEL_MIN_PREV_PX_S:
                            ratio = float(np.clip((prev_win - curr_win) / prev_win, 0.0, 1.0))
                            max_decel_ratio = max(max_decel_ratio, ratio)
                            if int(tid) in track_moved_fast and curr_win < 8.0:
                                stopped_after_motion_tracks.add(int(tid))
                hist.append((f_num, cx, cy, diag, int(cls_id)))

        # Frame-level pairwise vehicle-vehicle overlap
        for i in range(len(veh_boxes)):
            for j in range(i + 1, len(veh_boxes)):
                ov = box_iou(veh_boxes[i][0], veh_boxes[j][0])
                if ov > max_vv_iou:
                    max_vv_iou = ov

        # Frame-level pairwise vehicle-pedestrian overlap & normalized proximity
        for vb, vcx, vcy, vdiag in veh_boxes:
            for pb, pcx, pcy, pdiag in ped_boxes:
                ov = box_iou(vb, pb)
                if ov > max_vp_iou:
                    max_vp_iou = ov
                dist_n = float(np.hypot(vcx - pcx, vcy - pcy) / max(1.0, 0.5 * (vdiag + pdiag)))
                if dist_n < min_vp_dist_norm:
                    min_vp_dist_norm = dist_n

    elapsed = max(1e-6, time.perf_counter() - t0)
    bad_frame_ratio = (
        1.0 if total_frames == 0 else float(bad_frames / total_frames)
    )
    mean_det_conf = float(np.mean(det_confs)) if det_confs else 0.0
    mean_blur = float(np.mean(crop_blurs)) if crop_blurs else 1.0
    mean_occ = float(np.mean(box_occs)) if box_occs else 0.0

    # Zero-shot detector-only Baseline B1 incident score
    s_vv = float(np.clip(max_vv_iou / VV_IOU_SAT, 0.0, 1.0))
    s_vp = float(np.clip(max_vp_iou / VP_IOU_SAT, 0.0, 1.0))
    s_stop = float(np.clip(max_decel_ratio, 0.0, 1.0))
    y_prob = float(np.clip(max(s_vv, s_vp, DECEL_WEIGHT * s_stop), 0.0, 1.0))
    y_pred = int(y_prob >= DECISION_THRESHOLD)

    # Perception-side uncertainty proxy (used solely to plot B1 risk-coverage curve)
    uncertainty = float(
        np.clip(
            0.45 * mean_blur + 0.35 * (1.0 - mean_det_conf) + 0.20 * bad_frame_ratio,
            0.0,
            1.0,
        )
    )

    return {
        "episode_id": ep["episode_id"],
        "scenario_type": ep["scenario_type"],
        "degradation": ep["degradation"],
        "is_degraded": bool(ep.get("is_degraded", False)),
        "camera_id": camera_id,
        "y_true": int(ep["label"]),
        "y_prob": round(y_prob, 4),
        "y_pred": y_pred,
        "uncertainty": round(uncertainty, 4),
        "max_vv_iou": round(max_vv_iou, 4),
        "max_vp_iou": round(max_vp_iou, 4),
        "min_vp_dist_norm": round(min_vp_dist_norm, 4) if min_vp_dist_norm < 90.0 else None,
        "max_decel_ratio": round(max_decel_ratio, 4),
        "num_stopped_after_motion": len(stopped_after_motion_tracks),
        "num_vehicle_tracks": len(track_hist),
        "total_detections": total_dets,
        "frames_total": total_frames,
        "frames_valid": valid_frames,
        "bad_frame_ratio": round(bad_frame_ratio, 4),
        "mean_det_conf": round(mean_det_conf, 4),
        "mean_blur": round(mean_blur, 4),
        "mean_occ": round(mean_occ, 4),
        "elapsed_sec": round(elapsed, 2),
        "fps": round(valid_frames / elapsed, 2) if valid_frames > 0 else 0.0,
    }


def summarize_results(df: pd.DataFrame, out_dir: Path) -> dict:
    y_true = df["y_true"].values
    y_prob = df["y_prob"].values
    y_pred = df["y_pred"].values
    unc = df["uncertainty"].values
    # Baseline B1 has NO abstention gate -> accepts every episode
    decisions = np.ones(len(df), dtype=bool)

    cls_m = compute_classification_metrics(y_true, y_pred)
    ece = compute_ece(y_true, y_prob, n_bins=10)
    brier = compute_brier_score(y_true, y_prob)
    cov = compute_coverage(decisions)
    sel_risk = compute_selective_risk(y_true, y_pred, decisions)
    uar_m = compute_unsafe_action_rate(y_true, y_pred)

    _, _, aurc = compute_risk_coverage_curve(
        y_true,
        y_prob,
        unc,
        decision_threshold=DECISION_THRESHOLD,
        save_path=out_dir / "b1_carla_test_risk_coverage.png",
        title="Baseline B1 (CAM01 + YOLO26-m) Risk-Coverage Curve (CARLA Test)",
    )
    plot_reliability_diagram(
        y_true,
        y_prob,
        n_bins=10,
        save_path=out_dir / "b1_carla_test_reliability.png",
        title="Baseline B1 (CAM01 + YOLO26-m) Reliability Diagram (CARLA Test)",
    )

    by_degradation = {}
    for deg, grp in df.groupby("degradation"):
        yt, yp, ypr = grp["y_true"].values, grp["y_pred"].values, grp["y_prob"].values
        gm = compute_classification_metrics(yt, yp)
        gu = compute_unsafe_action_rate(yt, yp)
        by_degradation[str(deg)] = {
            "n": int(len(grp)),
            "accuracy": round(gm["accuracy"], 4),
            "precision": round(gm["precision"], 4),
            "recall": round(gm["recall"], 4),
            "macro_f1": round(gm["macro_f1"], 4),
            "fpr": round(gm["fpr"], 4),
            "fnr": round(gm["fnr"], 4),
            "ece": round(compute_ece(yt, ypr, n_bins=10), 4),
            "unsafe_action_rate": round(gu["unsafe_action_rate"], 4),
            "mean_blur": round(float(grp["mean_blur"].mean()), 4),
            "bad_frame_ratio": round(float(grp["bad_frame_ratio"].mean()), 4),
        }

    by_scenario = {}
    for stype, grp in df.groupby("scenario_type"):
        yt, yp = grp["y_true"].values, grp["y_pred"].values
        by_scenario[str(stype)] = {
            "n": int(len(grp)),
            "true_positive_rate_label": round(float(yt.mean()), 4),
            "accuracy": round(float((yt == yp).mean()), 4),
            "pred_positive_rate": round(float(yp.mean()), 4),
            "mean_y_prob": round(float(grp["y_prob"].mean()), 4),
        }

    return {
        "baseline": "B1_single_camera_detector",
        "dataset": "carla_test_split",
        "camera_id": str(df["camera_id"].iloc[0]),
        "model": "yolo26m.pt + bytetrack (zero-shot fixed physics heuristic, no test tuning)",
        "decision_threshold": DECISION_THRESHOLD,
        "heuristics": {
            "vv_iou_saturation": VV_IOU_SAT,
            "vp_iou_saturation": VP_IOU_SAT,
            "decel_weight": DECEL_WEIGHT,
            "decel_min_prev_px_s": DECEL_MIN_PREV_PX_S,
        },
        "num_episodes": int(len(df)),
        "label_counts": {"0": int((y_true == 0).sum()), "1": int((y_true == 1).sum())},
        "overall": {
            **{k: round(v, 4) for k, v in cls_m.items()},
            "ece": round(ece, 4),
            "brier": round(brier, 4),
            "coverage": round(cov, 4),
            "selective_risk": round(sel_risk, 4),
            "aurc": round(aurc, 4),
            **{k: round(v, 4) for k, v in uar_m.items()},
        },
        "efficiency": {
            "total_frames_valid": int(df["frames_valid"].sum()),
            "total_elapsed_sec": round(float(df["elapsed_sec"].sum()), 2),
            "mean_fps": round(
                float(df["frames_valid"].sum() / max(df["elapsed_sec"].sum(), 1e-6)), 2
            ),
        },
        "by_degradation": by_degradation,
        "by_scenario_type": by_scenario,
    }


def parse_args():
    p = argparse.ArgumentParser(description="Run EVI-VLA Baseline B1 on CARLA test.json (CAM01)")
    p.add_argument("--data-root", type=Path, default=Path(r"D:\carla"))
    p.add_argument("--split-json", type=Path, default=Path(r"D:\carla\datasets\splits\test.json"))
    p.add_argument("--camera-id", type=str, default="CAM01")
    p.add_argument("--weights", type=Path, default=ROOT_DIR / "yolo26m.pt")
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--conf", type=float, default=0.25)
    p.add_argument("--out-dir", type=Path, default=ROOT_DIR / "results" / "carla_b1")
    p.add_argument("--max-episodes", type=int, default=None, help="Optional cap for smoke test")
    return p.parse_args()


def main():
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    device = select_device()

    weights_str = str(args.weights) if args.weights.is_file() else "yolo26m.pt"
    episodes = json.loads(args.split_json.read_text(encoding="utf-8"))
    if args.max_episodes is not None:
        episodes = episodes[: args.max_episodes]

    print(f"[Baseline B1] Device={device} | Weights={weights_str} | Camera={args.camera_id} | Episodes={len(episodes)}")
    model = YOLO(weights_str)

    rows = []
    for i, ep in enumerate(episodes, start=1):
        row = evaluate_episode(
            model=model,
            ep=ep,
            data_root=args.data_root,
            camera_id=args.camera_id,
            device=device,
            imgsz=args.imgsz,
            conf_thresh=args.conf,
        )
        rows.append(row)
        print(
            f"[{i:02d}/{len(episodes):02d}] {row['episode_id']:<38} | deg={row['degradation']:<21} | "
            f"y={row['y_true']} p={row['y_prob']:.2f} pred={row['y_pred']} | "
            f"vv={row['max_vv_iou']:.2f} vp={row['max_vp_iou']:.2f} dec={row['max_decel_ratio']:.2f} | "
            f"blur={row['mean_blur']:.2f} fps={row['fps']:.1f}"
        )

    df = pd.DataFrame(rows)
    csv_path = args.out_dir / "b1_carla_test_episodes.csv"
    df.to_csv(csv_path, index=False)

    summary = summarize_results(df, args.out_dir)
    json_path = args.out_dir / "b1_carla_test_metrics.json"
    json_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    ov = summary["overall"]
    print("\n=== BASELINE B1 OVERALL (CARLA test.json, CAM01) ===")
    print(
        f"N={summary['num_episodes']} | Acc={ov['accuracy']:.4f} | Prec={ov['precision']:.4f} | "
        f"Rec={ov['recall']:.4f} | Macro-F1={ov['macro_f1']:.4f} | FPR={ov['fpr']:.4f} | FNR={ov['fnr']:.4f}"
    )
    print(
        f"ECE={ov['ece']:.4f} | Brier={ov['brier']:.4f} | Coverage={ov['coverage']:.4f} | "
        f"SelectiveRisk={ov['selective_risk']:.4f} | AURC={ov['aurc']:.4f} | "
        f"UnsafeActionRate={ov['unsafe_action_rate']:.4f}"
    )
    print(f"Mean FPS={summary['efficiency']['mean_fps']} | Saved CSV -> {csv_path} | JSON -> {json_path}")

    print("\n=== BY DEGRADATION ===")
    print(f"{'Degradation':<22} | {'N':>2} | {'Macro-F1':>8} | {'Recall':>6} | {'FPR':>5} | {'UAR':>6} | {'Blur':>5} | {'BadF':>5}")
    print("-" * 82)
    for deg, d in summary["by_degradation"].items():
        print(
            f"{deg:<22} | {d['n']:>2d} | {d['macro_f1']:>8.4f} | {d['recall']:>6.4f} | "
            f"{d['fpr']:>5.3f} | {d['unsafe_action_rate']:>6.4f} | {d['mean_blur']:>5.3f} | {d['bad_frame_ratio']:>5.3f}"
        )


if __name__ == "__main__":
    main()