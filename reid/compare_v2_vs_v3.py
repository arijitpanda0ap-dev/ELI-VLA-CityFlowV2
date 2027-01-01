import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def hubness_stats(npz_path: Path, label: str) -> dict:
    data = np.load(npz_path, allow_pickle=True)
    cams = data["cam_ids"]
    embs = data["embeddings"].astype(np.float32)
    embs = embs / np.clip(np.linalg.norm(embs, axis=1, keepdims=True), 1e-8, None)

    sim = embs @ embs.T
    cross_mask = cams[:, None] != cams[None, :]
    cross_vals = sim[cross_mask]

    # Top-1 cross-camera nearest-neighbor hubness (how many tracks pick the same hub)
    masked_sim = np.where(cross_mask, sim, -2.0)
    nn1 = masked_sim.argmax(axis=1)
    counts = np.bincount(nn1, minlength=len(embs))

    stats = {
        "model": label,
        "mean_cross_cos": round(float(cross_vals.mean()), 4),
        "p95_cross_cos": round(float(np.percentile(cross_vals, 95)), 4),
        "p99_cross_cos": round(float(np.percentile(cross_vals, 99)), 4),
        "tail_ge_070": round(float((cross_vals >= 0.70).mean()), 4),
        "tail_ge_080": round(float((cross_vals >= 0.80).mean()), 4),
        "max_1nn_hub_count": int(counts.max()),
        "hub_ge_5_tracks": int((counts >= 5).sum()),
    }
    return stats


def find_col(df: pd.DataFrame, candidates: list[str]) -> str | None:
    lower_map = {c.lower().strip(): c for c in df.columns}
    for cand in candidates:
        if cand.lower() in lower_map:
            return lower_map[cand.lower()]
    for c in df.columns:
        cl = c.lower()
        for cand in candidates:
            if cand.lower() in cl:
                return c
    return None


def print_side_by_side_stress(v2_csv: Path, v3_csv: Path) -> None:
    if not v2_csv.is_file() or not v3_csv.is_file():
        print(f"Skipping side-by-side table (missing {v2_csv} or {v3_csv}).")
        return

    df2 = pd.read_csv(v2_csv)
    df3 = pd.read_csv(v3_csv)

    c_cond = find_col(df2, ["condition", "degradation"])
    c_idf1 = find_col(df2, ["idf1"])
    c_hota = find_col(df2, ["hota"])
    c_mota = find_col(df2, ["mota"])
    c_idsw = find_col(df2, ["idsw"])

    if not all([c_cond, c_idf1, c_hota, c_mota, c_idsw]):
        print("Column names differ from expected; printing raw v3 table:")
        print(df3.to_string(index=False))
        return

    merged = df2[[c_cond, c_idf1, c_hota, c_mota, c_idsw]].merge(
        df3[[c_cond, c_idf1, c_hota, c_mota, c_idsw]],
        on=c_cond,
        suffixes=("_v2", "_v3"),
    )

    print("\n=== 7-CONDITION STRESS TEST: ResNet50-ReID v2 vs. v3 (CityFlowV2 S02) ===")
    print(
        f"{'Condition':<24} | {'IDF1 (v2 -> v3)':<18} | {'HOTA (v2 -> v3)':<18} | "
        f"{'MOTA (v2 -> v3)':<18} | {'IDSW (v2 -> v3)':<16}"
    )
    print("-" * 106)
    for _, r in merged.iterrows():
        i2, i3 = float(r[f"{c_idf1}_v2"]), float(r[f"{c_idf1}_v3"])
        h2, h3 = float(r[f"{c_hota}_v2"]), float(r[f"{c_hota}_v3"])
        m2, m3 = float(r[f"{c_mota}_v2"]), float(r[f"{c_mota}_v3"])
        s2, s3 = int(r[f"{c_idsw}_v2"]), int(r[f"{c_idsw}_v3"])
        print(
            f"{str(r[c_cond]):<24} | {i2:6.2f} -> {i3:6.2f}   | {h2:6.2f} -> {h3:6.2f}   | "
            f"{m2:6.2f} -> {m3:6.2f}   | {s2:4d} -> {s3:4d}"
        )


def main():
    p = argparse.ArgumentParser(description="Non-destructive v2 vs. v3 benchmark on CityFlowV2 S02.")
    p.add_argument("--skip-stress", action="store_true", help="Only run clean S02 MTMC + hubness check")
    args = p.parse_args()

    # 1. Clean S02 MTMC evaluation on v3 (leaves v2 files untouched)
    print("=== 1. RUNNING CLEAN SCENE S02 MTMC ON ResNet50-ReID v3 ===")
    import reid.match_s02_v2_hota as matcher

    matcher.FEAT_NPZ = ROOT / "results" / "s02_reid_v3_features.npz"
    matcher.OUT_CSV = ROOT / "results" / "s02_mtmc_tracks_v3.csv"
    matcher.OUT_ASSOC = ROOT / "results" / "s02_assoc_confidence_v3.json"
    matcher.main()

    # 2. Cross-camera embedding hubness check (v2 vs v3)
    print("\n=== 2. CROSS-CAMERA EMBEDDING HUBNESS (CLEAN S02, v2 vs. v3) ===")
    v2_npz = ROOT / "results" / "s02_reid_v2_features.npz"
    v3_npz = ROOT / "results" / "s02_reid_v3_features.npz"
    rows = []
    if v2_npz.is_file():
        rows.append(hubness_stats(v2_npz, "ReID_v2 (CityFlow)"))
    if v3_npz.is_file():
        rows.append(hubness_stats(v3_npz, "ReID_v3 (CF+VeRi+DegAug)"))
    if rows:
        print(pd.DataFrame(rows).to_string(index=False))

    if args.skip_stress:
        return

    # 3. 7-Condition Degradation Stress Test on v3 (leaves v2 CSV & plot untouched)
    print("\n=== 3. RUNNING 7-CONDITION DEGRADATION STRESS TEST ON ResNet50-ReID v3 ===")
    import ablation.run_degradation_stress_test as stress

    stress.CKPT_PATH = ROOT / "checkpoints" / "reid_resnet50_cityflow_veri_v3.pth"
    stress.OUT_CSV = ROOT / "results" / "s02_degradation_stress_test_v3.csv"
    stress.PLOTS_DIR = ROOT / "results" / "plots_v3"
    stress.PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    stress.main()

    print_side_by_side_stress(
        ROOT / "results" / "s02_degradation_stress_test.csv",
        ROOT / "results" / "s02_degradation_stress_test_v3.csv",
    )


if __name__ == "__main__":
    main()