"""Merge Student 1 tracker/Re-ID/quality JSONL with VLM EvidenceRecord JSONL."""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from evidence.schema import EvidenceRecord, load_evidence_jsonl  # noqa: E402

_WIN_SUFFIX_RE = re.compile(r"_w\d+$")


def _strip_window_suffix(incident_id: str) -> str:
    return _WIN_SUFFIX_RE.sub("", incident_id)


def merge_records(
    vlm_jsonl: Path,
    tracker_jsonl: Path,
    out_jsonl: Path,
    quality_mode: str = "occlusion_only",
) -> int:
    """Merge tracker objects & quality into VLM EvidenceRecord JSONL.

    quality_mode:
      - 'occlusion_only': inject tracker objects + occlusion; preserve VLM blur & sensor_status
                          (recommended for synthetic CARLA where crop Laplacian blur differs from real CCTV)
      - 'tracker':        inject tracker objects, blur, occlusion, and sensor_status (while NEVER clearing 'missing')
    """
    vlm_recs = load_evidence_jsonl(vlm_jsonl)
    trk_recs = load_evidence_jsonl(tracker_jsonl)

    # Index by exact (incident_id, camera_id) AND stripped fallback (without _w0000)
    trk_exact = {(r.incident_id, r.camera_id): r for r in trk_recs}
    trk_base = {}
    for r in trk_recs:
        key = (_strip_window_suffix(r.incident_id), r.camera_id)
        trk_base.setdefault(key, r)

    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    matched = 0
    preserved_missing = 0

    with out_jsonl.open("w", encoding="utf-8") as fout:
        for vrec in vlm_recs:
            data = vrec.model_dump(by_alias=True)
            trec = trk_exact.get((vrec.incident_id, vrec.camera_id))
            if trec is None:
                trec = trk_base.get((_strip_window_suffix(vrec.incident_id), vrec.camera_id))

            if trec is not None:
                matched += 1
                tdata = trec.model_dump(by_alias=True)
                is_missing = (vrec.sensor_status == "missing") or (trec.sensor_status == "missing")

                if is_missing:
                    data["objects"] = []
                    data["sensor_status"] = "missing"
                    data["stance"] = "not_visible"
                    data["confidence"] = 0.0
                    preserved_missing += 1
                else:
                    data["objects"] = tdata["objects"]
                    if quality_mode == "occlusion_only":
                        # Preserve frame-level VLM blur & sensor_status; inject tracker occlusion
                        data["quality"]["occlusion"] = tdata["quality"]["occlusion"]
                    else:
                        data["quality"] = tdata["quality"]
                        data["sensor_status"] = tdata["sensor_status"]

                data["model"] = f"{vrec.model}+{trec.model}"

            merged = EvidenceRecord.model_validate(data)
            fout.write(merged.to_json(indent=None, by_alias=True) + "\n")

    print(
        f"[PASS] Merged {len(vlm_recs)} records -> {out_jsonl} "
        f"(matched: {matched}/{len(vlm_recs)}, missing preserved: {preserved_missing}, mode={quality_mode})"
    )
    return len(vlm_recs)


def main() -> None:
    p = argparse.ArgumentParser(description="Merge Student 1 tracker JSONL into VLM JSONL.")
    p.add_argument("--vlm-jsonl", type=Path, required=True)
    p.add_argument("--tracker-jsonl", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument(
        "--quality-mode",
        choices=["occlusion_only", "tracker"],
        default="occlusion_only",
        help="occlusion_only preserves VLM blur/status (best for CARLA); tracker overwrites blur/status except 'missing'.",
    )
    args = p.parse_args()
    merge_records(args.vlm_jsonl, args.tracker_jsonl, args.out, quality_mode=args.quality_mode)


if __name__ == "__main__":
    main()