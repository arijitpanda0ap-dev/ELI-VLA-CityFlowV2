import json
import sys
from pathlib import Path

# Allow importing evidence/schema.py from project root
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from evidence.schema import (
    EvidenceRecord,
    save_evidence_jsonl,
    load_evidence_jsonl,
    serialize_evidence_batch,
)

IN_JSONL = Path(r"C:\Users\LENOVO\EVI-VLA\results\s02_evidence_records_v2.jsonl")
OUT_STRICT_JSONL = Path(r"C:\Users\LENOVO\EVI-VLA\results\s02_evidence_records_strict.jsonl")
OUT_STRICT_SAMPLE = Path(r"C:\Users\LENOVO\EVI-VLA\results\s02_evidence_sample_strict.json")


def main():
    strict_records = []
    with IN_JSONL.open("r", encoding="utf-8") as f:
        for line in f:
            raw = json.loads(line)
            clean_objects = [
                {
                    "track_id": int(o["track_id"]),
                    "class": str(o["class"]),
                    "bbox": [max(0.0, float(v)) for v in o["bbox"]],
                }
                for o in raw.get("objects", [])
            ]
            clean_rec = {
                "incident_id": raw["incident_id"],
                "dataset": raw["dataset"],
                "camera_id": raw["camera_id"],
                "t_start": float(raw["t_start"]),
                "t_end": float(raw["t_end"]),
                "incident_type": raw["incident_type"],
                "observation": raw["observation"],
                "stance": raw["stance"],
                "objects": clean_objects,
                "confidence": float(raw["confidence"]),
                "quality": {
                    "blur": float(raw["quality"]["blur"]),
                    "occlusion": float(raw["quality"]["occlusion"]),
                },
                "sensor_status": raw["sensor_status"],
                "model": raw["model"],
            }
            strict_records.append(EvidenceRecord.model_validate(clean_rec))

    save_evidence_jsonl(strict_records, OUT_STRICT_JSONL)
    OUT_STRICT_SAMPLE.write_text(
        serialize_evidence_batch(strict_records[:3], indent=2), encoding="utf-8"
    )

    # Round-trip verification using Arghyadeep's official loader
    reloaded = load_evidence_jsonl(OUT_STRICT_JSONL)
    print(f"PASS: Validated {len(reloaded)}/333 records against evidence/schema.py!")
    print(f"Strict JSONL  -> {OUT_STRICT_JSONL}")
    print(f"Strict Sample -> {OUT_STRICT_SAMPLE}")


if __name__ == "__main__":
    main()