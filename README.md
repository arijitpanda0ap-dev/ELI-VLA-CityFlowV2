# EVI-VLA — Student 1: Multi-Camera Perception, Tracking, Re-ID & Uncertainty (CityFlowV2)

Part of the **EVI-VLA** (*Evidence-Grounded Uncertainty-Aware Multi-Agent Vision-Language-Action Framework for Cross-Camera Urban Incident Verification and Safe Response*) research prototype.

## Scope & Dataset Boundary
- **Owned Layers:** Layers 2–4 (Preprocessing/Quality Estimation, Detection & Tracking, Cross-Camera Association/Re-ID) plus strict `EvidenceRecord` export for downstream fusion and action gating.
- **Dataset Role:** **CityFlowV2** (Scene `S02`: cameras `c006`, `c007`, `c008`, `c009`; 10 FPS) is used **strictly for multi-camera vehicle tracking, cross-camera identity consistency, quality calibration, and sensor-degradation robustness**—**not** as an accident/incident classification dataset.
- **Important GT Note:** CityFlowV2 only annotates vehicles visible in **≥2 cameras**. Valid single-camera vehicles appear unlabeled in `gt.txt` and count as apparent false positives (especially on `c006`, single-camera precision `18.5%`).

## Pipeline Overview
1. **Detection & Single-Camera Tracking:** `YOLO26-m` + `ByteTrack` (`tracking/`)
2. **Cross-Camera Re-ID:** Fine-tuned `ResNet50ReID` (`last_stride=1`, 2048-dim BNNeck) trained on CityFlowV2-ReID (`reid/`)
3. **Geometry-Aware MTMC Matching:** Homography projection (`calibration.txt`) + cosine appearance distance + temporal overlap + Hungarian matching + union-find clustering
4. **Calibrated Visual Quality & Uncertainty:** Smooth Laplacian crop blur (`1 / (1 + lap_var / 350)` on 128×128 crops), pairwise/edge occlusion, and margin-based cross-camera association uncertainty exported to strict Pydantic v2 `EvidenceRecord` JSONL (`evidence/`)

## Repository Structure
- `configs/cityflow_s02.yaml` — Centralized hyperparameters, thresholds, and hardware settings
- `tracking/` — Reusable CLI (`track_video.py`) and Scene `S02` ByteTrack runners
- `reid/` — Re-ID v1/v2 training, feature extraction, homography matching, and HOTA/IDF1 evaluation
- `evidence/` — Strict Pydantic v2 `schema.py`, uncertainty JSONL exporters, validator, and `merge_tracker_vlm.py`
- `ablation/` — 15-subset camera-count ablation & 7-condition degradation stress test
- `visualization/` — Qualitative success/failure/counterfactual case panel extractor
- `evaluation/metrics.py` — Shared team evaluation metrics
- `logs/experiment_record.md` — Reproducibility log (seeds, hardware, checkpoints, metrics)
- `results/` — CSV tables, `s02_evidence_records_strict.jsonl` (333 records), `s02_assoc_confidence.json`, `plots/`, and `qualitative_cases/` (45 panels + index)

## Setup & External Weights
```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
# Install the appropriate PyTorch build (Intel Arc XPU or CUDA) first, then:
python -m pip install -r requirements.txt
```
- **Raw Dataset:** Download CityFlowV2 (AIC22 Track 1) and CityFlowV2-ReID (AIC21 Track 2) separately — see [`DATA_LICENSE.md`](DATA_LICENSE.md). Update `S02_DIR` / `REID_DIR` path constants at the top of scripts if your data sits outside `D:\AICity22_Track1_MTMC_Tracking\validation\S02`.
- **Trained Checkpoints & Detector (excluded from Git):**
  - `reid_resnet50_cityflow_v2.pth` (93.5 MB): [Download from Google Drive](https://drive.google.com/file/d/1DUIJRkT4mEUP1MABJcezG5qzDaxQEoTb/view?usp=sharing) — save to `checkpoints/reid_resnet50_cityflow_v2.pth`
  - `yolo26m.pt` (42.2 MB): auto-downloaded by Ultralytics on first run
  - `reid_resnet50_cityflow.pth` (v1 baseline, 93.5 MB): only needed to re-run the v1 vs. v2 training comparison

## Reproducing Key Experiments
```powershell
# 1. Cross-camera evidence JSONL export + strict schema check
python evidence/export_s02_uncertainty_json.py
python evidence/validate_strict_s02.py

# 2. Camera-count ablation (all 15 non-empty subsets of c006-c009)
python ablation/run_camera_count_ablation.py

# 3. 7-condition sensor-degradation stress test
python ablation/run_degradation_stress_test.py

# 4. Extract 45 qualitative panels + summary figures
python visualization/extract_s02_case_panels.py

# 5. Merge Student 1 tracker JSONL into teammate VLM JSONL
python evidence/merge_tracker_vlm.py --vlm-jsonl <vlm.jsonl> --tracker-jsonl <tracker.jsonl> --out <merged.jsonl>
```

## Key Results (CityFlowV2 Scene S02)

### Camera-Count Ablation (`results/s02_camera_ablation.csv`)
| Cameras (`K`) | IDF1 (%) | HOTA (%) | MOTA (%) | IDSW | Recall (%) | Precision (%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| 1 (mean ± std) | 38.1 ± 13.5 | 29.4 ± 7.6 | -113.4 ± 76.2 | 14.0 ± 3.7 | 62.2 ± 6.2 | 30.3 ± 15.0 |
| 2 (mean ± std) | 28.9 ± 6.6 | 23.9 ± 3.8 | -5.0 ± 10.2 | 0.3 ± 0.5 | 22.3 ± 7.9 | 47.4 ± 7.9 |
| 3 (mean ± std) | 37.4 ± 3.8 | 27.0 ± 2.5 | -12.5 ± 8.6 | 1.2 ± 0.4 | 34.4 ± 5.1 | 42.6 ± 5.1 |
| **3 Best (`c007+c008+c009`)** | **42.4** | **30.3** | **-8.4** | — | — | — |
| 4 (`c006+c007+c008+c009`) | 40.2 | 27.8 | -19.8 | 4.0 | 42.0 | 40.5 |

### 7-Condition Sensor-Degradation Stress Test (`results/s02_degradation_stress_test.csv`)
| Condition | IDF1 ↑ | HOTA ↑ | MOTA ↑ | IDSW ↓ | Blur Risk | AssocU | PercU ↑ | Degraded Flag |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Normal** | 40.2% | 27.8% | -19.7% | 4 | 0.253 | 0.306 | 0.221 | 0.0% |
| **10% Cam Dropout** | 38.2% | 25.8% | -17.6% | 4 | 0.253 | 0.306 | 0.241 | 0.0% |
| **30% Cam Dropout** | 33.2% | 21.3% | -13.4% | 3 | 0.253 | 0.306 | 0.281 | 100.0% |
| **Motion Blur** | 39.4% | 27.3% | -34.9% | 48 | 0.485 | 0.368 | 0.347 | 16.7% |
| **Rain** | 38.8% | 27.3% | -26.7% | 35 | 0.679 | 0.369 | 0.435 | 65.8% |
| **Fog / Haze** | 36.2% | 25.9% | -37.6% | 44 | 0.863 | 0.364 | 0.516 | 93.5% |
| **Darkness (Night)** | 37.4% | 26.4% | -43.8% | 60 | 0.753 | 0.389 | 0.475 | 83.6% |

### Phase B Uncertainty Export (`results/s02_evidence_records_v2.jsonl`)
- **333 window records** (strict Pydantic v2 validated copy: `results/s02_evidence_records_strict.jsonl`)
- Mean Blur: `0.222` | Mean Occlusion: `0.101` | Mean Assoc Uncertainty: `0.314` | Degraded Windows: `1/333`

### Qualitative Panels (`results/qualitative_cases/`)
- **20 Success Cases** (`S01`–`S20`: 15 four-camera + 5 three-camera matches, all `ACCEPT`)
- **20 Real Failure/Abstention Cases** (`F01`–`F05` GT mismatches, `F06`–`F10` real occlusion, `F11`–`F14` real blur/distant, `F15`–`F17` high association uncertainty, `F18`–`F20` `c006` unlabeled/FP)
- **5 Counterfactual Degradation Panels** (`D01`–`D05`: Motion Blur, Rain, Fog/Haze, Darkness, 50% Occlusion)

## Key Figures
![Re-ID Training Loss](results/plots/fig_reid_training_loss.png)
![Camera-Count Ablation](results/plots/fig_performance_vs_cameras.png)
![Degradation Stress Test](results/plots/fig_performance_vs_degradation.png)
![Qualitative Degradation Matrix](results/plots/fig_s02_degradation_panels.png)
![Qualitative Summary](results/plots/fig_s02_success_vs_failure_summary.png)

## License & Citation
Dataset terms are documented in [`DATA_LICENSE.md`](DATA_LICENSE.md). CityFlowV2 is restricted to non-commercial academic research (Tang et al., CVPR 2019).