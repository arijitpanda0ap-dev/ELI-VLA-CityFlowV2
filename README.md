# EVI-VLA — Student 1: Multi-Camera Perception, Tracking, Re-ID & Uncertainty (CityFlowV2 / VeRi-776 / CARLA B1)

Part of the **EVI-VLA** (*Evidence-Grounded Uncertainty-Aware Multi-Agent Vision-Language-Action Framework for Cross-Camera Urban Incident Verification and Safe Response*) research prototype.

## Scope & Dataset Boundary
- **Owned Layers:** Layers 2–4 (Preprocessing/Quality Estimation, Detection & Tracking, Cross-Camera Association/Re-ID) plus strict `EvidenceRecord` export for downstream fusion and action gating, and the single-camera **Baseline B1** evaluation on CARLA (`test.json`, `N=85`).
- **Dataset Roles:**
  - **CityFlowV2** (Scene `S02`: cameras `c006`, `c007`, `c008`, `c009`; 10 FPS) is used **strictly for multi-camera vehicle tracking, cross-camera identity consistency, quality calibration, and sensor-degradation robustness** — **not** as an accident/incident classification dataset.
  - **CityFlowV2-ReID** (440 IDs, 52,717 images) + **VeRi-776** (575 training IDs parsed from `train_label.xml`, 37,746 images) are combined (`90,463` images / `1,015` unique vehicle IDs) to train degradation-robust cross-camera vehicle Re-ID (`v3`).
  - **CARLA** (`test.json`, `N=85` episodes) is used for single-camera Baseline B1 evaluation (`CAM01`) and cross-team tracker/Re-ID integration (`CAM01–CAM04`).
- **Important CityFlowV2 GT Note:** CityFlowV2 only annotates vehicles visible in **≥2 cameras**. Valid zero-shot `YOLO26-m` detections of single-camera background vehicles appear unlabeled in `gt.txt` and are penalized as apparent false positives (especially on `c006`, single-camera precision `18.5%`), causing negative MOTA on high-recall operating points. Consistent with AI City Challenge Track 1 protocol, **IDF1**, **HOTA**, and **IDSW** are treated as primary association metrics.

## Pipeline Overview
1. **Detection & Single-Camera Tracking:** `YOLO26-m` + `ByteTrack` (`tracking/track_video.py`), supporting both `.mp4`/`.avi` videos and PNG/JPG frame folders, single-window episode mode (`--single-window`), domain-aware blur scaling (`--blur-scale`), and black-frame `sensor_status="missing"` detection.
2. **Cross-Camera Re-ID (`v1 → v2 → v3`):** `ResNet50ReID` (`last_stride=1`, 2048-dim BNNeck, horizontal-flip TTA) with portable `cuda -> xpu -> cpu` inference (`load_reid_v2()` in `reid/extract_s02_reid_v2.py`):
   - `v2`: Trained on CityFlowV2-ReID (`440` IDs, 5-pass PK sampling, BF16 on Intel Arc `xpu`).
   - `v3`: Warm-started from `v2` and trained on **CityFlowV2-ReID + VeRi-776** (`1,015` IDs, `90,463` images) with stochastic degradation augmentation (20% night/low-light + noise, 15% directional motion blur, 10% haze) and unit-sphere normalized batch-hard triplet loss to mitigate night/blur hubness collapse.
3. **Geometry-Aware MTMC Matching:** 3×3 ground-plane homography projection (`calibration.txt`) + cosine appearance distance + temporal overlap + Hungarian matching + union-find clustering.
4. **Calibrated Visual Quality & Uncertainty:** Smooth Laplacian crop blur (`1 / (1 + lap_var / lap_scale)` on 128×128 crops; `lap_scale=350.0` for real CCTV, `80.0` for synthetic CARLA), pairwise/edge occlusion, and margin-based cross-camera association uncertainty exported to strict Pydantic v2 `EvidenceRecord` JSONL (`evidence/`).

## Repository Structure
- `configs/cityflow_s02.yaml` — Centralized hyperparameters, thresholds, v1/v2/v3 training specs, and hardware settings
- `tracking/` — Reusable CLI (`track_video.py`) and Scene `S02` ByteTrack runners
- `reid/` — Re-ID `v1`/`v2`/`v3` training (`train_reid_v3.py`), portable CUDA/XPU feature extraction (`extract_s02_reid_v2.py`), homography matching (`match_s02_v2_hota.py`), and non-destructive `v2` vs. `v3` benchmark (`compare_v2_vs_v3.py`)
- `evidence/` — Strict Pydantic v2 `schema.py`, uncertainty JSONL exporters, validator, and `merge_tracker_vlm.py` (with `_w\d+` fallback join, strict `missing` preservation, and `--quality-mode occlusion_only|tracker`)
- `ablation/` — 15-subset camera-count ablation & 7-condition degradation stress test
- `experiments/` — Single-camera CARLA Baseline B1 runner (`run_carla_baseline_b1.py`)
- `visualization/` — Qualitative success/failure/counterfactual case panel extractor
- `evaluation/metrics.py` — Shared team evaluation metrics
- `logs/experiment_record.md` — Reproducibility log (seeds, hardware, checkpoints, metrics)
- `results/` — CSV tables, `s02_evidence_records_strict.jsonl` (333 records), `s02_assoc_confidence.json`, `plots/`, `plots_v3/`, `carla_b1/`, and `qualitative_cases/` (45 panels + index)

## Setup & External Weights
```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
# Install the appropriate PyTorch build (Intel Arc XPU or NVIDIA CUDA) first, then:
python -m pip install -r requirements.txt
```
- **Raw Datasets (excluded from Git):** Obtain **CityFlowV2** (AIC22 Track 1), **CityFlowV2-ReID** (AIC21 Track 2), and **VeRi-776** separately under academic non-commercial terms — see [`DATA_LICENSE.md`](DATA_LICENSE.md).
- **Trained Checkpoints & Detector (excluded from Git):**
  - **`reid_resnet50_cityflow_veri_v3.pth`** *(CityFlowV2-ReID + VeRi-776 + Night/Blur/Haze Aug, recommended for adverse weather & cross-domain CARLA/WTS)*: [Download from Google Drive](https://drive.google.com/file/d/1wcHQCUEapqxU_zAB57YfMHyVpagakEmS/view?usp=sharing) — save to `checkpoints/reid_resnet50_cityflow_veri_v3.pth`
  - **`reid_resnet50_cityflow_v2.pth`** *(CityFlowV2-ReID baseline, 93.5 MB)*: [Download from Google Drive](https://drive.google.com/file/d/1DUIJRkT4mEUP1MABJcezG5qzDaxQEoTb/view?usp=sharing) — save to `checkpoints/reid_resnet50_cityflow_v2.pth`
  - `yolo26m.pt` (42.2 MB): auto-downloaded by Ultralytics on first run

> Both `v2` and `v3` share the exact same `ResNet50ReID` architecture and load directly via `from reid.extract_s02_reid_v2 import load_reid_v2` on `cuda`, `xpu`, or `cpu`.

## Reproducing Key Experiments
```powershell
# 1. Train & benchmark ResNet50-ReID v3 (CityFlowV2-ReID + VeRi-776 + Degradation Aug)
python reid/train_reid_v3.py
python reid/extract_s02_reid_v2.py --ckpt checkpoints/reid_resnet50_cityflow_veri_v3.pth --out-npz results/s02_reid_v3_features.npz
python reid/compare_v2_vs_v3.py

# 2. Cross-camera evidence JSONL export + strict schema validation
python evidence/export_s02_uncertainty_json.py
python evidence/validate_strict_s02.py

# 3. Camera-count ablation (all 15 non-empty subsets of c006–c009) & 7-condition stress test (v2)
python ablation/run_camera_count_ablation.py
python ablation/run_degradation_stress_test.py

# 4. Extract 45 qualitative panels + summary figures
python visualization/extract_s02_case_panels.py

# 5. Reusable single-camera tracker CLI (video or PNG folder) + VLM merger
python tracking/track_video.py --video <video_or_frame_dir> --incident-id <id> --dataset carla --camera-id CAM01 --single-window
python evidence/merge_tracker_vlm.py --vlm-jsonl <vlm.jsonl> --tracker-jsonl <tracker.jsonl> --out <merged.jsonl> --quality-mode occlusion_only

# 6. CARLA single-camera Baseline B1 (N=85 test episodes)
python experiments/run_carla_baseline_b1.py
```

## Key Results

### 1. Re-ID & Matching Progression on CityFlowV2 Scene S02 (4 Cameras)
| Method | ReID Cutoff | IDF1 ↑ | HOTA ↑ | MOTA ↑ | IDSW ↓ | Recall | Precision |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Zero-Shot DINOv2 (`dinov2_vits14`, time only) | `0.42` | 24.3% | — | -110.4% | 210 | 61.2% | 26.4% |
| `ResNet50-ReID v1` (appearance + time only) | — | 25.6% | — | -90.1% | 100 | 41.7% | 24.1% |
| `ResNet50-ReID v1` + Homography | — | 35.3% | — | -16.2% | 25 | 34.3% | 40.5% |
| **`ResNet50-ReID v2`** + Homography *(CityFlowV2)* | `0.75` | **40.2%** | **27.8%** | -19.8% | 4 | **42.0%** | 40.5% |
| `ResNet50-ReID v2` + Homography *(High-Precision)* | `0.45` | 15.6% | — | **+0.4%** | **1** | 9.4% | **51.2%** |
| **`ResNet50-ReID v3`** + Homography *(CF + VeRi + DegAug)* | `0.75` | 38.0% | 26.9% | -17.7% | **3** | 36.3% | 40.2% |
| **`ResNet50-ReID v3`** + Homography *(calibrated cutoff)* | `0.80` | 39.7% | 27.6% | -19.9% | 7 | 41.3% | 40.3% |

- **Clean S02 Hubness Reduction (`v2 → v3`):** Cross-camera `p99` cosine similarity dropped `0.5032 → 0.4474`, `tail ≥ 0.70` halved (`0.0004 → 0.0002`), `tail ≥ 0.80` dropped to `0.0000`, and frequent 1-NN hubs (`≥5` tracks) dropped `19 → 10`.

### 2. 7-Condition Sensor-Degradation Stress Test: `v2` vs. `v3` (`ReID ≤ 0.75`, `GPS ≤ 18m`)
`v3` beats `v2` on **both MOTA and IDSW across all 7/7 conditions**, cutting adverse-weather identity switches by up to **90.9%**:

| Condition | IDF1 (`v2 → v3`) | HOTA (`v2 → v3`) | MOTA (`v2 → v3`) | IDSW (`v2 → v3`) | IDSW Reduction | `v3` PercU | `v3` Degraded % |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Normal** | 40.25% → 36.01% | 27.80% → 26.12% | -19.73% → **-19.57%** | 4 → **2** | **-50.0%** | 0.216 | 0.0% |
| **10% Cam Dropout** | 38.17% → 33.98% | 25.75% → 24.15% | -17.64% → **-17.52%** | 4 → **2** | **-50.0%** | 0.236 | 0.0% |
| **30% Cam Dropout** | 33.17% → 29.21% | 21.29% → 19.86% | -13.36% → **-13.22%** | 3 → **1** | **-66.7%** | 0.276 | 100.0% |
| **Motion Blur** | 39.43% → 37.25% | 27.31% → 26.39% | -34.94% → **-33.05%** | 48 → **20** | **-58.3%** | 0.341 | 16.7% |
| **Rain** *(unseen in training)* | 38.84% → 38.50% | 27.30% → 27.00% | -26.68% → **-23.19%** | 35 → **30** | **-14.3%** | 0.422 | 65.8% |
| **Fog / Haze** | 36.21% → 32.60% | 25.95% → 24.74% | -37.60% → **-24.67%** | 44 → **4** | **-90.9%** | 0.498 | 93.5% |
| **Darkness (Night)** | 37.44% → 33.04% | 26.43% → 24.87% | -43.80% → **-28.35%** | 60 → **6** | **-90.0%** | 0.445 | 83.6% |

*(Full CSVs: `results/s02_degradation_stress_test.csv` for `v2`, `results/s02_degradation_stress_test_v3.csv` for `v3`.)*

### 3. Camera-Count Ablation (`results/s02_camera_ablation.csv`, `v2`)
| Cameras (`K`) | IDF1 (%) | HOTA (%) | MOTA (%) | IDSW | Recall (%) | Precision (%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| 1 (mean ± std) | 38.1 ± 13.5 | 29.4 ± 7.6 | -113.4 ± 76.2 | 14.0 ± 3.7 | 62.2 ± 6.2 | 30.3 ± 15.0 |
| 2 (mean ± std) | 28.9 ± 6.6 | 23.9 ± 3.8 | -5.0 ± 10.2 | 0.3 ± 0.5 | 22.3 ± 7.9 | 47.4 ± 7.9 |
| 3 (mean ± std) | 37.4 ± 3.8 | 27.0 ± 2.5 | -12.5 ± 8.6 | 1.2 ± 0.4 | 34.4 ± 5.1 | 42.6 ± 5.1 |
| **3 Best (`c007+c008+c009`)** | **42.4** | **30.3** | **-8.4** | — | — | — |
| 4 (`c006+c007+c008+c009`) | 40.2 | 27.8 | -19.8 | 4.0 | 42.0 | 40.5 |

### 4. CARLA Baseline B1 (`results/carla_b1/`, `N=85`, `CAM01`) & Downstream Integration
| Model (CARLA `test.json`, `N=85`) | Accuracy | Macro-F1 | FPR ↓ | ECE ↓ | Coverage | Sel. Risk ↓ | Test AURC ↓ | UAR ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Baseline B1** (`CAM01` + `YOLO26-m + ByteTrack`, no abstention) | 0.3765 | 0.2735 | 1.0000 | 0.4849 | 1.0000 | 0.6235 | 0.6166 | 0.6235 |
| Downstream Merge v2 (`ft4b_v2` + tracker objects/occ, 3 seeds) | 0.8706 | 0.8288 | 0.4074 | 0.1091 | 0.6588 | 0.1071 | 0.0620 | **0.0706** |

- Merging Student 1's single-camera occlusion across all `1,448` CARLA clips (`848` train / `260` val / `340` test) tightened Action Gate Validation AUC-RC std by **~5×** (`0.1761 ± 0.0139 → 0.1756 ± 0.0028`) while reducing Unsafe Action Rate by **~8.8×** relative to single-camera Baseline B1.

### 5. Phase B Uncertainty Export & Qualitative Panels
- **333 strict Pydantic v2 validated S02 windows** (`results/s02_evidence_records_strict.jsonl` + `results/s02_assoc_confidence.json`): Mean Blur `0.222` | Mean Occlusion `0.101` | Mean Assoc Uncertainty `0.314` | Degraded Windows `1/333`.
- **45 Qualitative Panels** (`results/qualitative_cases/`): **20 Success Cases** (`S01–S20`), **20 Real Failure/Abstention Cases** (`F01–F20`), and **5 Counterfactual Degradation Panels** (`D01–D05`).

## Key Figures
![Re-ID Training Loss](results/plots/fig_reid_training_loss.png)
![Camera-Count Ablation](results/plots/fig_performance_vs_cameras.png)
![Degradation Stress Test v2](results/plots/fig_performance_vs_degradation.png)
![Degradation Stress Test v3](results/plots_v3/fig_performance_vs_degradation.png)
![Qualitative Degradation Matrix](results/plots/fig_s02_degradation_panels.png)
![Qualitative Summary](results/plots/fig_s02_success_vs_failure_summary.png)
![CARLA Baseline B1 Risk-Coverage](results/carla_b1/b1_carla_test_risk_coverage.png)
![CARLA Baseline B1 Reliability](results/carla_b1/b1_carla_test_reliability.png)

## License & Citations
Dataset terms are documented in [`DATA_LICENSE.md`](DATA_LICENSE.md). Both **CityFlowV2** (Tang et al., CVPR 2019) and **VeRi-776** (Liu et al., IEEE ICME 2016) are strictly restricted to non-commercial academic research and are not redistributed in this repository.