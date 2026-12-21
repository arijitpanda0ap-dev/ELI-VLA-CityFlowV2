# Experiment Record — Student 1 (CityFlowV2 S02 Perception, Re-ID & Uncertainty)

**Environment:** Windows | Python 3.10 | Intel Arc GPU (`xpu:0`) | Random Seed: `42`
**Library Versions:** See `requirements.txt` (PyTorch XPU wheel installed separately)

| Field | EXP_S1_REID_V1 | EXP_S1_REID_V2 | EXP_S1_CAM_ABLATION | EXP_S1_DEG_STRESS |
| :--- | :--- | :--- | :--- | :--- |
| **Dataset & Version** | CityFlowV2-ReID (AIC21 Track 2) | CityFlowV2-ReID (AIC21 Track 2) | CityFlowV2 S02 (AIC22 Track 1) | CityFlowV2 S02 (AIC22 Track 1) |
| **Model / Checkpoint** | `ResNet50ReID` (`reid_resnet50_cityflow.pth`) | `ResNet50ReID` (`reid_resnet50_cityflow_v2.pth`) | YOLO26-m + ByteTrack + Re-ID v2 + Homography | Same + synthetic degradations |
| **Learning Rate** | `3.5e-4` (CosineAnnealing) | `<fill>` | N/A (eval) | N/A (eval) |
| **Batch Size** | `64` (`P=16, K=4`) | `<fill>` | `64` (inference) | `64` (inference) |
| **Epochs** | `15` | `<fill>` | N/A | N/A |
| **Random Seed** | `42` | `42` | `42` | `42` |
| **GPU / Device** | Intel Arc (`xpu:0`) | Intel Arc (`xpu:0`) | Intel Arc (`xpu:0`) | Intel Arc (`xpu:0`) |
| **Training / Runtime** | `<fill>` | `<fill>` | `<fill>` | `<fill>` |
| **Key Metrics** | S02 IDF1 25.6%, MOTA -90.1%, IDSW 100 (appearance + time only) | S02 4-cam IDF1 40.2%, HOTA 27.8%, MOTA -19.8%, IDSW 4 | Best 3-cam (`c007+c008+c009`): IDF1 42.4%, HOTA 30.3%, MOTA -8.4% | Normal IDSW 4 → Rain 35 / Fog 44 / Blur 48 / Night 60; Deg% 0.0% → 65.8%–100.0% |
| **Config / Outputs** | `reid/train_reid.py` | `configs/cityflow_s02.yaml` | `results/s02_camera_ablation.csv` | `results/s02_degradation_stress_test.csv` |