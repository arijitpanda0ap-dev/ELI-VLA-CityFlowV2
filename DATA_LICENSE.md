# Dataset Licensing & Usage Notice

This repository contains **code, configurations, aggregated metrics, evidence-schema JSONL outputs, and qualitative figures only**. No raw CityFlowV2 / CityFlowV2-ReID video files or image datasets are redistributed here.

## CityFlowV2 & CityFlowV2-ReID
- **Datasets:** AI City Challenge 2022 Track 1 (CityFlowV2 MTMC Tracking) & 2021 Track 2 (CityFlowV2-ReID)
- **Licensor:** NVIDIA Corporation (AI City Challenge)
- **License Document:** `Dataset License Agreement (v. February 9, 2022)` — http://www.aicitychallenge.org/wp-content/uploads/2022/02/Dataset-License-AIC2022.pdf
- **Key Terms:**
  1. Strictly limited to **non-commercial academic research** (no commercial or production use of the dataset or models derived from it).
  2. **No redistribution** of raw videos, images, or annotations to third parties.
  3. Copyright and attribution notices must be preserved.
  4. Dataset is provided "AS IS" without warranty.
- **Required Citation:**
  > Zheng Tang, Milind Naphade, Ming-Yu Liu, Xiaodong Yang, Stan Birchfield, Shuo Wang, Ratnesh Kumar, David Anastasiu, and Jenq-Neng Hwang, "CityFlow: A City-Scale Benchmark for Multi-Target Multi-Camera Vehicle Tracking and Re-Identification," in *Proc. IEEE/CVF Conf. Computer Vision and Pattern Recognition (CVPR)*, 2019.
---

## VeRi-776 Dataset (Vehicle Re-Identification)
- **Source / Maintainers:** Beijing University of Posts and Telecommunications (BUPT) / VehicleReId (https://github.com/VehicleReId/VeRidataset)
- **Access Approval:** Granted via academic email request to Prof. Xinchen Liu (xinchenliu@bupt.cn) on Dec 28, 2026.
- **Official License Terms (from ReadMe.txt):** *"This dataset should be used for research only. Please DO NOT distribute or use it for commercial purpose."* Raw images, XML labels, and archives are kept locally on D:\VeRi776\ and are **not redistributed** in this repository.
- **Usage in EVI-VLA:** Combined 37,746 VeRi-776 training images (575 vehicle IDs parsed from 	rain_label.xml) with 52,717 CityFlowV2-ReID images (440 IDs) = 90,463 images / 1,015 unique IDs to train ResNet50-ReID v3 (eid/train_reid_v3.py) with degradation-aware augmentation.
- **Required Citation:**
  - X. Liu, W. Liu, H. Ma, and H. Fu, "Large-scale vehicle re-identification in urban surveillance videos," in *Proc. IEEE International Conference on Multimedia and Expo (ICME)*, 2016.
