# ChloroScan End-to-End Evaluation & Root-Cause Diagnosis

**Date:** 2026-12-10  
**Evaluated Pipeline:** `lib/features/home/plant_inference_service.dart` + `assets/models/model1_gatekeeper.tflite` + `assets/models/ocsvm_params.json` + `assets/models/model2_classifier.tflite`  
**Scripts & Raw Data:** `scripts/curate_eval_dataset.py`, `scripts/evaluate_pipeline.py`, `docs/eval_results.json`

---

## 1. Executive Summary

While the deployed models perform near-perfectly on the in-distribution 256×256 Drive dataset (`drive_Bercak Daun`: **100.00%** Stage 1 acceptance, **100.00%** Stage 2 accuracy, **91.2%** mean confidence, `n=60`), evaluation on a **curated 82-image real-world online test set** (37 maize leaf/plant photos across 4 conditions + 45 non-maize photos across monocot leaves, broadleaf plants, green clutter, and general objects) reveals **severe systemic failure**:

1. **Stage 1 Gatekeeper (`model1_gatekeeper.tflite` + `ocsvm_params.json`, `threshold = -1.5`):**
   - **Accuracy:** **62.20%** (`TP=19`, `FN=18`, `FP=13`, `TN=32`)
   - **False Negative Rate (FNR):** **48.65%** — nearly half of real maize photos are rejected (including **11/12** healthy maize photos).
   - **False Positive Rate (FPR):** **28.89%** — **5/9** green clutter, **4/12** non-maize monocot leaves (sorghum, sugarcane, rice), and **4/12** other plant leaves pass as "Maize".
   - **No usable threshold exists:** Maize scores (`[-5.03, -1.47, +1.68]`) and non-maize scores (`[-7.52, -2.24, +1.01]`) overlap heavily. Raising the threshold to `0.05` reduces FPR to `8.9%` but collapses maize recall (TPR) to **24.3%**.

2. **Stage 2 Classifier (`model2_classifier.tflite`) & Uncertainty Gate (`< 0.60`):**
   - **Domain-shift collapse to `Bercak Daun`:** On online maize photos, Stage 2 predicts **`Bercak Daun` on 35/37 (94.6%)** images — achieving only **6/37 (16.2%)** accuracy across classes (`0/12` healthy, `1/10` common rust, `1/10` northern blight, `4/5` gray leaf spot).
   - **Closed-set overconfidence on False Positives:** **12/13 (92.3%)** non-maize images that slipped past Stage 1 also passed the `>= 60%` confidence gate (`73.6%–74.7%` mean confidence on non-maize leaves), producing confident false diagnoses.

---

## 2. Quantitative Evaluation Results

### 2.1 Curated Online Test Set (`n = 82`: 37 Maize, 45 Non-Maize)

Images were curated from verified Wikimedia Commons and iNaturalist (`research` grade) observations (`eval_dataset/manifest.json`), excluding 4 non-leaf microscopy/illustration artifacts.

| Category | `n` | Ground Truth | Gatekeeper Accepted (`>= -1.5`) | Passed + Conf `>= 60%` | Score `[min, med, max]` | Mean Stage 2 Conf | Stage 2 Correct (All) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `maize_healthy` | 12 | Maize (`Daun Sehat`) | **1 / 12** (8.3%) | 0 / 12 | `[-5.03, -3.44, -0.32]` | 67.2% | **0 / 12** |
| `maize_common_rust` | 10 | Maize (`Karat Daun`) | **9 / 10** (90.0%) | 6 / 10 | `[-1.67, -0.34, +1.68]` | 65.3% | **1 / 10** |
| `maize_northern_blight` | 10 | Maize (`Hawar Daun`) | **7 / 10** (70.0%) | 6 / 10 | `[-2.90, -0.42, +1.22]` | 73.5% | **1 / 10** |
| `maize_gray_leaf_spot` | 5 | Maize (`Bercak Daun`) | **2 / 5** (40.0%) | 1 / 5 | `[-2.90, -1.68, +1.61]` | 66.3% | **4 / 5** |
| `non_maize_monocot_leaves` | 12 | Non-Maize | **4 / 12** (33.3% FP) | **4 / 12** | `[-4.40, -1.80, -0.10]` | 73.6% | — |
| `non_maize_other_plants` | 12 | Non-Maize | **4 / 12** (33.3% FP) | **4 / 12** | `[-5.34, -1.96, +0.09]` | 74.7% | — |
| `non_maize_green_clutter` | 9 | Non-Maize | **5 / 9** (55.6% FP) | **4 / 9** | `[-3.05, -0.27, +1.01]` | 71.8% | — |
| `non_maize_general` | 12 | Non-Maize | **0 / 12** (0.0% FP) | 0 / 12 | `[-7.52, -3.12, -2.23]` | 65.8% | — |

### 2.2 Gatekeeper Threshold Sweep (Online Test Set)

| Threshold | Accuracy | Maize TPR (Recall) | Non-Maize FPR |
| :---: | :---: | :---: | :---: |
| **`-1.50` *(deployed)*** | 62.2% | 51.3% | 28.9% |
| `-1.00` | 63.4% | 48.6% | 24.4% |
| `-0.50` | 63.4% | 37.8% | 15.6% |
| `-0.10` | 61.0% | 27.0% | 11.1% |
| `0.00` | 61.0% | 24.3% | 8.9% |
| `+0.05` *(notebook strict)* | 61.0% | 24.3% | 8.9% |
| `+0.50` | 62.2% | 21.6% | 4.4% |

### 2.3 Stage 2 Confusion Matrix (Online Maize, `n = 37`)

| Actual \ Predicted | `Bercak Daun` | `Daun Sehat` | `Hawar Daun` | `Karat Daun` |
| :--- | :---: | :---: | :---: | :---: |
| **`Daun Sehat`** (Healthy, `n=12`) | **11** | 0 | 0 | 1 |
| **`Karat Daun`** (Common Rust, `n=10`) | **9** | 0 | 0 | 1 |
| **`Hawar Daun`** (Northern Blight, `n=10`) | **8** | 0 | 1 | 1 |
| **`Bercak Daun`** (Gray Leaf Spot, `n=5`) | **4** | 0 | 0 | 1 |

*(Note: On `non_maize_monocot_leaves` and `non_maize_other_plants`, 23/24 images were also predicted as `Bercak Daun`.)*

---

## 3. Root-Cause Diagnosis: Cause → Effect Trace

### Chain 1: Stage 1 False Positives (28.9% FPR) & False Negatives (48.65% FNR)
1. **Unnormalized 576-d frozen ImageNet embeddings + RBF OC-SVM (`nu=0.01`, 68 support vectors):**
   - *Cause:* `model1_gatekeeper.tflite` outputs raw, unnormalized `MobileNetV3-Small` features (`576-d`), and `ocsvm_params.json` evaluates an isotropic RBF kernel against only **68** support vectors learned from the 256×256 Drive dataset (`gamma = 0.00708`).
   - *Effect:* Frozen ImageNet features encode generic green foliage/texture rather than maize-specific morphology, while unnormalized 576-d Euclidean distances are sensitive to lighting/framing scale. Real-world maize photos with varied framing/lighting fall far from the 68 support vectors (`-5.03` to `-0.32`), while grass/monocot/other-plant leaves land close enough to score up to `+1.01`.
2. **Synthetic Gaussian Calibration & Loose `-1.5` Production Threshold:**
   - *Cause:* In `maize_model.ipynb` (Cells 11, 18), the OC-SVM threshold was calibrated against synthetic `np.random.normal` vectors rather than real non-maize leaves/clutter. In production (`ocsvm_params.json`), `threshold` was lowered to `-1.5` (well below `0.0` / `0.05`) to stop rejecting real phone photos.
   - *Effect:* Lowering `threshold` to `-1.5` still left **48.65% FNR** on real-world maize while opening the door to **55.6% FPR** on green clutter and **33.3% FPR** on other plants.
3. **Notebook-to-Production Disconnect:**
   - *Cause:* `maize_model.ipynb` (Cells 46–60) later trained an improved two-part detector (`pipeA` with L2-norm + StandardScaler + PCA(0.95) + OC-SVM, plus `pipeB` regularized SVC trained on real negative images) and exported ONNX files (`pipeA.onnx`, `pipeB.onnx`), **but it was never converted to TFLite or wired into `assets/models/` or `PlantInferenceService`**.
   - *Effect:* The mobile app still runs the early single 68-SV OC-SVM.

### Chain 2: Stage 2 Collapse to `Bercak Daun` & Overconfident False Positives
1. **Lab-to-Field Domain Shift & Background Shortcut Learning:**
   - *Cause:* The Drive training dataset (`data/maize dataset`) consists of 256×256 pre-cropped/augmented images (`augmented_Corn_Gray_Spot`, `Corn_Gray_Spot`, etc.). ResNet50 was trained without real-world field background diversity or an OOD/background class.
   - *Effect:* Model 2 learns dataset-specific framing/background shortcuts (`60/60`, `91.2%` confidence on Drive `Bercak Daun`), but on real-world field/online photos with complex backgrounds, shadows, or different zoom levels, **94.6%** of maize photos and **95.8%** of non-maize leaves collapse into `Bercak Daun`.
   - *(Note: We verified via preprocessing ablation that `pytorch_norm` RGB `[0.485, 0.456, 0.406]` / `[0.229, 0.224, 0.225]` IS the correct preprocessing for `model2_classifier.tflite` — `Drive_GLS` scores 92.0% `Bercak Daun` under `pytorch_norm` vs wrong predictions under `[0, 255]` or `[0, 1]`.)*
2. **Closed-Set Softmax Overconfidence (`confidence >= 0.6` gate):**
   - *Cause:* Uncalibrated 4-class softmax forces logits to sum to 1.0 regardless of how far the input is from the training manifold.
   - *Effect:* **12/13** non-maize images accepted by Stage 1 also clear the `60%` confidence threshold (`71.8%–74.7%` mean confidence), resulting in confident wrong diagnoses.

### Chain 3: Preprocessing & Specification Drift
- **Framing skew:** `PlantInferenceService` calls `centerCropToSquare()` (`lib/features/home/plant_image_preprocessor.dart`) before resizing to `224×224`, whereas `maize_model.ipynb` `eval_tf` used `transforms.Resize((224, 224))` directly. On rectangular phone photos, center-cropping discards 25–44% of the frame.
- **Label/README mismatch:** `README.md` documents **5 classes** (including *Fall Armyworm / Pest Damage*), while `model2_classifier.tflite` and `PlantInferenceService` only implement **4 classes**.

---

## 4. Recommended Improvement Plan (Grounded in `docs/improvement_research.md`)

1. **Replace the 68-SV OC-SVM Gatekeeper with a Supervised Hard-Negative Gatekeeper + Outlier Exposure (or L2-Normalized Cosine-kNN):**
   - Train a dedicated binary/multi-class gatekeeper (`Maize Leaf` vs `Other Monocot/Grass`, `Other Plant`, `Green Clutter`, `General/Soil/Hand`) using real field negatives and **Outlier Exposure** (Hendrycks et al., ICLR 2019), OR if keeping an embedding gate, apply **L2 normalization + non-parametric kNN cosine distance** (Sun et al., ICML 2022) fine-tuned with **SupCon/ArcFace** on real maize + hard-negative monocots.
   - Calibrate the gatekeeper threshold on a **real field + near-OOD validation set** targeting **FPR@TPR95** — never on synthetic Gaussian noise.
2. **Fix Stage 2 Field Generalization & OOD Safety:**
   - Incorporate **in-the-wild field maize leaf images** (varied lighting, angles, backgrounds) into Stage 2 training alongside the 256×256 dataset, or add an explicit 5th `Background / Non-Maize` / `Other` class + **Energy-based OOD scoring** ($E(x) = -T \log \sum_k \exp(z_k(x)/T)$, Liu et al., NeurIPS 2020) on Stage 2 logits as a second safety net.
   - Apply **Temperature Scaling** (Guo et al., ICML 2017) on a held-out **field** validation set before applying the `0.60` uncertainty threshold.
3. **Unify Conversion & Preprocessing (`ai-edge-torch` + Metadata):**
   - Export PyTorch models cleanly to `NHWC` `.tflite` via **`ai-edge-torch`** (`litert-torch`) and bake normalization into the exported graph (or TFLite Metadata) to eliminate train-serve skew.
   - Align training/eval crop/resize behavior with `leaf_crop_page.dart` / `centerCropToSquare` and update `README.md` to match the 4 implemented classes (or train & add Fall Armyworm if data is available).
