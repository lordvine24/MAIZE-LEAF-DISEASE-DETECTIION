# ChloroScan Experiment & Generalization Summary (Iterations 1–5)

## 1. Benchmark Audit & Unseen Test Set (`eval_dataset_v2/clean_manifest.json`)
- Visual contact-sheet inspection of `eval_dataset/maize_healthy` revealed that iNaturalist `"Zea mays"` queries returned non-leaf observations (stomata microscope slides, tassels, prop roots, germinating seeds, rotten cobs), depressing healthy maize recall.
- We curated a **100% visually verified, completely unseen 80-image field benchmark** (`eval_dataset_v2/clean_manifest.json`, strictly disjoint from all training splits by MD5 + path):
  - **38 Maize Leaves**: `PlantDoc-Dataset/test` (`Corn Gray leaf spot` 4, `Corn leaf blight` 12, `Corn rust leaf` 10) + 12 visually verified healthy maize leaves (`eval_dataset_v2/maize_healthy_clean/`).
  - **42 Non-Maize Images**: `PlantDoc-Dataset/test` non-maize plant leaves (24 species), visually verified monocots/grasses (8), green lawn (1), and soil/wood/nuts (9).

---

## 2. Iterative Experiment Progression

| Iteration | Architecture & Method | Stage 1 Maize TPR | Stage 1 Non-Maize FPR | Stage 1 Acc | Confident Non-Maize FP | Stage 2 Maize Acc |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Baseline** (`eval_v1`, n=82) | MobileNetV3-Small + 68-SV OC-SVM (`th=-1.5`) → ResNet50 | 51.4% | 28.9% | 62.2% | 26.7% | 16.2% (`Bercak` collapse) |
| **Iter 1 — Exp A** (`eval_v1`) | MobileNetV3-Small Cosine-kNN / Binary (94% Drive-imbalanced) | 64.9%–73.0% | 40.0%–53.3% | 58.5%–62.2% | — | — |
| **Iter 1 — Exp B** (`eval_v1`) | ResNet50 + Uniform/Energy OE + Temp Scaling (`T=0.226`) | 91.9% *(Energy)* | 35.6% *(no Stage 1)* | — | 31.1%–35.6% | **59.5%–62.2%** |
| **Iter 1 — Exp C** (`eval_v1`) | Unified 5-Class EfficientNet-B0 Cosine + SupCon | 56.8% (`Sehat` 0/12) | 40.0% | 58.5% | 17.8% | 43.2% |
| **Iter 2 — Exp A2** (`eval_v1`) | ConvNeXt-Tiny Cosine (`features.0..4` frozen, 1:1 balanced + CutMix) | 75.7% | 28.9% | 73.2% | — | — |
| **Iter 2 — Exp B2** (`eval_v1`) | ConvNeXt-Tiny / ResNet50 + Field-Bg CutMix + Energy OE | — | — | — | 17.8%–22.2% | 51.4%–56.8% |
| **Iter 3 — Final** (`eval_v2`, n=80) | **ConvNeXt-Tiny Cosine Gatekeeper (`th=0.65`) → ResNet50 Energy-OE (`T=0.203`)** | **97.4% (37/38)** | **0.0% (0/42)** | **98.8% (79/80)** | **0.0% (0/42)** | **55.3% (21/38)** |
| **Iter 4 & 5** (`eval_v2`, n=38) | Ablations removing CutMix / using ConvNeXt Stage 2 | — | — | — | — | 44.7%–47.4% (`Daun Sehat` dropped without OE/ResNet50) |

---

## 3. Winning Pipeline Details (`ImprovedPipelineEvaluator`)
- **Stage 1 (`artifacts/final_gatekeeper.pt`, `th=0.65`)**: `ConvNeXt-Tiny` with frozen early blocks (`features.0..4`), L2-normalized Cosine head (`scale=16.0`), 1:1 balanced Maize vs. Hard-Negative Non-Maize (`PlantDoc/train` non-corn + monocots + clutter), Field-Background CutMix on Drive images.
  - On `eval_dataset_v2/clean_manifest.json`: **97.4% TPR**, **0.0% FPR**, **98.8% Accuracy**, **0.0% Confident FP**.
  - On `PlantDoc-Dataset/test` (26 maize vs 60 non-maize): **100.0% TPR**, **0.0% FPR**, **1.0000 AUROC**.
  - On Drive `Bercak Daun` (n=60): **100.0% retention**.
- **Stage 2 (`artifacts/final_stage2.pt`, `T=0.2027`)**: `ResNet50` trained with balanced Drive + `PlantDoc/train` (including 64 real field `Corn Gray leaf spot` images) + Uniform/Energy Outlier Exposure + Temperature Scaling.
  - On `eval_dataset_v2/clean_manifest.json`: **55.3% overall** (`Karat Daun` 80.0%, `Daun Sehat` 66.7%, `Hawar Daun` 33.3%, `Bercak Daun` 25.0%; up from 16.2% baseline).
  - On Drive `Bercak Daun` (n=60): **96.7% accuracy** (58/60).

---

## 4. Next Steps for Mobile Deployment
1. Export `artifacts/final_gatekeeper.pt` and `artifacts/final_stage2.pt` to `NHWC` `.tflite` via **`ai-edge-torch`** (`litert-torch`) with ImageNet normalization baked into the graph.
2. Update `lib/features/home/plant_inference_service.dart` to replace the 68-SV `ocsvm_params.json` loop with direct `final_gatekeeper.tflite` probability (`>= 0.65`) and apply `T = 0.2027` temperature scaling before the `0.60` uncertainty gate.
3. Expand real-world field training data for `Daun Sehat` (healthy maize leaves) and `Bercak Daun` (Gray Leaf Spot) to push Stage 2 field accuracy from ~55% toward 80%+.
