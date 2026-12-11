# Maize Leaf Disease Detector: Architecture, OOD Detection, Calibration, and Mobile LiteRT Research

This document synthesizes primary-source research and official framework documentation to address false positives, false negatives, calibration, and train-serve skew in a two-stage mobile maize leaf disease pipeline (currently `MobileNetV3-Small 576-d features -> RBF One-Class SVM -> ResNet50 4-class TFLite`).

---

## 1. Why Frozen ImageNet Embeddings + RBF One-Class SVM Struggle & Recommended Alternatives

### 1.1 Root Causes of False Positives and False Negatives

1. **Curse of Dimensionality & Sub-optimal Two-Step Representations**
   - Classical shallow one-class methods like the RBF One-Class SVM (`sklearn.svm.OneClassSVM`, which defaults to `kernel='rbf'` and `gamma='scale'`, i.e., $\gamma = 1 / (n_{\text{features}} \cdot \text{Var}(X))$) suffer from distance concentration and kernel bandwidth fragility in high-dimensional spaces (576-d).
   - Furthermore, Ruff et al. demonstrate that using a feature extractor pre-trained for multi-class classification (such as ImageNet) followed by a separate OC-SVM is inherently sub-optimal because the frozen features are not optimized for one-class normality or task-specific anomaly boundaries.
   - **Sources:**
     - Ruff et al., *"Deep One-Class Classification"*, ICML 2018 ([PMLR v80](https://proceedings.mlr.press/v80/ruff18a.html)).
     - scikit-learn `OneClassSVM` documentation ([scikit-learn.org](https://scikit-learn.org/stable/modules/generated/sklearn.svm.OneClassSVM.html)).

2. **Lab-to-Field Domain Shift & Background Shortcut Learning**
   - Models trained on controlled-background datasets (e.g., PlantVillage) experience severe domain shift when deployed in real fields with varying lighting, soil, shadows, and overlapping foliage.
   - In the landmark PlantVillage study, Mohanty et al. showed that a deep CNN achieving **99.35%** accuracy on held-out lab images dropped to **31.4%** accuracy on real-world/online images collected under diverse field conditions.
   - Frozen ImageNet embeddings capture global texture/lighting statistics alongside plant morphology, causing field lighting changes to trigger false negatives on real maize leaves while visually similar monocots/grasses/weeds trigger false positives.
   - **Source:**
     - Mohanty, Hughes, & Salathé, *"Using Deep Learning for Image-Based Plant Disease Detection"*, *Frontiers in Plant Science*, 2016 ([arXiv:1604.03169](https://arxiv.org/abs/1604.03169)).

3. **Closed-Set Overconfidence**
   - Standard softmax classifiers operate under a closed-set assumption and systematically assign high confidence to out-of-distribution (OOD) inputs (e.g., weeds, non-maize leaves, soil) because softmax normalizes logits over known classes only.
   - **Sources:**
     - Bendale & Boult, *"Towards Open Set Deep Networks"*, CVPR 2016 ([arXiv:1511.06233](https://arxiv.org/abs/1511.06233)).
     - Liu et al., *"Energy-based Out-of-distribution Detection"*, NeurIPS 2020 ([arXiv:2010.03759](https://arxiv.org/abs/2010.03759)).

---

### 1.2 Primary-Source Alternatives (Actionable Options)

| Approach | How It Works | Why It Beats Frozen Features + OC-SVM | Primary Source |
| :--- | :--- | :--- | :--- |
| **1. Explicit Negative Class + Outlier Exposure (OE)** *(Recommended for Gatekeeper)* | Train a supervised classifier with an explicit `"Non-Maize / Background / Other-Plant"` class, or regularize the classifier using an auxiliary dataset of real non-maize/weed/soil outliers (KL-divergence toward uniform on outliers). | Directly shapes the decision boundary against hard negatives (other monocots, weeds, soil, lighting artifacts) rather than relying on unsupervised density estimation in 576-d space. | Hendrycks, Mazeika, & Dietterich, *"Deep Anomaly Detection with Outlier Exposure"*, ICLR 2019 ([arXiv:1812.04606](https://arxiv.org/abs/1812.04606)) |
| **2. L2-Normalized Embeddings + Non-Parametric kNN (Cosine Distance)** *(Recommended if keeping embedding gate)* | L2-normalize penultimate embeddings ($\hat{z} = z / \|z\|_2$) and score OOD via distance to the $k$-th nearest neighbor in the in-distribution training set (cosine similarity). | L2 normalization removes lighting/contrast-induced norm variance. Non-parametric kNN avoids both OC-SVM kernel fragility and the single-Gaussian assumption of Mahalanobis, reducing FPR@TPR95 by **24.77%** over parametric SSD+ on ImageNet-1k. | Sun et al., *"Out-of-Distribution Detection with Deep Nearest Neighbors"*, ICML 2022 ([arXiv:2204.06507](https://arxiv.org/abs/2204.06507)) |
| **3. Fine-Tuned Metric Learning (SupCon / ArcFace)** | Fine-tune MobileNetV3-Small with Supervised Contrastive (SupCon) loss or Additive Angular Margin (ArcFace) on maize vs. hard-negative monocots/weeds. | Pulls same-class embeddings tightly together on the unit hypersphere and enforces an explicit geodesic/angular margin between maize and visually similar grasses/weeds. | Khosla et al., *"Supervised Contrastive Learning"*, NeurIPS 2020 ([arXiv:2004.11362](https://arxiv.org/abs/2004.11362)); Deng et al., *"ArcFace"*, CVPR 2019 ([arXiv:1801.07698](https://arxiv.org/abs/1801.07698)) |
| **4. Energy-Based OOD Scoring** | Compute scalar energy $E(x) = -T \cdot \log \sum_k \exp(z_k(x)/T)$ from pre-softmax logits $z(x)$ of the 4-class classifier; optionally fine-tune with energy margin loss on outliers. | Theoretically aligned with input density rather than softmax posterior ratios; works post-hoc with zero extra parameters on the existing 4-class classifier. | Liu et al., *"Energy-based Out-of-distribution Detection"*, NeurIPS 2020 ([arXiv:2010.03759](https://arxiv.org/abs/2010.03759)) |
| **5. Class-Conditional Mahalanobis Distance** | Fit class-conditional Gaussians (per-class means $\mu_c$ and tied covariance $\Sigma$) on feature layers and score test samples by minimum Mahalanobis distance. | Accounts for feature correlations across dimensions unlike isotropic RBF kernels, though it assumes unimodal Gaussian class clusters. | Lee et al., *"A Simple Unified Framework for Detecting Out-of-Distribution Samples and Adversarial Attacks"*, NeurIPS 2018 ([NeurIPS 2018](https://proceedings.neurips.cc/paper/2018/hash/abdeb6f575ac5c6676b747bca8d09cc2-Abstract.html)) |
| **6. OpenMax (EVT / Weibull Calibration)** | Fit Weibull distributions via Extreme Value Theory to penultimate-layer distances from each class's mean activation vector to redistribute logit mass to an explicit "unknown" class. | Formally bounds open-space risk for open-set inputs, though more complex to export/maintain on mobile than Energy or Cosine-kNN. | Bendale & Boult, *"Towards Open Set Deep Networks"*, CVPR 2016 ([arXiv:1511.06233](https://arxiv.org/abs/1511.06233)) |

---

## 2. Threshold & Confidence Calibration

### 2.1 Post-Hoc Confidence Calibration via Temperature Scaling
- **Why it is needed:** Guo et al. demonstrated that modern deep neural networks (including ResNets) are systematically **overconfident**—architectural factors such as depth, width, weight decay, and Batch Normalization push softmax outputs toward 1.0 even on misclassified inputs.
- **Method:** **Temperature Scaling** is a single-parameter variant of Platt scaling that divides pre-softmax logits $z_i$ by a learned scalar $T > 0$ before softmax:
  $$\hat{q}_i = \max_k \sigma\left(\frac{z_i}{T}\right)_k$$
- **Key properties:**
  - $T$ is optimized by minimizing Negative Log-Likelihood (NLL) on a held-out **in-distribution field validation set** (never the training set).
  - Because $T > 0$ scales all logits uniformly, it **preserves top-1 accuracy and class rankings** while aligning predicted confidence with empirical accuracy.
- **Source:** Guo et al., *"On Calibration of Modern Neural Networks"*, ICML 2017 ([arXiv:1706.04599](https://arxiv.org/abs/1706.04599)).

### 2.2 OOD Threshold Calibration Using Real Negative / Open-Set Validation Data
- **Why synthetic Gaussian noise fails:** Synthetic Gaussian noise lies far off the natural image manifold. Calibrating an OOD threshold against Gaussian noise produces a loose boundary that fails on **near-OOD** agricultural inputs (e.g., sorghum, Johnson grass, weeds, soil, shadowed non-maize foliage).
- **Recommended calibration protocol:**
  1. **Construct a real OOD validation set** containing near-OOD and far-OOD field images (other monocots/grasses, broadleaf weeds, soil, hands, sky, blurred frames).
  2. **Construct a real in-distribution field validation set** spanning target lighting conditions (direct sun, shade, overcast).
  3. **Select the threshold by operating point (FPR@TPR95):** Following standard OOD evaluation practice (Hendrycks et al., ICLR 2019; Liu et al., NeurIPS 2020; Sun et al., ICML 2022), calibrate the gatekeeper/OOD threshold to achieve a target True Positive Rate on real maize leaves (e.g., **95% TPR**, minimizing **FPR@TPR95** on the real OOD validation set) rather than using an arbitrary quantile on synthetic noise or lab-only positives.

---

## 3. Mobile TFLite / LiteRT & Preprocessing Best Practices

### 3.1 NHWC vs. NCHW & PyTorch-to-LiteRT Conversion
- **Layout mismatch:** PyTorch natively executes in `NCHW` (channels-first), whereas LiteRT (formerly TFLite) and mobile CPU/GPU/NPU delegates execute natively in `NHWC` (channels-last).
- **Avoid legacy ONNX bridges:** Legacy `PyTorch -> ONNX -> TFLite` pipelines frequently insert redundant `TRANSPOSE` / `PERMUTE` operators around convolutions, degrading mobile latency.
- **Recommended conversion path:** Use **`ai-edge-torch`** (`litert-torch`), which builds on `torch.export()` and StableHLO/MLIR to lower `NCHW` PyTorch graphs into optimized `NHWC` `.tflite` models. Verify the resulting graph using Google AI Edge **Model Explorer** to confirm there are no unexpected internal `TRANSPOSE` bottlenecks.
- **Source:** Google AI Edge `ai-edge-torch` ([github.com/google-ai-edge/ai-edge-torch](https://github.com/google-ai-edge/ai-edge-torch)).

### 3.2 Exact Preprocessing Alignment (Avoiding Silent Model Degradation)
A common source of catastrophic train-serve skew in two-stage Keras/PyTorch pipelines is mixing framework-specific `preprocess_input` conventions:

| Model / Framework | Expected Input Range | Color Order | Normalization Applied | Primary Source |
| :--- | :--- | :--- | :--- | :--- |
| **Keras `MobileNetV3Small`** *(default `include_preprocessing=True`)* | `[0, 255]` | RGB | `tf.keras.applications.mobilenet_v3.preprocess_input` is a **no-op**; the model rescales `[0, 255]` to `[-1, 1]` internally. *(If `include_preprocessing=False`, expects `[-1, 1]`.)* | [Keras MobileNetV3 Docs](https://keras.io/api/applications/mobilenet/) |
| **PyTorch `MobileNet_V3_Small_Weights.DEFAULT`** | `[0.0, 1.0]` | RGB | ImageNet standardization: `mean=[0.485, 0.456, 0.406]`, `std=[0.229, 0.224, 0.225]`. | [PyTorch `mobilenet_v3_small` Docs](https://pytorch.org/vision/main/models/generated/torchvision.models.mobilenet_v3_small.html) |
| **Keras `ResNet50`** | `[0, 255]` | **BGR** | Converts RGB $\rightarrow$ BGR and subtracts Caffe means `[103.939, 116.779, 123.68]` (no `[0, 1]` scaling). | [TF `resnet50.preprocess_input` Docs](https://www.tensorflow.org/api_docs/python/tf/keras/applications/resnet50/preprocess_input) |
| **PyTorch `ResNet50_Weights.DEFAULT`** | `[0.0, 1.0]` | RGB | ImageNet standardization: `mean=[0.485, 0.456, 0.406]`, `std=[0.229, 0.224, 0.225]`. | [PyTorch `resnet50` Docs](https://pytorch.org/vision/main/models/generated/torchvision.models.resnet50.html) |

### 3.3 Preventing Train-Serve Skew on Mobile
1. **Bake preprocessing into the model or embed TFLite Metadata:** Include normalization layers inside the exported model graph (or pack mean/stddev parameters into **TFLite Model Metadata**) so the mobile client does not hardcode magic constants separately from training.
2. **Drive client-side ops from metadata:** On Android, configure `ImageProcessor` (`ResizeOp`, `Rot90Op`, `NormalizeOp`) to match the exact resize interpolation (e.g., bilinear vs. nearest-neighbor), channel order, and `(input - mean) / stddev` values used during training.
- **Sources:**
  - TFLite Support Library `ImageProcessor` & `NormalizeOp` ([tensorflow.org/lite](https://www.tensorflow.org/lite/inference_with_metadata/lite_support)).
