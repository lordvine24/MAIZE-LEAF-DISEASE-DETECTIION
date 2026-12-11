"""Evaluate the exact deployed ChloroScan TFLite + OC-SVM pipeline on curated online and Drive datasets."""

import json
import math
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from ai_edge_litert.interpreter import Interpreter
from PIL import Image

ROOT = Path("/home/mmutuma/projects/vine")
GATEKEEPER_PATH = ROOT / "assets/models/model1_gatekeeper.tflite"
CLASSIFIER_PATH = ROOT / "assets/models/model2_classifier.tflite"
SVM_PARAMS_PATH = ROOT / "assets/models/ocsvm_params.json"
EVAL_MANIFEST = ROOT / "eval_dataset/manifest.json"
DRIVE_DATA_DIR = ROOT / "data/maize dataset"

CLASS_NAMES = ["Bercak Daun", "Daun Sehat", "Hawar Daun", "Karat Daun"]
ENGLISH_NAMES = [
    "Gray Leaf Spot",
    "Healthy Leaf",
    "Northern Corn Leaf Blight",
    "Maize Rust",
]
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def center_crop_to_square(img: Image.Image) -> Image.Image:
    w, h = img.size
    size = min(w, h)
    left = (w - size) // 2
    top = (h - size) // 2
    return img.crop((left, top, left + size, top + size))


def preprocess(img_path: Path) -> np.ndarray:
    with Image.open(img_path) as im:
        im = im.convert("RGB")
        cropped = center_crop_to_square(im)
        resized = cropped.resize((224, 224), Image.BILINEAR)
        arr = np.asarray(resized, dtype=np.float32) / 255.0
        arr = (arr - MEAN) / STD
        return np.expand_dims(arr, axis=0).astype(np.float32)


def softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits)
    exp = np.exp(shifted)
    return exp / np.sum(exp)


class PipelineEvaluator:
    def __init__(self) -> None:
        self.svm = json.loads(SVM_PARAMS_PATH.read_text())
        self.sv = np.array(self.svm["support_vectors"], dtype=np.float64)
        self.dual_coef = np.array(self.svm["dual_coef"][0], dtype=np.float64)
        self.gamma = float(self.svm["gamma"])
        self.intercept = float(self.svm["intercept"][0])
        self.threshold = float(self.svm["threshold"])

        self.gatekeeper = Interpreter(model_path=str(GATEKEEPER_PATH))
        self.gatekeeper.allocate_tensors()
        self.gk_in = self.gatekeeper.get_input_details()[0]["index"]
        self.gk_out = self.gatekeeper.get_output_details()[0]["index"]

        self.classifier = Interpreter(model_path=str(CLASSIFIER_PATH))
        self.classifier.allocate_tensors()
        self.cl_in = self.classifier.get_input_details()[0]["index"]
        self.cl_out = self.classifier.get_output_details()[0]["index"]

    def decision_score(self, features: np.ndarray) -> float:
        diffs = self.sv - features.astype(np.float64)
        sq_dists = np.sum(diffs * diffs, axis=1)
        return float(self.intercept + np.sum(self.dual_coef * np.exp(-self.gamma * sq_dists)))

    def predict_one(self, img_path: Path) -> dict:
        x = preprocess(img_path)

        self.gatekeeper.set_tensor(self.gk_in, x)
        self.gatekeeper.invoke()
        features = self.gatekeeper.get_tensor(self.gk_out)[0]
        maize_score = self.decision_score(features)
        pred_is_maize = maize_score >= self.threshold

        self.classifier.set_tensor(self.cl_in, x)
        self.classifier.invoke()
        logits = self.classifier.get_tensor(self.cl_out)[0]
        probs = softmax(logits)
        pred_idx = int(np.argmax(probs))
        confidence = float(probs[pred_idx])

        return {
            "maize_score": round(maize_score, 4),
            "feature_l2_norm": round(float(np.linalg.norm(features)), 4),
            "pred_is_maize": bool(pred_is_maize),
            "pred_class": CLASS_NAMES[pred_idx],
            "pred_english": ENGLISH_NAMES[pred_idx],
            "confidence": round(confidence, 4),
            "is_uncertain": bool(confidence < 0.6),
            "probs": {CLASS_NAMES[i]: round(float(probs[i]), 4) for i in range(4)},
            "logits": [round(float(v), 4) for v in logits],
        }


class ImprovedPipelineEvaluator:
    """Evaluates the Iteration-3 winning pipeline (ConvNeXt-Tiny Cosine Gatekeeper + ResNet50 Energy-OE Stage 2)."""

    def __init__(self, gatekeeper_threshold: float = 0.65) -> None:
        import torch
        import torch.nn as nn
        import torch.nn.functional as F
        from torchvision import models, transforms
        from scripts.train_final_gatekeeper import ConvNeXtCosineNet

        self.torch = torch
        self.F = F
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.threshold = gatekeeper_threshold
        self.tf = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ])

        gk_ckpt = torch.load(ROOT / "artifacts/final_gatekeeper.pt", map_location=self.device, weights_only=False)
        self.gk = ConvNeXtCosineNet().to(self.device)
        self.gk.load_state_dict(gk_ckpt["state_dict"])
        self.gk.eval()

        s2_ckpt = torch.load(ROOT / "artifacts/final_stage2.pt", map_location=self.device, weights_only=False)
        self.s2 = models.resnet50(weights=None)
        self.s2.fc = nn.Sequential(nn.Dropout(0.3), nn.Linear(self.s2.fc.in_features, 4))
        self.s2.load_state_dict(s2_ckpt["model_state_dict"])
        self.s2 = self.s2.to(self.device).eval()
        self.temperature = float(s2_ckpt["temperature"])

    def predict_one(self, img_path: Path) -> dict:
        with Image.open(img_path) as im:
            x = self.tf(im.convert("RGB")).unsqueeze(0).to(self.device)
        with self.torch.no_grad():
            p_maize = float(self.F.softmax(self.gk(x), dim=1)[0][1])
            pred_is_maize = p_maize >= self.threshold
            logits = self.s2(x)[0]
            probs = self.F.softmax(logits / self.temperature, dim=0)
            pred_idx = int(self.torch.argmax(probs))
            confidence = float(probs[pred_idx])
        return {
            "maize_score": round(p_maize, 4),
            "pred_is_maize": bool(pred_is_maize),
            "pred_class": CLASS_NAMES[pred_idx],
            "pred_english": ENGLISH_NAMES[pred_idx],
            "confidence": round(confidence, 4),
            "is_uncertain": bool(confidence < 0.6),
            "probs": {CLASS_NAMES[i]: round(float(probs[i]), 4) for i in range(4)},
        }


def summarize_results(records: list[dict], title: str) -> dict:
    tp = sum(1 for r in records if r["is_maize"] and r["pred_is_maize"])
    fn = sum(1 for r in records if r["is_maize"] and not r["pred_is_maize"])
    fp = sum(1 for r in records if not r["is_maize"] and r["pred_is_maize"])
    tn = sum(1 for r in records if not r["is_maize"] and not r["pred_is_maize"])
    total = len(records)
    acc = (tp + tn) / total if total else 0.0
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) else 0.0
    fpr = fp / (fp + tn) if (fp + tn) else 0.0
    fnr = fn / (fn + tp) if (fn + tp) else 0.0

    # Threshold sweep
    maize_scores = [r["maize_score"] for r in records if r["is_maize"]]
    non_maize_scores = [r["maize_score"] for r in records if not r["is_maize"]]
    sweep = []
    for th in [-1.5, -1.0, -0.5, -0.1, 0.0, 0.05, 0.2, 0.5]:
        s_tp = sum(1 for s in maize_scores if s >= th)
        s_fp = sum(1 for s in non_maize_scores if s >= th)
        s_acc = (s_tp + (len(non_maize_scores) - s_fp)) / total if total else 0.0
        s_tpr = s_tp / len(maize_scores) if maize_scores else 0.0
        s_fpr = s_fp / len(non_maize_scores) if non_maize_scores else 0.0
        sweep.append({"threshold": th, "acc": round(s_acc, 4), "tpr": round(s_tpr, 4), "fpr": round(s_fpr, 4)})

    # By category
    by_cat = defaultdict(list)
    for r in records:
        by_cat[r["category"]].append(r)

    cat_summary = {}
    for cat, items in sorted(by_cat.items()):
        scores = [x["maize_score"] for x in items]
        accepted = sum(1 for x in items if x["pred_is_maize"])
        confident = sum(1 for x in items if x["pred_is_maize"] and not x["is_uncertain"])
        expected = items[0]["expected_disease"]
        cls_correct_all = sum(1 for x in items if expected and x["pred_class"] == expected)
        cls_correct_passed = sum(1 for x in items if expected and x["pred_is_maize"] and x["pred_class"] == expected)
        cat_summary[cat] = {
            "count": len(items),
            "is_maize": items[0]["is_maize"],
            "accepted_by_gatekeeper": accepted,
            "accepted_and_confident": confident,
            "score_min": round(min(scores), 4),
            "score_median": round(float(np.median(scores)), 4),
            "score_max": round(max(scores), 4),
            "mean_confidence": round(float(np.mean([x["confidence"] for x in items])), 4),
            "stage2_correct_all": cls_correct_all if expected else None,
            "stage2_correct_passed": cls_correct_passed if expected else None,
            "pred_distribution": dict(Counter(x["pred_class"] for x in items)),
        }

    # Stage 2 confusion matrix on maize items
    maize_items = [r for r in records if r["is_maize"] and r["expected_disease"]]
    cm = defaultdict(lambda: defaultdict(int))
    for r in maize_items:
        cm[r["expected_disease"]][r["pred_class"]] += 1

    print(f"\n================ {title} ================")
    print(f"Total: {total} | Maize: {tp+fn} | Non-Maize: {fp+tn}")
    print(f"Stage 1 (th={-1.5}): TP={tp}, FN={fn}, FP={fp}, TN={tn}")
    print(f"  Acc={acc*100:.2f}% | Prec={prec*100:.2f}% | Rec={rec*100:.2f}% | F1={f1*100:.2f}% | FPR={fpr*100:.2f}% | FNR={fnr*100:.2f}%")
    if maize_scores and non_maize_scores:
        print(f"  Maize scores    : min={min(maize_scores):.3f}, median={np.median(maize_scores):.3f}, max={max(maize_scores):.3f}")
        print(f"  Non-maize scores: min={min(non_maize_scores):.3f}, median={np.median(non_maize_scores):.3f}, max={max(non_maize_scores):.3f}")
        print("  Threshold sweep :")
        for s in sweep:
            print(f"    th={s['threshold']:>5}: Acc={s['acc']*100:5.1f}% | TPR={s['tpr']*100:5.1f}% | FPR={s['fpr']*100:5.1f}%")
    print("  By category:")
    for cat, cs in cat_summary.items():
        extra = ""
        if cs["stage2_correct_all"] is not None:
            extra = f" | Stage2_acc_all={cs['stage2_correct_all']}/{cs['count']}"
        print(f"    {cat:<26} n={cs['count']:2d} | accepted={cs['accepted_by_gatekeeper']:2d} | conf>=0.6={cs['accepted_and_confident']:2d} | scores=[{cs['score_min']:.2f}, {cs['score_median']:.2f}, {cs['score_max']:.2f}] | mean_conf={cs['mean_confidence']*100:4.1f}%{extra}")

    return {
        "total": total,
        "tp": tp,
        "fn": fn,
        "fp": fp,
        "tn": tn,
        "accuracy": round(acc, 4),
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1": round(f1, 4),
        "fpr": round(fpr, 4),
        "fnr": round(fnr, 4),
        "threshold_sweep": sweep,
        "by_category": cat_summary,
        "stage2_confusion": {k: dict(v) for k, v in cm.items()},
    }


def main() -> None:
    evaluator = PipelineEvaluator()

    # 1. Evaluate curated online dataset
    manifest = json.loads(EVAL_MANIFEST.read_text())
    online_records = []
    for item in manifest:
        res = evaluator.predict_one(ROOT / "eval_dataset" / item["path"])
        online_records.append({**item, **res})
    online_summary = summarize_results(online_records, "CURATED ONLINE TEST SET")

    # 2. Evaluate sample of Drive dataset (if present)
    drive_records = []
    if DRIVE_DATA_DIR.exists():
        for cls_dir in sorted(DRIVE_DATA_DIR.iterdir()):
            if not cls_dir.is_dir() or cls_dir.name not in CLASS_NAMES:
                continue
            imgs = sorted([p for p in cls_dir.iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png")])
            # Sample up to 60 images evenly spaced
            step = max(1, len(imgs) // 60)
            sample = imgs[::step][:60]
            for p in sample:
                try:
                    res = evaluator.predict_one(p)
                    drive_records.append({
                        "category": f"drive_{cls_dir.name}",
                        "is_maize": True,
                        "expected_disease": cls_dir.name,
                        "path": str(p.relative_to(ROOT)),
                        **res,
                    })
                except Exception:
                    continue
    drive_summary = summarize_results(drive_records, "DRIVE DATASET SAMPLE") if drive_records else {}

    out = {
        "online_summary": online_summary,
        "online_records": online_records,
        "drive_summary": drive_summary,
        "drive_records": drive_records,
    }
    out_path = ROOT / "docs/eval_results.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2))
    print(f"\nSaved full evaluation results to {out_path}")


if __name__ == "__main__":
    main()
