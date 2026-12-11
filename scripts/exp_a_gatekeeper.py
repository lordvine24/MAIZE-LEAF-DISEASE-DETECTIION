"""Experiment A: Gatekeeper Improvement (Design A1 Cosine-kNN vs Design A2 Binary + Hard Negatives).

Trains and evaluates both designs on the exact same stratified train/val split
(strictly never training on eval_dataset/), calibrates thresholds on the held-out
validation split targeting FPR@TPR95, saves the best PyTorch checkpoint to
artifacts/exp_a_best.pt, and writes full evaluation results to docs/exp_a_results.json.
"""

from __future__ import annotations

import json
import math
import random
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from sklearn.model_selection import StratifiedShuffleSplit
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from torchvision import models, transforms

ROOT = Path("/home/mmutuma/projects/vine")
DRIVE_DIR = ROOT / "data/maize dataset"
FIELD_MAIZE_DIR = ROOT / "data/field_train/maize"
FIELD_NON_MAIZE_DIR = ROOT / "data/field_train/non_maize"
ALSTONIA_NON_MAIZE_DIR = ROOT / "data/non_maize"
EVAL_MANIFEST = ROOT / "eval_dataset/manifest.json"
ARTIFACTS_DIR = ROOT / "artifacts"
BEST_CKPT_PATH = ARTIFACTS_DIR / "exp_a_best.pt"
RESULTS_PATH = ROOT / "docs/exp_a_results.json"

SEED = 42
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp"}
MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]


def set_seed(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def center_crop_to_square(img: Image.Image) -> Image.Image:
    w, h = img.size
    size = min(w, h)
    left = (w - size) // 2
    top = (h - size) // 2
    return img.crop((left, top, left + size, top + size))


def collect_dataset() -> list[dict]:
    """Collect all training/val images with domain+class stratum labels."""
    records: list[dict] = []

    # 1. Drive maize dataset
    for cls_dir in sorted(DRIVE_DIR.iterdir()):
        if not cls_dir.is_dir():
            continue
        for p in sorted(cls_dir.iterdir()):
            if p.is_file() and p.suffix.lower() in IMAGE_EXTS:
                records.append({
                    "path": p,
                    "label": 1,
                    "stratum": f"drive_maize_{cls_dir.name}",
                    "domain": "drive_maize",
                })

    # 2. Field train maize
    for cls_dir in sorted(FIELD_MAIZE_DIR.iterdir()):
        if not cls_dir.is_dir():
            continue
        for p in sorted(cls_dir.iterdir()):
            if p.is_file() and p.suffix.lower() in IMAGE_EXTS:
                records.append({
                    "path": p,
                    "label": 1,
                    "stratum": f"field_maize_{cls_dir.name}",
                    "domain": "field_maize",
                })

    # 3. Field train non-maize (clutter_and_general, monocots, other_plants)
    for cls_dir in sorted(FIELD_NON_MAIZE_DIR.iterdir()):
        if not cls_dir.is_dir():
            continue
        for p in sorted(cls_dir.iterdir()):
            if p.is_file() and p.suffix.lower() in IMAGE_EXTS:
                records.append({
                    "path": p,
                    "label": 0,
                    "stratum": f"field_non_maize_{cls_dir.name}",
                    "domain": "field_non_maize",
                })

    # 4. Alstonia non-maize
    for p in sorted(ALSTONIA_NON_MAIZE_DIR.rglob("*")):
        if p.is_file() and p.suffix.lower() in IMAGE_EXTS:
            records.append({
                "path": p,
                "label": 0,
                "stratum": "alstonia_non_maize",
                "domain": "alstonia_non_maize",
            })

    return records


def make_splits(records: list[dict], val_frac: float = 0.2) -> tuple[list[dict], list[dict]]:
    strata = [r["stratum"] for r in records]
    splitter = StratifiedShuffleSplit(n_splits=1, test_size=val_frac, random_state=SEED)
    train_idx, val_idx = next(splitter.split(records, strata))
    train_recs = [records[i] for i in train_idx]
    val_recs = [records[i] for i in val_idx]
    return train_recs, val_recs


class GatekeeperDataset(Dataset):
    def __init__(self, records: list[dict], transform: transforms.Compose, cache_size: int = 320) -> None:
        self.records = records
        self.transform = transform
        self.images: list[Image.Image] = []
        for rec in records:
            with Image.open(rec["path"]) as im:
                im = im.convert("RGB")
                im.thumbnail((cache_size, cache_size), Image.BILINEAR)
                self.images.append(im.copy())

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int]:
        x = self.transform(self.images[idx])
        return x, self.records[idx]["label"]


def build_weighted_sampler(train_recs: list[dict]) -> WeightedRandomSampler:
    """Balance Maize vs Non-Maize 50/50, and balance strata within each domain."""
    stratum_counts = Counter(r["stratum"] for r in train_recs)
    # Give field_maize 0.30, drive_maize 0.20 (split equally across its 4 classes),
    # field_non_maize 0.38 (split equally across clutter/monocots/other_plants),
    # alstonia_non_maize 0.12.
    domain_strata = defaultdict(set)
    for r in train_recs:
        domain_strata[r["domain"]].add(r["stratum"])

    domain_target = {
        "field_maize": 0.30,
        "drive_maize": 0.20,
        "field_non_maize": 0.38,
        "alstonia_non_maize": 0.12,
    }
    weights = []
    for r in train_recs:
        d = r["domain"]
        s = r["stratum"]
        n_strata_in_domain = len(domain_strata[d])
        w = (domain_target[d] / n_strata_in_domain) / stratum_counts[s]
        weights.append(w)
    return WeightedRandomSampler(weights=weights, num_samples=len(train_recs), replacement=True)


def get_eval_transform() -> transforms.Compose:
    return transforms.Compose([
        transforms.Lambda(center_crop_to_square),
        transforms.Resize((224, 224), interpolation=transforms.InterpolationMode.BILINEAR),
        transforms.ToTensor(),
        transforms.Normalize(mean=MEAN, std=STD),
    ])


def get_train_transform(strong_domain_rand: bool = False) -> transforms.Compose:
    aug = [
        transforms.RandomResizedCrop(224, scale=(0.45, 1.0), ratio=(0.8, 1.25)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomVerticalFlip(p=0.5),
        transforms.RandomRotation(degrees=25),
        transforms.ColorJitter(brightness=0.35, contrast=0.35, saturation=0.35, hue=0.08),
        transforms.RandomApply([transforms.GaussianBlur(kernel_size=5, sigma=(0.1, 2.0))], p=0.3),
    ]
    if strong_domain_rand:
        aug.append(transforms.RandomApply([transforms.RandomPerspective(distortion_scale=0.25)], p=0.25))
    aug.extend([
        transforms.ToTensor(),
        transforms.Normalize(mean=MEAN, std=STD),
    ])
    if strong_domain_rand:
        aug.append(transforms.RandomErasing(p=0.2, scale=(0.02, 0.15)))
    return transforms.Compose(aug)


class CosineGatekeeperNet(nn.Module):
    """Design A1: MobileNetV3-Small backbone with L2-normalized 576-d embedding + cosine head."""

    def __init__(self, scale: float = 16.0) -> None:
        super().__init__()
        backbone = models.mobilenet_v3_small(weights=models.MobileNet_V3_Small_Weights.IMAGENET1K_V1)
        self.features = backbone.features
        self.avgpool = backbone.avgpool
        self.dropout = nn.Dropout(p=0.2)
        self.weight = nn.Parameter(torch.randn(2, 576) * 0.02)
        self.scale = scale

    def extract_embedding(self, x: torch.Tensor) -> torch.Tensor:
        h = self.features(x)
        h = self.avgpool(h).flatten(1)
        return F.normalize(h, p=2, dim=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        emb = self.extract_embedding(x)
        emb_drop = F.normalize(self.dropout(emb), p=2, dim=1)
        w_norm = F.normalize(self.weight, p=2, dim=1)
        return self.scale * F.linear(emb_drop, w_norm)


class BinaryGatekeeperNet(nn.Module):
    """Design A2: Supervised MobileNetV3-Small binary classifier."""

    def __init__(self) -> None:
        super().__init__()
        backbone = models.mobilenet_v3_small(weights=models.MobileNet_V3_Small_Weights.IMAGENET1K_V1)
        in_features = backbone.classifier[-1].in_features
        backbone.classifier[-1] = nn.Linear(in_features, 2)
        self.backbone = backbone

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone(x)


def calibrate_threshold_at_tpr95(
    scores: np.ndarray, labels: np.ndarray, val_recs: list[dict] | None = None
) -> dict:
    """Find threshold on validation split achieving stratum-balanced TPR >= 0.95 with lowest FPR."""
    pos_mask = labels == 1
    neg_mask = labels == 0
    pos_scores = scores[pos_mask]
    neg_scores = scores[neg_mask]
    if len(pos_scores) == 0 or len(neg_scores) == 0:
        raise ValueError("Need both positive and negative samples for calibration.")

    # Weight positive samples inversely by stratum count so Bercak Daun doesn't dominate TPR95
    if val_recs is not None:
        pos_strata = [r["stratum"] for r, lbl in zip(val_recs, labels) if lbl == 1]
        sc = Counter(pos_strata)
        pos_weights = np.array([1.0 / sc[s] for s in pos_strata], dtype=np.float64)
        pos_weights /= np.sum(pos_weights)
    else:
        pos_weights = np.ones(len(pos_scores), dtype=np.float64) / len(pos_scores)

    best = None
    for th in np.unique(pos_scores):
        tpr = float(np.sum(pos_weights[pos_scores >= th]))
        fpr = float(np.mean(neg_scores >= th))
        if tpr >= 0.95:
            cand = (fpr, -tpr, float(th))
            if best is None or cand < best:
                best = cand

    if best is None:
        th = float(np.min(pos_scores))
        tpr = float(np.sum(pos_weights[pos_scores >= th]))
        fpr = float(np.mean(neg_scores >= th))
    else:
        fpr, neg_tpr, th = best
        tpr = -neg_tpr

    return {"threshold": round(th, 6), "val_tpr": round(tpr, 4), "val_fpr": round(fpr, 4)}


def train_model(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    device: torch.device,
    epochs: int = 25,
    lr: float = 3e-4,
    label_smoothing: float = 0.0,
) -> nn.Module:
    criterion = nn.CrossEntropyLoss(label_smoothing=label_smoothing)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    best_val_loss = float("inf")
    best_state = None

    for epoch in range(1, epochs + 1):
        model.train()
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            logits = model(x)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()
        scheduler.step()

        model.eval()
        val_loss = 0.0
        total = 0
        with torch.no_grad():
            for x, y in val_loader:
                x, y = x.to(device), y.to(device)
                logits = model(x)
                val_loss += criterion(logits, y).item() * x.size(0)
                total += x.size(0)
        val_loss /= max(1, total)
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)
    return model


@torch.no_grad()
def extract_embeddings(
    model: CosineGatekeeperNet, loader: DataLoader, device: torch.device
) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    embs, labels = [], []
    for x, y in loader:
        x = x.to(device)
        e = model.extract_embedding(x).cpu().numpy()
        embs.append(e)
        labels.append(y.numpy())
    return np.concatenate(embs, axis=0), np.concatenate(labels, axis=0)


def knn_cosine_scores(query_embs: np.ndarray, bank_embs: np.ndarray, k: int = 5) -> np.ndarray:
    sims = query_embs @ bank_embs.T  # (N, M)
    if k == 1:
        return np.max(sims, axis=1)
    topk = np.sort(sims, axis=1)[:, -k:]
    return np.mean(topk, axis=1)


@torch.no_grad()
def predict_binary_scores(
    model: BinaryGatekeeperNet, loader: DataLoader, device: torch.device
) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    probs, labels = [], []
    for x, y in loader:
        x = x.to(device)
        logits = model(x)
        p = torch.softmax(logits, dim=1)[:, 1].cpu().numpy()
        probs.append(p)
        labels.append(y.numpy())
    return np.concatenate(probs, axis=0), np.concatenate(labels, axis=0)


def evaluate_on_manifest(
    score_fn,
    threshold: float,
    eval_transform: transforms.Compose,
) -> dict:
    manifest = json.loads(EVAL_MANIFEST.read_text())
    records = []
    for item in manifest:
        img_path = ROOT / "eval_dataset" / item["path"]
        with Image.open(img_path) as im:
            x = eval_transform(im.convert("RGB")).unsqueeze(0)
        score = float(score_fn(x)[0])
        pred_is_maize = score >= threshold
        records.append({
            "category": item["category"],
            "is_maize": bool(item["is_maize"]),
            "score": round(score, 4),
            "pred_is_maize": bool(pred_is_maize),
        })

    tp = sum(1 for r in records if r["is_maize"] and r["pred_is_maize"])
    fn = sum(1 for r in records if r["is_maize"] and not r["pred_is_maize"])
    fp = sum(1 for r in records if not r["is_maize"] and r["pred_is_maize"])
    tn = sum(1 for r in records if not r["is_maize"] and not r["pred_is_maize"])
    total = len(records)

    tpr = tp / (tp + fn) if (tp + fn) else 0.0
    fpr = fp / (fp + tn) if (fp + tn) else 0.0
    acc = (tp + tn) / total if total else 0.0
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    f1 = (2 * prec * tpr / (prec + tpr)) if (prec + tpr) else 0.0

    by_cat = defaultdict(list)
    for r in records:
        by_cat[r["category"]].append(r)

    per_category = {}
    for cat, items in sorted(by_cat.items()):
        is_maize = items[0]["is_maize"]
        accepted = sum(1 for x in items if x["pred_is_maize"])
        correct = sum(1 for x in items if x["pred_is_maize"] == is_maize)
        scores = [x["score"] for x in items]
        per_category[cat] = {
            "count": len(items),
            "is_maize": is_maize,
            "accepted": accepted,
            "accuracy": round(correct / len(items), 4),
            "score_min": round(min(scores), 4),
            "score_median": round(float(np.median(scores)), 4),
            "score_max": round(max(scores), 4),
        }

    return {
        "total": total,
        "tp": tp,
        "fn": fn,
        "fp": fp,
        "tn": tn,
        "tpr": round(tpr, 4),
        "fpr": round(fpr, 4),
        "accuracy": round(acc, 4),
        "precision": round(prec, 4),
        "f1": round(f1, 4),
        "per_category": per_category,
    }


def evaluate_bercak_daun_sample(
    score_fn,
    threshold: float,
    eval_transform: transforms.Compose,
) -> dict:
    cls_dir = DRIVE_DIR / "Bercak Daun"
    imgs = sorted([p for p in cls_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS])
    step = max(1, len(imgs) // 60)
    sample = imgs[::step][:60]

    accepted = 0
    scores = []
    for p in sample:
        with Image.open(p) as im:
            x = eval_transform(im.convert("RGB")).unsqueeze(0)
        s = float(score_fn(x)[0])
        scores.append(s)
        if s >= threshold:
            accepted += 1

    return {
        "sample_size": len(sample),
        "accepted": accepted,
        "retention_rate": round(accepted / len(sample), 4) if sample else 0.0,
        "score_min": round(min(scores), 4),
        "score_median": round(float(np.median(scores)), 4),
        "score_max": round(max(scores), 4),
    }


def main() -> None:
    set_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    records = collect_dataset()
    train_recs, val_recs = make_splits(records, val_frac=0.2)
    print(f"Dataset split: train={len(train_recs)} (maize={sum(r['label']==1 for r in train_recs)}, non_maize={sum(r['label']==0 for r in train_recs)}) | val={len(val_recs)} (maize={sum(r['label']==1 for r in val_recs)}, non_maize={sum(r['label']==0 for r in val_recs)})")

    eval_tf = get_eval_transform()
    sampler = build_weighted_sampler(train_recs)

    val_ds = GatekeeperDataset(val_recs, eval_tf)
    val_loader = DataLoader(val_ds, batch_size=64, shuffle=False, num_workers=0, pin_memory=True)

    # ---------------- DESIGN A1: Cosine-kNN on Fine-Tuned MobileNetV3-Small ----------------
    print("\n--- Training Design A1 (Cosine-kNN MobileNetV3-Small) ---")
    set_seed(SEED)
    train_ds_a1 = GatekeeperDataset(train_recs, get_train_transform(strong_domain_rand=False))
    train_loader_a1 = DataLoader(train_ds_a1, batch_size=32, sampler=sampler, num_workers=0, pin_memory=True)
    train_eval_ds_a1 = GatekeeperDataset([r for r in train_recs if r["label"] == 1], eval_tf)
    train_bank_loader_a1 = DataLoader(train_eval_ds_a1, batch_size=64, shuffle=False, num_workers=0, pin_memory=True)

    model_a1 = CosineGatekeeperNet(scale=16.0).to(device)
    model_a1 = train_model(model_a1, train_loader_a1, val_loader, device, epochs=25, lr=3e-4, label_smoothing=0.05)

    bank_embs, _ = extract_embeddings(model_a1, train_bank_loader_a1, device)
    val_embs, val_labels = extract_embeddings(model_a1, val_loader, device)

    best_k = 5
    best_a1_cal = None
    for k in [1, 3, 5, 10]:
        val_scores_k = knn_cosine_scores(val_embs, bank_embs, k=k)
        cal = calibrate_threshold_at_tpr95(val_scores_k, val_labels, val_recs)
        print(f"  A1 Val k={k:2d}: th={cal['threshold']:.4f}, TPR={cal['val_tpr']*100:.2f}%, FPR={cal['val_fpr']*100:.2f}%")
        if best_a1_cal is None or (cal["val_fpr"], -cal["val_tpr"]) < (best_a1_cal["val_fpr"], -best_a1_cal["val_tpr"]):
            best_a1_cal = cal
            best_k = k

    def score_a1(x_cpu: torch.Tensor) -> np.ndarray:
        model_a1.eval()
        with torch.no_grad():
            emb = model_a1.extract_embedding(x_cpu.to(device)).cpu().numpy()
        return knn_cosine_scores(emb, bank_embs, k=best_k)

    a1_eval = evaluate_on_manifest(score_a1, best_a1_cal["threshold"], eval_tf)
    a1_bercak = evaluate_bercak_daun_sample(score_a1, best_a1_cal["threshold"], eval_tf)
    print(f"A1 Eval: TPR={a1_eval['tpr']*100:.2f}%, FPR={a1_eval['fpr']*100:.2f}%, Acc={a1_eval['accuracy']*100:.2f}%, F1={a1_eval['f1']*100:.2f}% | Bercak Retention={a1_bercak['retention_rate']*100:.2f}%")

    # ---------------- DESIGN A2: Supervised Binary MobileNetV3-Small + Domain Rand ----------------
    print("\n--- Training Design A2 (Supervised Binary MobileNetV3-Small + Label Smoothing + Domain Rand) ---")
    set_seed(SEED)
    train_ds_a2 = GatekeeperDataset(train_recs, get_train_transform(strong_domain_rand=True))
    train_loader_a2 = DataLoader(train_ds_a2, batch_size=32, sampler=sampler, num_workers=0, pin_memory=True)

    model_a2 = BinaryGatekeeperNet().to(device)
    model_a2 = train_model(model_a2, train_loader_a2, val_loader, device, epochs=25, lr=3e-4, label_smoothing=0.1)

    val_probs_a2, val_labels_a2 = predict_binary_scores(model_a2, val_loader, device)
    a2_cal = calibrate_threshold_at_tpr95(val_probs_a2, val_labels_a2, val_recs)
    print(f"  A2 Val: th={a2_cal['threshold']:.4f}, TPR={a2_cal['val_tpr']*100:.2f}%, FPR={a2_cal['val_fpr']*100:.2f}%")

    def score_a2(x_cpu: torch.Tensor) -> np.ndarray:
        model_a2.eval()
        with torch.no_grad():
            logits = model_a2(x_cpu.to(device))
            return torch.softmax(logits, dim=1)[:, 1].cpu().numpy()

    a2_eval = evaluate_on_manifest(score_a2, a2_cal["threshold"], eval_tf)
    a2_bercak = evaluate_bercak_daun_sample(score_a2, a2_cal["threshold"], eval_tf)
    print(f"A2 Eval: TPR={a2_eval['tpr']*100:.2f}%, FPR={a2_eval['fpr']*100:.2f}%, Acc={a2_eval['accuracy']*100:.2f}%, F1={a2_eval['f1']*100:.2f}% | Bercak Retention={a2_bercak['retention_rate']*100:.2f}%")

    # ---------------- Select Winner & Save Artifacts ----------------
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    # Rank by F1 on eval_dataset (tie-break by Accuracy, then Bercak retention)
    a1_key = (a1_eval["f1"], a1_eval["accuracy"], a1_bercak["retention_rate"])
    a2_key = (a2_eval["f1"], a2_eval["accuracy"], a2_bercak["retention_rate"])

    if a1_key >= a2_key:
        winner = "A1_cosine_knn"
        torch.save({
            "design": winner,
            "state_dict": model_a1.state_dict(),
            "k": best_k,
            "threshold": best_a1_cal["threshold"],
            "bank_embeddings": torch.from_numpy(bank_embs),
            "val_calibration": best_a1_cal,
        }, BEST_CKPT_PATH)
    else:
        winner = "A2_binary_classifier"
        torch.save({
            "design": winner,
            "state_dict": model_a2.state_dict(),
            "threshold": a2_cal["threshold"],
            "val_calibration": a2_cal,
        }, BEST_CKPT_PATH)

    results = {
        "split": {
            "seed": SEED,
            "train_total": len(train_recs),
            "train_maize": sum(r["label"] == 1 for r in train_recs),
            "train_non_maize": sum(r["label"] == 0 for r in train_recs),
            "val_total": len(val_recs),
            "val_maize": sum(r["label"] == 1 for r in val_recs),
            "val_non_maize": sum(r["label"] == 0 for r in val_recs),
        },
        "winner": winner,
        "best_checkpoint": str(BEST_CKPT_PATH.relative_to(ROOT)),
        "A1_cosine_knn": {
            "k": best_k,
            "val_calibration": best_a1_cal,
            "eval_manifest": a1_eval,
            "bercak_daun_60": a1_bercak,
        },
        "A2_binary_classifier": {
            "val_calibration": a2_cal,
            "eval_manifest": a2_eval,
            "bercak_daun_60": a2_bercak,
        },
    }
    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    RESULTS_PATH.write_text(json.dumps(results, indent=2))
    print(f"\nWinner: {winner} -> saved to {BEST_CKPT_PATH}")
    print(f"Results written to {RESULTS_PATH}")


if __name__ == "__main__":
    main()
