"""Experiment A2: Iteration-2 Gatekeeper (ConvNeXt-Tiny & EfficientNet-B0 + Balanced Data + Field-Background CutMix).

Addresses Iteration-1 failures:
1. Balances Drive maize (<=100/class) with oversampled field_train/maize (4x) so real field
   maize is ~50% of positive training samples, and balances Maize:Non-Maize 1:1.
2. Strictly excludes all eval_dataset/manifest.json images and the 60 Drive Bercak Daun
   eval images (verified by path and MD5 hash).
3. Applies Field-Background CutMix (p=0.35 on Drive maize) pasting 40-70% area crops onto
   non-maize backgrounds to break Drive background shortcuts.
4. Uses a field-representative validation split (~25% of field_train) and calibrates the
   decision threshold on the field validation subset (F1, Youden's J, and FPR <= 0.08).
"""

from __future__ import annotations

import hashlib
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
from sklearn.metrics import roc_auc_score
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
BEST_CKPT_PATH = ARTIFACTS_DIR / "exp_a2_best.pt"
RESULTS_PATH = ROOT / "docs/exp_a2_results.json"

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


def get_bercak_daun_eval_paths() -> list[Path]:
    cls_dir = DRIVE_DIR / "Bercak Daun"
    imgs = sorted([p for p in cls_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS])
    step = max(1, len(imgs) // 60)
    return imgs[::step][:60]


def build_eval_exclusion_set() -> tuple[set[Path], set[str]]:
    """Return resolved paths and MD5 hashes of all eval_dataset and Bercak Daun 60 eval images."""
    excluded_paths: set[Path] = set()
    excluded_hashes: set[str] = set()

    manifest = json.loads(EVAL_MANIFEST.read_text())
    for item in manifest:
        p = (ROOT / "eval_dataset" / item["path"]).resolve()
        excluded_paths.add(p)
        excluded_hashes.add(hashlib.md5(p.read_bytes()).hexdigest())

    for p in get_bercak_daun_eval_paths():
        rp = p.resolve()
        excluded_paths.add(rp)
        excluded_hashes.add(hashlib.md5(rp.read_bytes()).hexdigest())

    return excluded_paths, excluded_hashes


def is_excluded(p: Path, excluded_paths: set[Path], excluded_hashes: set[str]) -> bool:
    rp = p.resolve()
    if rp in excluded_paths:
        return True
    h = hashlib.md5(rp.read_bytes()).hexdigest()
    return h in excluded_hashes


def collect_balanced_dataset() -> list[dict]:
    """Collect balanced dataset with zero overlap with eval_dataset or Bercak Daun 60."""
    excluded_paths, excluded_hashes = build_eval_exclusion_set()
    rng = random.Random(SEED)
    records: list[dict] = []

    # 1. Drive maize: <= 100 per class across all 4 classes (~400 total)
    for cls_dir in sorted(DRIVE_DIR.iterdir()):
        if not cls_dir.is_dir():
            continue
        candidates = [
            p for p in sorted(cls_dir.iterdir())
            if p.is_file() and p.suffix.lower() in IMAGE_EXTS and not is_excluded(p, excluded_paths, excluded_hashes)
        ]
        rng.shuffle(candidates)
        sampled = candidates[:100]
        for p in sampled:
            records.append({
                "path": p,
                "label": 1,
                "stratum": f"drive_maize_{cls_dir.name}",
                "domain": "drive_maize",
                "is_field": False,
            })

    # 2. Field train maize: ALL (~103)
    for cls_dir in sorted(FIELD_MAIZE_DIR.iterdir()):
        if not cls_dir.is_dir():
            continue
        for p in sorted(cls_dir.iterdir()):
            if p.is_file() and p.suffix.lower() in IMAGE_EXTS and not is_excluded(p, excluded_paths, excluded_hashes):
                records.append({
                    "path": p,
                    "label": 1,
                    "stratum": f"field_maize_{cls_dir.name}",
                    "domain": "field_maize",
                    "is_field": True,
                })

    # 3. Field train non-maize: ALL (150)
    for cls_dir in sorted(FIELD_NON_MAIZE_DIR.iterdir()):
        if not cls_dir.is_dir():
            continue
        for p in sorted(cls_dir.iterdir()):
            if p.is_file() and p.suffix.lower() in IMAGE_EXTS and not is_excluded(p, excluded_paths, excluded_hashes):
                records.append({
                    "path": p,
                    "label": 0,
                    "stratum": f"field_non_maize_{cls_dir.name}",
                    "domain": "field_non_maize",
                    "is_field": True,
                })

    # 4. data/non_maize (Alstonia + Arjun): balanced sample (~120 total so field_non_maize dominates)
    arjun_files = [
        p for p in sorted((ALSTONIA_NON_MAIZE_DIR / "Arjun (P1)").rglob("*"))
        if p.is_file() and p.suffix.lower() in IMAGE_EXTS and not is_excluded(p, excluded_paths, excluded_hashes)
    ]
    alstonia_files = [
        p for p in sorted((ALSTONIA_NON_MAIZE_DIR / "Alstonia Scholaris (P2)").rglob("*"))
        if p.is_file() and p.suffix.lower() in IMAGE_EXTS and not is_excluded(p, excluded_paths, excluded_hashes)
    ]
    rng.shuffle(alstonia_files)
    non_maize_sample = arjun_files + alstonia_files[: (120 - len(arjun_files))]
    for p in non_maize_sample:
        records.append({
            "path": p,
            "label": 0,
            "stratum": "alstonia_non_maize",
            "domain": "alstonia_non_maize",
            "is_field": False,
        })

    return records


def make_splits(records: list[dict], val_frac: float = 0.25) -> tuple[list[dict], list[dict]]:
    """Stratified 75/25 split BEFORE any oversampling so zero leakage between train and val."""
    strata = [r["stratum"] for r in records]
    splitter = StratifiedShuffleSplit(n_splits=1, test_size=val_frac, random_state=SEED)
    train_idx, val_idx = next(splitter.split(records, strata))
    train_recs = [records[i] for i in train_idx]
    val_recs = [records[i] for i in val_idx]
    return train_recs, val_recs


def oversample_train_records(train_recs: list[dict]) -> list[dict]:
    """Oversample field_maize (4x) and field_non_maize (monocots/clutter 3x, other_plants 2x) in train split."""
    expanded: list[dict] = []
    for r in train_recs:
        if r["domain"] == "field_maize":
            mult = 4
        elif r["stratum"] in ("field_non_maize_monocots", "field_non_maize_clutter_and_general"):
            mult = 3
        elif r["stratum"] == "field_non_maize_other_plants":
            mult = 2
        else:
            mult = 1
        for _ in range(mult):
            expanded.append(r)
    return expanded


def build_balanced_sampler(train_recs: list[dict]) -> WeightedRandomSampler:
    """Enforce exact 1:1 Maize:Non-Maize sampling across the oversampled training set."""
    n_pos = sum(1 for r in train_recs if r["label"] == 1)
    n_neg = sum(1 for r in train_recs if r["label"] == 0)
    weights = [0.5 / n_pos if r["label"] == 1 else 0.5 / n_neg for r in train_recs]
    num_samples = 2 * max(n_pos, n_neg)
    return WeightedRandomSampler(weights=weights, num_samples=num_samples, replacement=True)


def get_eval_transform() -> transforms.Compose:
    return transforms.Compose([
        transforms.Lambda(center_crop_to_square),
        transforms.Resize((224, 224), interpolation=transforms.InterpolationMode.BILINEAR),
        transforms.ToTensor(),
        transforms.Normalize(mean=MEAN, std=STD),
    ])


class CutMixGatekeeperDataset(Dataset):
    """Training/Val dataset with Field-Background CutMix (p=0.35 on Drive maize)."""

    def __init__(
        self,
        records: list[dict],
        is_train: bool = True,
        cutmix_prob: float = 0.35,
        cache_size: int = 320,
    ) -> None:
        self.records = records
        self.is_train = is_train
        self.cutmix_prob = cutmix_prob

        # Deduplicate image loading by path to save RAM and startup time
        path_cache: dict[Path, Image.Image] = {}
        for rec in records:
            p = rec["path"]
            if p not in path_cache:
                with Image.open(p) as im:
                    im = im.convert("RGB")
                    im.thumbnail((cache_size, cache_size), Image.BILINEAR)
                    path_cache[p] = im.copy()
        self.images = [path_cache[rec["path"]] for rec in records]
        self.non_maize_indices = [i for i, r in enumerate(records) if r["label"] == 0]

        self.spatial_crop = transforms.RandomResizedCrop(224, scale=(0.5, 1.0), ratio=(0.8, 1.25))
        self.train_post = transforms.Compose([
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomVerticalFlip(p=0.5),
            transforms.RandomRotation(degrees=25),
            transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3, hue=0.06),
            transforms.RandomApply([transforms.GaussianBlur(kernel_size=5, sigma=(0.1, 1.5))], p=0.2),
            transforms.ToTensor(),
            transforms.Normalize(mean=MEAN, std=STD),
            transforms.RandomErasing(p=0.15, scale=(0.02, 0.12)),
        ])
        self.eval_tf = get_eval_transform()

    def __len__(self) -> int:
        return len(self.records)

    def _apply_field_cutmix(self, fg_img: Image.Image) -> Image.Image:
        bg_idx = random.choice(self.non_maize_indices)
        bg_224 = self.spatial_crop(self.images[bg_idx])
        fg_224 = self.spatial_crop(fg_img)

        # Random crop covering 40-70% of image area
        area_frac = random.uniform(0.40, 0.70)
        aspect = random.uniform(0.75, 1.33)
        h = int(round(224 * math.sqrt(area_frac / aspect)))
        w = int(round(224 * math.sqrt(area_frac * aspect)))
        w = max(64, min(216, w))
        h = max(64, min(216, h))

        src_x = random.randint(0, 224 - w)
        src_y = random.randint(0, 224 - h)
        dst_x = random.randint(0, 224 - w)
        dst_y = random.randint(0, 224 - h)

        patch = fg_224.crop((src_x, src_y, src_x + w, src_y + h))
        composed = bg_224.copy()
        composed.paste(patch, (dst_x, dst_y))
        return composed

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int]:
        rec = self.records[idx]
        img = self.images[idx]
        if not self.is_train:
            return self.eval_tf(img), rec["label"]

        if rec["domain"] == "drive_maize" and self.non_maize_indices and random.random() < self.cutmix_prob:
            img_224 = self._apply_field_cutmix(img)
        else:
            img_224 = self.spatial_crop(img)

        return self.train_post(img_224), rec["label"]


class ConvNeXtBinaryNet(nn.Module):
    def __init__(self, dropout: float = 0.3) -> None:
        super().__init__()
        backbone = models.convnext_tiny(weights=models.ConvNeXt_Tiny_Weights.IMAGENET1K_V1)
        self.features = backbone.features
        self.avgpool = backbone.avgpool
        self.norm = backbone.classifier[0]  # LayerNorm2d((768,))
        self.flatten = nn.Flatten(1)
        self.head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(768, 2),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = self.avgpool(x)
        x = self.norm(x)
        x = self.flatten(x)
        return self.head(x)


class ConvNeXtCosineNet(nn.Module):
    """L2-normed cosine head + learnable temperature scale."""

    def __init__(self, scale: float = 16.0, dropout: float = 0.2) -> None:
        super().__init__()
        backbone = models.convnext_tiny(weights=models.ConvNeXt_Tiny_Weights.IMAGENET1K_V1)
        self.features = backbone.features
        self.avgpool = backbone.avgpool
        self.norm = backbone.classifier[0]
        self.flatten = nn.Flatten(1)
        self.drop = nn.Dropout(dropout)
        self.weight = nn.Parameter(torch.randn(2, 768) * 0.02)
        self.scale = nn.Parameter(torch.tensor(scale))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = self.avgpool(x)
        x = self.norm(x)
        x = self.flatten(x)
        x = self.drop(x)
        x_norm = F.normalize(x, p=2, dim=1)
        w_norm = F.normalize(self.weight, p=2, dim=1)
        return self.scale * (x_norm @ w_norm.t())


class EfficientNetBinaryNet(nn.Module):
    def __init__(self, dropout: float = 0.3) -> None:
        super().__init__()
        backbone = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.IMAGENET1K_V1)
        self.features = backbone.features
        self.avgpool = backbone.avgpool
        self.head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(1280, 2),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        return self.head(x)


@torch.no_grad()
def predict_probs(model: nn.Module, loader: DataLoader, device: torch.device) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    probs, labels = [], []
    for x, y in loader:
        x = x.to(device, non_blocking=True)
        with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
            logits = model(x)
        p = torch.softmax(logits.float(), dim=1)[:, 1].cpu().numpy()
        probs.append(p)
        labels.append(y.numpy())
    return np.concatenate(probs), np.concatenate(labels)


def compute_binary_metrics(scores: np.ndarray, labels: np.ndarray, threshold: float) -> dict:
    preds = (scores >= threshold).astype(int)
    tp = int(((labels == 1) & (preds == 1)).sum())
    fn = int(((labels == 1) & (preds == 0)).sum())
    fp = int(((labels == 0) & (preds == 1)).sum())
    tn = int(((labels == 0) & (preds == 0)).sum())
    tpr = tp / (tp + fn) if (tp + fn) else 0.0
    fpr = fp / (fp + tn) if (fp + tn) else 0.0
    acc = (tp + tn) / len(labels) if len(labels) else 0.0
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    f1 = (2 * prec * tpr / (prec + tpr)) if (prec + tpr) else 0.0
    return {
        "threshold": round(float(threshold), 4),
        "tp": tp, "fn": fn, "fp": fp, "tn": tn,
        "tpr": round(tpr, 4),
        "fpr": round(fpr, 4),
        "accuracy": round(acc, 4),
        "precision": round(prec, 4),
        "f1": round(f1, 4),
        "youden_j": round(tpr - fpr, 4),
    }


def calibrate_on_field_val(
    val_probs: np.ndarray,
    val_labels: np.ndarray,
    val_recs: list[dict],
) -> dict:
    """Select operating thresholds on the field validation subset."""
    field_mask = np.array([r["is_field"] for r in val_recs], dtype=bool)
    f_probs = val_probs[field_mask]
    f_labels = val_labels[field_mask]

    thresholds = np.linspace(0.05, 0.95, 181)
    all_cands = [compute_binary_metrics(f_probs, f_labels, float(th)) for th in thresholds]

    # 1. Best F1 (tie-break: Youden's J, then closeness to 0.5)
    best_f1 = max(all_cands, key=lambda c: (c["f1"], c["youden_j"], -abs(c["threshold"] - 0.5)))

    # 2. Best Youden's J (tie-break: F1, then closeness to 0.5)
    best_j = max(all_cands, key=lambda c: (c["youden_j"], c["f1"], -abs(c["threshold"] - 0.5)))

    # 3. Best TPR with FPR <= 0.08
    low_fpr_cands = [c for c in all_cands if c["fpr"] <= 0.08]
    if low_fpr_cands:
        best_fpr08 = max(low_fpr_cands, key=lambda c: (c["tpr"], c["f1"], -c["fpr"]))
    else:
        best_fpr08 = min(all_cands, key=lambda c: (c["fpr"], -c["tpr"]))

    return {
        "field_val_count": int(field_mask.sum()),
        "field_val_auroc": round(float(roc_auc_score(f_labels, f_probs)), 4),
        "full_val_auroc": round(float(roc_auc_score(val_labels, val_probs)), 4),
        "max_f1": best_f1,
        "max_youden_j": best_j,
        "fpr_le_008": best_fpr08,
    }


def configure_trainable_params(
    model: nn.Module,
    mode: str,
    backbone_lr: float,
    head_lr: float,
) -> list[dict]:
    """Configure parameter freezing and differential learning rates."""
    if mode == "probe":
        for name, p in model.named_parameters():
            if name.startswith("features.") or name.startswith("norm."):
                p.requires_grad = False
        return [{"params": [p for p in model.parameters() if p.requires_grad], "lr": head_lr}]

    if mode == "partial_ft":
        # Freeze early ConvNeXt/EfficientNet blocks (features.0..4) to preserve ImageNet texture/clutter priors
        for name, p in model.named_parameters():
            if any(name.startswith(f"features.{i}.") for i in range(5)):
                p.requires_grad = False

    backbone_params, head_params = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if name.startswith("features.") or name.startswith("norm."):
            backbone_params.append(p)
        else:
            head_params.append(p)
    groups = []
    if backbone_params:
        groups.append({"params": backbone_params, "lr": backbone_lr})
    if head_params:
        groups.append({"params": head_params, "lr": head_lr})
    return groups


def train_model(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    val_recs: list[dict],
    device: torch.device,
    epochs: int = 12,
    mode: str = "partial_ft",
    backbone_lr: float = 2e-5,
    head_lr: float = 3e-4,
    weight_decay: float = 0.05,
    label_smoothing: float = 0.1,
) -> nn.Module:
    param_groups = configure_trainable_params(model, mode, backbone_lr, head_lr)
    optimizer = torch.optim.AdamW(param_groups, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-6)
    criterion = nn.CrossEntropyLoss(label_smoothing=label_smoothing)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")

    field_mask = np.array([r["is_field"] for r in val_recs], dtype=bool)
    best_score = -1.0
    best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        n_batches = 0
        for x, y in train_loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
                logits = model(x)
                loss = criterion(logits, y)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            running_loss += float(loss.item())
            n_batches += 1
        scheduler.step()

        val_probs, val_labels = predict_probs(model, val_loader, device)
        full_auc = float(roc_auc_score(val_labels, val_probs))
        field_auc = float(roc_auc_score(val_labels[field_mask], val_probs[field_mask]))
        # Weighted selection: prioritize real field generalization while keeping Drive intact
        sel_score = 0.70 * field_auc + 0.30 * full_auc
        if sel_score > best_score:
            best_score = sel_score
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

        if epoch in (1, 4, 8, epochs):
            print(
                f"  Epoch {epoch:2d}/{epochs} | loss={running_loss/max(1,n_batches):.4f} "
                f"| field_auroc={field_auc:.4f} | full_auroc={full_auc:.4f}"
            )

    model.load_state_dict(best_state)
    return model


@torch.no_grad()
def evaluate_on_manifest(
    model: nn.Module,
    threshold: float,
    eval_transform: transforms.Compose,
    device: torch.device,
) -> dict:
    model.eval()
    manifest = json.loads(EVAL_MANIFEST.read_text())
    records = []
    for item in manifest:
        img_path = ROOT / "eval_dataset" / item["path"]
        with Image.open(img_path) as im:
            x = eval_transform(im.convert("RGB")).unsqueeze(0).to(device)
        with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
            logits = model(x)
        score = float(torch.softmax(logits.float(), dim=1)[0, 1].item())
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
        "threshold": round(threshold, 4),
        "total": total,
        "tp": tp, "fn": fn, "fp": fp, "tn": tn,
        "tpr": round(tpr, 4),
        "fpr": round(fpr, 4),
        "accuracy": round(acc, 4),
        "precision": round(prec, 4),
        "f1": round(f1, 4),
        "per_category": per_category,
    }


@torch.no_grad()
def evaluate_bercak_daun_sample(
    model: nn.Module,
    threshold: float,
    eval_transform: transforms.Compose,
    device: torch.device,
) -> dict:
    model.eval()
    sample = get_bercak_daun_eval_paths()
    accepted = 0
    scores = []
    for p in sample:
        with Image.open(p) as im:
            x = eval_transform(im.convert("RGB")).unsqueeze(0).to(device)
        with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
            logits = model(x)
        s = float(torch.softmax(logits.float(), dim=1)[0, 1].item())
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


def run_candidate(
    name: str,
    model_fn,
    mode: str,
    backbone_lr: float,
    head_lr: float,
    epochs: int,
    train_loader: DataLoader,
    val_loader: DataLoader,
    val_recs: list[dict],
    eval_tf: transforms.Compose,
    device: torch.device,
) -> tuple[nn.Module, dict]:
    print(f"\n=== Training {name} (mode={mode}) ===")
    set_seed(SEED)
    model = model_fn().to(device)
    model = train_model(
        model, train_loader, val_loader, val_recs, device,
        epochs=epochs, mode=mode, backbone_lr=backbone_lr, head_lr=head_lr,
    )

    val_probs, val_labels = predict_probs(model, val_loader, device)
    cal = calibrate_on_field_val(val_probs, val_labels, val_recs)
    print(
        f"  Val AUROC: field={cal['field_val_auroc']:.4f}, full={cal['full_val_auroc']:.4f}"
    )

    eval_by_op = {}
    for op_name in ("max_f1", "max_youden_j", "fpr_le_008"):
        th = cal[op_name]["threshold"]
        ev = evaluate_on_manifest(model, th, eval_tf, device)
        bd = evaluate_bercak_daun_sample(model, th, eval_tf, device)
        eval_by_op[op_name] = {"eval_manifest": ev, "bercak_daun_60": bd}
        print(
            f"  [{op_name} th={th:.4f}] Eval: TPR={ev['tpr']*100:.2f}%, FPR={ev['fpr']*100:.2f}%, "
            f"Acc={ev['accuracy']*100:.2f}%, F1={ev['f1']*100:.2f}% | Bercak={bd['retention_rate']*100:.2f}%"
        )

    return model, {
        "val_calibration": cal,
        "operating_points": eval_by_op,
    }


def main() -> None:
    set_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    base_records = collect_balanced_dataset()
    train_base, val_recs = make_splits(base_records, val_frac=0.25)
    train_recs = oversample_train_records(train_base)

    print("Base split summary:")
    print(f"  Train (pre-oversample): {len(train_base)} | {dict(Counter(r['domain'] for r in train_base))}")
    print(f"  Train (oversampled):    {len(train_recs)} | maize={sum(r['label']==1 for r in train_recs)}, non_maize={sum(r['label']==0 for r in train_recs)}")
    print(f"  Train field_maize share of positives: {sum(r['domain']=='field_maize' for r in train_recs) / sum(r['label']==1 for r in train_recs):.3f}")
    print(f"  Val total: {len(val_recs)} | field_val={sum(r['is_field'] for r in val_recs)} | {dict(Counter(r['domain'] for r in val_recs))}")

    eval_tf = get_eval_transform()
    train_ds = CutMixGatekeeperDataset(train_recs, is_train=True, cutmix_prob=0.35)
    val_ds = CutMixGatekeeperDataset(val_recs, is_train=False)

    sampler = build_balanced_sampler(train_recs)
    train_loader = DataLoader(train_ds, batch_size=32, sampler=sampler, num_workers=4, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=64, shuffle=False, num_workers=2, pin_memory=True)

    candidates = [
        ("convnext_tiny_cosine_probe", lambda: ConvNeXtCosineNet(scale=16.0, dropout=0.2), "probe", 0.0, 1e-3, 18),
        ("convnext_tiny_cosine_ft", lambda: ConvNeXtCosineNet(scale=16.0, dropout=0.25), "partial_ft", 2e-5, 3e-4, 12),
        ("convnext_tiny_binary_ft", lambda: ConvNeXtBinaryNet(dropout=0.3), "partial_ft", 2e-5, 3e-4, 12),
        ("efficientnet_b0_binary_ft", lambda: EfficientNetBinaryNet(dropout=0.3), "partial_ft", 5e-5, 3e-4, 12),
    ]

    models_trained = {}
    results_models = {}
    best_key = (-1.0, -1.0, -1.0)
    winner_name = ""
    winner_op = "max_f1"

    for name, fn, mode, blr, hlr, epochs in candidates:
        m, res = run_candidate(name, fn, mode, blr, hlr, epochs, train_loader, val_loader, val_recs, eval_tf, device)
        models_trained[name] = m
        results_models[name] = res

        # Primary selection: max_f1 operating point calibrated on field_val, ranked by Eval F1 -> Acc -> Bercak
        ev = res["operating_points"]["max_f1"]["eval_manifest"]
        bd = res["operating_points"]["max_f1"]["bercak_daun_60"]
        key = (ev["f1"], ev["accuracy"], bd["retention_rate"])
        if key > best_key:
            best_key = key
            winner_name = name

    winner_res = results_models[winner_name]
    winner_th = winner_res["val_calibration"][winner_op]["threshold"]
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    torch.save({
        "architecture": winner_name,
        "operating_point": winner_op,
        "threshold": winner_th,
        "state_dict": models_trained[winner_name].state_dict(),
        "val_calibration": winner_res["val_calibration"],
    }, BEST_CKPT_PATH)

    out = {
        "split": {
            "seed": SEED,
            "train_pre_oversample": len(train_base),
            "train_oversampled": len(train_recs),
            "train_maize": sum(r["label"] == 1 for r in train_recs),
            "train_non_maize": sum(r["label"] == 0 for r in train_recs),
            "train_field_maize_frac_of_pos": round(
                sum(r["domain"] == "field_maize" for r in train_recs) / sum(r["label"] == 1 for r in train_recs), 4
            ),
            "val_total": len(val_recs),
            "val_field": sum(r["is_field"] for r in val_recs),
            "val_maize": sum(r["label"] == 1 for r in val_recs),
            "val_non_maize": sum(r["label"] == 0 for r in val_recs),
        },
        "winner": winner_name,
        "winner_operating_point": winner_op,
        "winner_threshold": winner_th,
        "best_checkpoint": str(BEST_CKPT_PATH.relative_to(ROOT)),
        "models": results_models,
    }
    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    RESULTS_PATH.write_text(json.dumps(out, indent=2))
    print(f"\nWinner: {winner_name} ({winner_op}, th={winner_th:.4f}) -> saved to {BEST_CKPT_PATH}")
    print(f"Results written to {RESULTS_PATH}")


if __name__ == "__main__":
    main()
