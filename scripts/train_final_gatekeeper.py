"""Final Stage 1 Maize-vs-Non-Maize Gatekeeper (Iteration 3).

Combines Drive maize, PlantDoc-Dataset/train (maize + 15/class non-maize),
field_train (maize diseases excluding Daun Sehat + field non-maize), and
data/non_maize, with strict zero-leakage exclusion of:
- data/PlantDoc-Dataset/test/
- eval_dataset/
- eval_dataset_v2/
- 60 Drive Bercak Daun eval images (verified by resolved path + MD5 hash).

Trains ConvNeXt-Tiny (IMAGENET1K_V1) with Cosine head (scale=16.0),
features.0..4 frozen, differential LR (backbone=2e-5, head=3e-4),
weight_decay=0.05, label_smoothing=0.1, 1:1 WeightedRandomSampler, and
Field-Background CutMix (p=0.35 on Drive maize).

Calibrates thresholds on the field validation subset (PlantDoc + field_train val)
targeting FPR <= 0.08 and max_f1, and evaluates on:
1. data/PlantDoc-Dataset/test/ (26 maize vs 60 sampled non-maize)
2. eval_dataset/manifest.json (82 images)
3. 60 Drive Bercak Daun eval images.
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
PLANTDOC_TRAIN_DIR = ROOT / "data/PlantDoc-Dataset/train"
PLANTDOC_TEST_DIR = ROOT / "data/PlantDoc-Dataset/test"
FIELD_MAIZE_DIR = ROOT / "data/field_train/maize"
FIELD_NON_MAIZE_DIR = ROOT / "data/field_train/non_maize"
LAB_NON_MAIZE_DIR = ROOT / "data/non_maize"
EVAL_DIR = ROOT / "eval_dataset"
EVAL_V2_DIR = ROOT / "eval_dataset_v2"
EVAL_MANIFEST = EVAL_DIR / "manifest.json"

ARTIFACTS_DIR = ROOT / "artifacts"
CKPT_PATH = ARTIFACTS_DIR / "final_gatekeeper.pt"
RESULTS_PATH = ROOT / "docs/final_gatekeeper_results.json"

SEED = 42
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp"}
MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]

PLANTDOC_CORN_CLASSES = {
    "Corn Gray leaf spot",
    "Corn leaf blight",
    "Corn rust leaf",
}
FIELD_MAIZE_CLASSES = ("Karat Daun", "Hawar Daun", "Bercak Daun")
FIELD_NON_MAIZE_CLASSES = ("monocots", "other_plants", "clutter_and_general")


def set_seed(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def md5_file(path: Path) -> str:
    return hashlib.md5(path.read_bytes()).hexdigest()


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
    """Return resolved paths and MD5 hashes of all held-out eval images."""
    excluded_paths: set[Path] = set()
    excluded_hashes: set[str] = set()

    def _add(p: Path) -> None:
        rp = p.resolve()
        if rp not in excluded_paths:
            excluded_paths.add(rp)
            excluded_hashes.add(md5_file(rp))

    # 1. PlantDoc-Dataset/test/
    for p in sorted(PLANTDOC_TEST_DIR.rglob("*")):
        if p.is_file() and p.suffix.lower() in IMAGE_EXTS:
            _add(p)

    # 2. eval_dataset/ (all images + manifest paths)
    if EVAL_DIR.exists():
        for p in sorted(EVAL_DIR.rglob("*")):
            if p.is_file() and p.suffix.lower() in IMAGE_EXTS:
                _add(p)
        if EVAL_MANIFEST.exists():
            for item in json.loads(EVAL_MANIFEST.read_text()):
                p = EVAL_DIR / item["path"]
                if p.exists():
                    _add(p)

    # 3. eval_dataset_v2/ (all images)
    if EVAL_V2_DIR.exists():
        for p in sorted(EVAL_V2_DIR.rglob("*")):
            if p.is_file() and p.suffix.lower() in IMAGE_EXTS:
                _add(p)

    # 4. 60 Drive Bercak Daun eval images
    for p in get_bercak_daun_eval_paths():
        _add(p)

    return excluded_paths, excluded_hashes


def is_excluded(p: Path, excluded_paths: set[Path], excluded_hashes: set[str]) -> bool:
    rp = p.resolve()
    if rp in excluded_paths:
        return True
    return md5_file(rp) in excluded_hashes


def collect_dataset(
    excluded_paths: set[Path],
    excluded_hashes: set[str],
) -> list[dict]:
    """Collect training+val dataset with strict zero-leakage."""
    rng = random.Random(SEED)
    records: list[dict] = []

    def _add_record(path: Path, label: int, stratum: str, domain: str, is_field: bool) -> None:
        records.append({
            "path": path.resolve(),
            "md5": md5_file(path.resolve()),
            "label": label,
            "stratum": stratum,
            "domain": domain,
            "is_field": is_field,
        })

    # --- POSITIVES (Maize) ---
    # 1. Drive maize: up to 100/class across all 4 classes
    for cls_name in ("Bercak Daun", "Daun Sehat", "Hawar Daun", "Karat Daun"):
        cls_dir = DRIVE_DIR / cls_name
        candidates = [
            p for p in sorted(cls_dir.iterdir())
            if p.is_file() and p.suffix.lower() in IMAGE_EXTS and not is_excluded(p, excluded_paths, excluded_hashes)
        ]
        rng.shuffle(candidates)
        for p in candidates[:100]:
            _add_record(p, 1, f"drive_maize_{cls_name}", "drive_maize", is_field=False)

    # 2. PlantDoc-Dataset/train maize: ALL images
    for cls_name in sorted(PLANTDOC_CORN_CLASSES):
        cls_dir = PLANTDOC_TRAIN_DIR / cls_name
        for p in sorted(cls_dir.iterdir()):
            if p.is_file() and p.suffix.lower() in IMAGE_EXTS and not is_excluded(p, excluded_paths, excluded_hashes):
                _add_record(p, 1, f"plantdoc_maize_{cls_name}", "plantdoc_maize", is_field=True)

    # 3. field_train/maize/{Karat Daun, Hawar Daun, Bercak Daun}: ALL images (skip Daun Sehat)
    for cls_name in FIELD_MAIZE_CLASSES:
        cls_dir = FIELD_MAIZE_DIR / cls_name
        for p in sorted(cls_dir.iterdir()):
            if p.is_file() and p.suffix.lower() in IMAGE_EXTS and not is_excluded(p, excluded_paths, excluded_hashes):
                _add_record(p, 1, f"field_maize_{cls_name}", "field_maize", is_field=True)

    # --- NEGATIVES (Non-Maize) ---
    # 4. PlantDoc-Dataset/train non-corn classes: up to 15/class
    for cls_dir in sorted(PLANTDOC_TRAIN_DIR.iterdir()):
        if not cls_dir.is_dir() or cls_dir.name in PLANTDOC_CORN_CLASSES:
            continue
        candidates = [
            p for p in sorted(cls_dir.iterdir())
            if p.is_file() and p.suffix.lower() in IMAGE_EXTS and not is_excluded(p, excluded_paths, excluded_hashes)
        ]
        rng.shuffle(candidates)
        for p in candidates[:15]:
            _add_record(p, 0, f"plantdoc_non_maize_{cls_dir.name}", "plantdoc_non_maize", is_field=True)

    # 5. field_train/non_maize/{monocots, other_plants, clutter_and_general}: ALL
    for cls_name in FIELD_NON_MAIZE_CLASSES:
        cls_dir = FIELD_NON_MAIZE_DIR / cls_name
        for p in sorted(cls_dir.iterdir()):
            if p.is_file() and p.suffix.lower() in IMAGE_EXTS and not is_excluded(p, excluded_paths, excluded_hashes):
                _add_record(p, 0, f"field_non_maize_{cls_name}", "field_non_maize", is_field=True)

    # 6. data/non_maize/: up to 150 images (sampled evenly across subdirectories)
    sub_dirs = [d for d in sorted(LAB_NON_MAIZE_DIR.iterdir()) if d.is_dir()]
    per_dir_quota = 150 // len(sub_dirs)
    remainder = 150 % len(sub_dirs)
    for idx, cls_dir in enumerate(sub_dirs):
        quota = per_dir_quota + (1 if idx < remainder else 0)
        candidates = [
            p for p in sorted(cls_dir.rglob("*"))
            if p.is_file() and p.suffix.lower() in IMAGE_EXTS and not is_excluded(p, excluded_paths, excluded_hashes)
        ]
        rng.shuffle(candidates)
        for p in candidates[:quota]:
            _add_record(p, 0, f"lab_non_maize_{cls_dir.name}", "lab_non_maize", is_field=False)

    return records


def make_splits(records: list[dict], val_frac: float = 0.20) -> tuple[list[dict], list[dict]]:
    """Stratified 80/20 split BEFORE any oversampling."""
    strata = [r["stratum"] for r in records]
    # Note: PlantDoc 'Tomato two spotted spider mites leaf' has only 2 images (still >= 2, works for 80/20)
    splitter = StratifiedShuffleSplit(n_splits=1, test_size=val_frac, random_state=SEED)
    train_idx, val_idx = next(splitter.split(records, strata))
    train_recs = [records[i] for i in train_idx]
    val_recs = [records[i] for i in val_idx]
    return train_recs, val_recs


def verify_zero_leakage(
    train_recs: list[dict],
    val_recs: list[dict],
    excluded_paths: set[Path],
    excluded_hashes: set[str],
) -> None:
    train_paths = {r["path"] for r in train_recs}
    val_paths = {r["path"] for r in val_recs}
    train_hashes = {r["md5"] for r in train_recs}
    val_hashes = {r["md5"] for r in val_recs}

    assert not (train_paths & val_paths), "Leakage: path overlap between train and val!"
    assert not (train_hashes & val_hashes), "Leakage: MD5 overlap between train and val!"
    assert not ((train_paths | val_paths) & excluded_paths), "Leakage: path overlap with excluded eval sets!"
    assert not ((train_hashes | val_hashes) & excluded_hashes), "Leakage: MD5 overlap with excluded eval sets!"


def oversample_train_records(train_recs: list[dict]) -> list[dict]:
    """Oversample field_non_maize monocots and clutter_and_general 2x in train split."""
    expanded: list[dict] = []
    for r in train_recs:
        mult = 2 if r["stratum"] in ("field_non_maize_monocots", "field_non_maize_clutter_and_general") else 1
        for _ in range(mult):
            expanded.append(r)
    return expanded


def build_balanced_sampler(train_recs: list[dict]) -> WeightedRandomSampler:
    """Enforce exact 1:1 Maize:Non-Maize sampling."""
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


class ConvNeXtCosineNet(nn.Module):
    """ConvNeXt-Tiny backbone with L2-normed cosine head and learnable scale."""

    def __init__(self, scale: float = 16.0, dropout: float = 0.25) -> None:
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


def configure_trainable_params(
    model: nn.Module,
    backbone_lr: float = 2e-5,
    head_lr: float = 3e-4,
) -> list[dict]:
    """Freeze features.0..4 and set differential LR for remaining backbone vs head."""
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

    return [
        {"params": backbone_params, "lr": backbone_lr},
        {"params": head_params, "lr": head_lr},
    ]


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


@torch.no_grad()
def score_image_paths(
    model: nn.Module,
    paths: list[Path],
    eval_tf: transforms.Compose,
    device: torch.device,
) -> np.ndarray:
    model.eval()
    scores = []
    for p in paths:
        with Image.open(p) as im:
            x = eval_tf(im.convert("RGB")).unsqueeze(0).to(device)
        with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
            logits = model(x)
        scores.append(float(torch.softmax(logits.float(), dim=1)[0, 1].item()))
    return np.array(scores, dtype=float)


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
        "total": int(len(labels)),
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
    """Calibrate decision thresholds on the field validation subset (PlantDoc + field_train)."""
    field_mask = np.array([r["is_field"] for r in val_recs], dtype=bool)
    f_probs = val_probs[field_mask]
    f_labels = val_labels[field_mask]

    thresholds = np.linspace(0.05, 0.95, 181)
    all_cands = [compute_binary_metrics(f_probs, f_labels, float(th)) for th in thresholds]

    best_f1 = max(all_cands, key=lambda c: (c["f1"], c["youden_j"], -abs(c["threshold"] - 0.5)))
    low_fpr_cands = [c for c in all_cands if c["fpr"] <= 0.08]
    if low_fpr_cands:
        best_fpr08 = max(low_fpr_cands, key=lambda c: (c["tpr"], c["f1"], -c["fpr"]))
    else:
        best_fpr08 = min(all_cands, key=lambda c: (c["fpr"], -c["tpr"]))

    return {
        "field_val_count": int(field_mask.sum()),
        "field_val_maize": int((f_labels == 1).sum()),
        "field_val_non_maize": int((f_labels == 0).sum()),
        "field_val_auroc": round(float(roc_auc_score(f_labels, f_probs)), 4),
        "full_val_auroc": round(float(roc_auc_score(val_labels, val_probs)), 4),
        "fpr_le_008": best_fpr08,
        "max_f1": best_f1,
    }


def train_model(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    val_recs: list[dict],
    device: torch.device,
    epochs: int = 15,
) -> tuple[nn.Module, list[dict]]:
    param_groups = configure_trainable_params(model, backbone_lr=2e-5, head_lr=3e-4)
    optimizer = torch.optim.AdamW(param_groups, weight_decay=0.05)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-6)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")

    field_mask = np.array([r["is_field"] for r in val_recs], dtype=bool)
    best_score = -1.0
    best_epoch = 0
    best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
    history = []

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
        sel_score = 0.70 * field_auc + 0.30 * full_auc
        avg_loss = running_loss / max(1, n_batches)

        history.append({
            "epoch": epoch,
            "train_loss": round(avg_loss, 4),
            "field_auroc": round(field_auc, 4),
            "full_auroc": round(full_auc, 4),
            "sel_score": round(sel_score, 4),
        })

        if sel_score > best_score:
            best_score = sel_score
            best_epoch = epoch
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

        print(
            f"  Epoch {epoch:2d}/{epochs} | loss={avg_loss:.4f} "
            f"| field_auroc={field_auc:.4f} | full_auroc={full_auc:.4f}"
        )

    print(f"  Restoring best checkpoint from epoch {best_epoch} (sel_score={best_score:.4f})")
    model.load_state_dict(best_state)
    return model, history


def sample_plantdoc_test() -> tuple[list[Path], np.ndarray]:
    """Return all 26 maize test images + 60 deterministically sampled non-maize test images."""
    rng = random.Random(SEED)
    maize_paths: list[Path] = []
    non_maize_pool: list[Path] = []

    for cls_dir in sorted(PLANTDOC_TEST_DIR.iterdir()):
        if not cls_dir.is_dir():
            continue
        imgs = [p for p in sorted(cls_dir.iterdir()) if p.is_file() and p.suffix.lower() in IMAGE_EXTS]
        if cls_dir.name in PLANTDOC_CORN_CLASSES:
            maize_paths.extend(imgs)
        else:
            non_maize_pool.extend(imgs)

    rng.shuffle(non_maize_pool)
    non_maize_sampled = non_maize_pool[:60]

    paths = maize_paths + non_maize_sampled
    labels = np.array([1] * len(maize_paths) + [0] * len(non_maize_sampled), dtype=int)
    return paths, labels


def evaluate_all_benchmarks(
    model: nn.Module,
    thresholds: dict[str, float],
    eval_tf: transforms.Compose,
    device: torch.device,
) -> dict:
    # 1. PlantDoc-Dataset/test/ (26 maize vs 60 non-maize)
    pd_paths, pd_labels = sample_plantdoc_test()
    pd_scores = score_image_paths(model, pd_paths, eval_tf, device)
    pd_auroc = round(float(roc_auc_score(pd_labels, pd_scores)), 4)

    # 2. eval_dataset/manifest.json (82 images)
    manifest = json.loads(EVAL_MANIFEST.read_text())
    ev_paths = [EVAL_DIR / item["path"] for item in manifest]
    ev_labels = np.array([1 if item["is_maize"] else 0 for item in manifest], dtype=int)
    ev_scores = score_image_paths(model, ev_paths, eval_tf, device)
    ev_auroc = round(float(roc_auc_score(ev_labels, ev_scores)), 4)

    # 3. 60 Drive Bercak Daun eval images
    bd_paths = get_bercak_daun_eval_paths()
    bd_scores = score_image_paths(model, bd_paths, eval_tf, device)

    by_op = {}
    for op_name, th in thresholds.items():
        pd_metrics = compute_binary_metrics(pd_scores, pd_labels, th)
        pd_metrics["auroc"] = pd_auroc

        ev_metrics = compute_binary_metrics(ev_scores, ev_labels, th)
        ev_metrics["auroc"] = ev_auroc
        by_cat = defaultdict(list)
        for item, s in zip(manifest, ev_scores):
            by_cat[item["category"]].append((bool(item["is_maize"]), float(s), bool(s >= th)))
        per_cat = {}
        for cat, rows in sorted(by_cat.items()):
            is_m = rows[0][0]
            acc_cnt = sum(1 for _, _, pred in rows if pred == is_m)
            accepted = sum(1 for _, _, pred in rows if pred)
            sc = [s for _, s, _ in rows]
            per_cat[cat] = {
                "count": len(rows),
                "is_maize": is_m,
                "accepted": accepted,
                "accuracy": round(acc_cnt / len(rows), 4),
                "score_median": round(float(np.median(sc)), 4),
            }
        ev_metrics["per_category"] = per_cat

        bd_accepted = int((bd_scores >= th).sum())
        bd_metrics = {
            "threshold": round(float(th), 4),
            "sample_size": len(bd_paths),
            "accepted": bd_accepted,
            "retention_rate": round(bd_accepted / len(bd_paths), 4) if bd_paths else 0.0,
            "score_min": round(float(bd_scores.min()), 4),
            "score_median": round(float(np.median(bd_scores)), 4),
            "score_max": round(float(bd_scores.max()), 4),
        }

        by_op[op_name] = {
            "plantdoc_test": pd_metrics,
            "eval_manifest": ev_metrics,
            "bercak_daun_60": bd_metrics,
        }

    return by_op


def main() -> None:
    set_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    excluded_paths, excluded_hashes = build_eval_exclusion_set()
    print(f"Exclusion set: {len(excluded_paths)} resolved paths, {len(excluded_hashes)} unique MD5 hashes")

    base_records = collect_dataset(excluded_paths, excluded_hashes)
    train_base, val_recs = make_splits(base_records, val_frac=0.20)
    verify_zero_leakage(train_base, val_recs, excluded_paths, excluded_hashes)

    train_recs = oversample_train_records(train_base)

    print("Dataset split summary:")
    print(f"  Base total:             {len(base_records)} | {dict(Counter(r['domain'] for r in base_records))}")
    print(f"  Train (pre-oversample): {len(train_base)} | {dict(Counter(r['domain'] for r in train_base))}")
    print(f"  Train (oversampled):    {len(train_recs)} | maize={sum(r['label']==1 for r in train_recs)}, non_maize={sum(r['label']==0 for r in train_recs)}")
    print(f"  Val total:              {len(val_recs)} | field_val={sum(r['is_field'] for r in val_recs)} | {dict(Counter(r['domain'] for r in val_recs))}")

    eval_tf = get_eval_transform()
    train_ds = CutMixGatekeeperDataset(train_recs, is_train=True, cutmix_prob=0.35)
    val_ds = CutMixGatekeeperDataset(val_recs, is_train=False)

    sampler = build_balanced_sampler(train_recs)
    train_loader = DataLoader(train_ds, batch_size=32, sampler=sampler, num_workers=4, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=64, shuffle=False, num_workers=2, pin_memory=True)

    print("\n=== Training Final Gatekeeper (convnext_tiny cosine, scale=16.0) ===")
    model = ConvNeXtCosineNet(scale=16.0, dropout=0.25).to(device)
    model, history = train_model(model, train_loader, val_loader, val_recs, device, epochs=15)

    val_probs, val_labels = predict_probs(model, val_loader, device)
    cal = calibrate_on_field_val(val_probs, val_labels, val_recs)
    print(
        f"\nField Val Calibration (n={cal['field_val_count']}): "
        f"field_auroc={cal['field_val_auroc']:.4f}, full_auroc={cal['full_val_auroc']:.4f}"
    )
    print(f"  [fpr_le_008] th={cal['fpr_le_008']['threshold']:.4f} | TPR={cal['fpr_le_008']['tpr']:.4f}, FPR={cal['fpr_le_008']['fpr']:.4f}, F1={cal['fpr_le_008']['f1']:.4f}")
    print(f"  [max_f1]     th={cal['max_f1']['threshold']:.4f} | TPR={cal['max_f1']['tpr']:.4f}, FPR={cal['max_f1']['fpr']:.4f}, F1={cal['max_f1']['f1']:.4f}")

    thresholds = {
        "fpr_le_008": cal["fpr_le_008"]["threshold"],
        "max_f1": cal["max_f1"]["threshold"],
    }
    benchmarks = evaluate_all_benchmarks(model, thresholds, eval_tf, device)

    for op_name in ("fpr_le_008", "max_f1"):
        res = benchmarks[op_name]
        pd_m = res["plantdoc_test"]
        ev_m = res["eval_manifest"]
        bd_m = res["bercak_daun_60"]
        print(f"\n--- Benchmark Results [{op_name}, th={thresholds[op_name]:.4f}] ---")
        print(f"  PlantDoc Test (26m/60nm): TPR={pd_m['tpr']*100:.2f}%, FPR={pd_m['fpr']*100:.2f}%, Acc={pd_m['accuracy']*100:.2f}%, F1={pd_m['f1']*100:.2f}%, AUROC={pd_m['auroc']:.4f}")
        print(f"  Eval Manifest (82):       TPR={ev_m['tpr']*100:.2f}%, FPR={ev_m['fpr']*100:.2f}%, Acc={ev_m['accuracy']*100:.2f}%, F1={ev_m['f1']*100:.2f}%, AUROC={ev_m['auroc']:.4f}")
        print(f"  Drive Bercak Daun (60):   Retention={bd_m['retention_rate']*100:.2f}% ({bd_m['accepted']}/{bd_m['sample_size']})")

    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    torch.save({
        "architecture": "convnext_tiny_cosine_ft",
        "scale": 16.0,
        "primary_operating_point": "fpr_le_008",
        "threshold": cal["fpr_le_008"]["threshold"],
        "thresholds": thresholds,
        "state_dict": model.state_dict(),
        "val_calibration": cal,
    }, CKPT_PATH)

    out = {
        "split": {
            "seed": SEED,
            "val_frac": 0.20,
            "excluded_paths": len(excluded_paths),
            "excluded_hashes": len(excluded_hashes),
            "base_total": len(base_records),
            "base_domains": dict(Counter(r["domain"] for r in base_records)),
            "train_pre_oversample": len(train_base),
            "train_oversampled": len(train_recs),
            "train_maize": sum(r["label"] == 1 for r in train_recs),
            "train_non_maize": sum(r["label"] == 0 for r in train_recs),
            "val_total": len(val_recs),
            "val_field": sum(r["is_field"] for r in val_recs),
            "val_maize": sum(r["label"] == 1 for r in val_recs),
            "val_non_maize": sum(r["label"] == 0 for r in val_recs),
        },
        "training_history": history,
        "val_calibration": cal,
        "benchmarks": benchmarks,
        "checkpoint": str(CKPT_PATH.relative_to(ROOT)),
    }
    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    RESULTS_PATH.write_text(json.dumps(out, indent=2))
    print(f"\nSaved checkpoint -> {CKPT_PATH}")
    print(f"Saved results    -> {RESULTS_PATH}")


if __name__ == "__main__":
    main()
