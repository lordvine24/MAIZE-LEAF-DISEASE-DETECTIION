"""Final Stage 2 Training (Iteration 3): ResNet50 4-Class Maize Disease Classifier.

Trains on Drive + PlantDoc/train + field_train with strict zero-leakage (MD5 + resolved path),
50/50 Drive/Field class balancing, Field-Background CutMix (p=0.35), Uniform KL + Energy Margin OE,
Temperature Scaling on val, Energy OOD threshold at TPR >= 0.90, and evaluates on:
1. data/PlantDoc-Dataset/test/ (Corn classes + 60 sampled non-maize test images)
2. eval_dataset/manifest.json (82 images)
3. 60 Drive Bercak Daun eval images.

Saves checkpoint to artifacts/final_stage2.pt and results to docs/final_stage2_results.json.
"""

import copy
import hashlib
import json
import random
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from sklearn.metrics import roc_auc_score, roc_curve
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from torchvision import models, transforms

ROOT = Path("/home/mmutuma/projects/vine")
DRIVE_DIR = ROOT / "data/maize dataset"
PLANTDOC_TRAIN_DIR = ROOT / "data/PlantDoc-Dataset/train"
PLANTDOC_TEST_DIR = ROOT / "data/PlantDoc-Dataset/test"
FIELD_MAIZE_DIR = ROOT / "data/field_train/maize"
FIELD_NON_MAIZE_DIR = ROOT / "data/field_train/non_maize"
EVAL_MANIFEST = ROOT / "eval_dataset/manifest.json"
EVAL_V2_DIR = ROOT / "eval_dataset_v2"
ARTIFACTS_DIR = ROOT / "artifacts"
CKPT_PATH = ARTIFACTS_DIR / "final_stage2.pt"
RESULTS_PATH = ROOT / "docs/final_stage2_results.json"

CLASS_NAMES = ["Bercak Daun", "Daun Sehat", "Hawar Daun", "Karat Daun"]
CLASS_TO_IDX = {c: i for i, c in enumerate(CLASS_NAMES)}
PLANTDOC_CORN_MAP = {
    "Corn Gray leaf spot": "Bercak Daun",
    "Corn leaf blight": "Hawar Daun",
    "Corn rust leaf": "Karat Daun",
}
MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]
SEED = 42
EXTS = {".jpg", ".jpeg", ".png", ".webp"}


def set_seed(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def file_md5(path: Path) -> str:
    return hashlib.md5(path.read_bytes()).hexdigest()


def center_crop_to_square(img: Image.Image) -> Image.Image:
    w, h = img.size
    size = min(w, h)
    left = (w - size) // 2
    top = (h - size) // 2
    return img.crop((left, top, left + size, top + size))


def list_images(directory: Path, recursive: bool = False) -> list[Path]:
    if not directory.exists():
        return []
    it = directory.rglob("*") if recursive else directory.iterdir()
    return sorted([p for p in it if p.is_file() and p.suffix.lower() in EXTS])


def get_drive_bercak_eval_sample() -> list[Path]:
    """Exact 60-image sample used in scripts/evaluate_pipeline.py."""
    imgs = list_images(DRIVE_DIR / "Bercak Daun")
    step = max(1, len(imgs) // 60)
    return imgs[::step][:60]


def build_forbidden_sets(drive_bercak_eval: list[Path]) -> tuple[set[str], set[Path]]:
    """Collect MD5s and resolved paths of all eval datasets to guarantee zero leakage."""
    forbidden_md5s: set[str] = set()
    forbidden_paths: set[Path] = set()

    for eval_dir in [PLANTDOC_TEST_DIR, ROOT / "eval_dataset", EVAL_V2_DIR]:
        for p in list_images(eval_dir, recursive=True):
            forbidden_paths.add(p.resolve())
            forbidden_md5s.add(file_md5(p))

    for p in drive_bercak_eval:
        forbidden_paths.add(p.resolve())
        forbidden_md5s.add(file_md5(p))

    return forbidden_md5s, forbidden_paths


def filter_leakage(
    paths: list[Path],
    forbidden_md5s: set[str],
    forbidden_paths: set[Path],
) -> tuple[list[Path], int]:
    kept = []
    removed = 0
    for p in paths:
        if p.resolve() in forbidden_paths or file_md5(p) in forbidden_md5s:
            removed += 1
        else:
            kept.append(p)
    return kept, removed


def composite_drive_onto_field_bg(
    fg_img: Image.Image,
    bg_paths: list[Path],
    rng: random.Random,
    canvas_size: int = 256,
) -> Image.Image:
    """Paste a 55-85% crop of a Drive maize leaf onto a real field background."""
    bg_path = rng.choice(bg_paths)
    with Image.open(bg_path) as bg:
        bg = bg.convert("RGB")
        bw, bh = bg.size
        b_min = min(bw, bh)
        crop_sz = rng.randint(max(64, int(0.6 * b_min)), b_min) if b_min > 64 else b_min
        bx0 = rng.randint(0, max(0, bw - crop_sz))
        by0 = rng.randint(0, max(0, bh - crop_sz))
        bg = bg.crop((bx0, by0, bx0 + crop_sz, by0 + crop_sz)).resize(
            (canvas_size, canvas_size), Image.Resampling.BILINEAR
        )

    fg = fg_img.resize((canvas_size, canvas_size), Image.Resampling.BILINEAR)
    frac = rng.uniform(0.55, 0.85)
    patch_w = int(round(canvas_size * frac))
    patch_h = int(round(canvas_size * frac))

    fx0 = rng.randint(0, max(0, canvas_size - patch_w))
    fy0 = rng.randint(0, max(0, canvas_size - patch_h))
    patch = fg.crop((fx0, fy0, fx0 + patch_w, fy0 + patch_h))

    px0 = rng.randint(0, max(0, canvas_size - patch_w))
    py0 = rng.randint(0, max(0, canvas_size - patch_h))
    bg.paste(patch, (px0, py0))
    return bg


class MaizeTrainDataset(Dataset):
    """Training dataset with Field-Background CutMix (p=0.35) on Drive images."""

    def __init__(
        self,
        samples: list[tuple[Path, int, str]],
        bg_paths: list[Path],
        transform=None,
        cutmix_prob: float = 0.35,
        seed: int = SEED,
    ):
        self.samples = samples
        self.bg_paths = bg_paths
        self.transform = transform
        self.cutmix_prob = cutmix_prob
        self.rng = random.Random(seed)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        path, label, source = self.samples[idx]
        with Image.open(path) as im:
            im = im.convert("RGB")
            if source == "drive" and self.bg_paths and self.rng.random() < self.cutmix_prob:
                im = composite_drive_onto_field_bg(im, self.bg_paths, self.rng)
            x = self.transform(im) if self.transform is not None else im
        return x, label, str(path), source


class ImageListDataset(Dataset):
    def __init__(self, samples: list[tuple[Path, int, str]], transform=None):
        self.samples = samples
        self.transform = transform

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        path, label, source = self.samples[idx]
        with Image.open(path) as im:
            im = im.convert("RGB")
            x = self.transform(im) if self.transform is not None else im
        return x, label, str(path), source


def split_80_20(imgs: list[Path], rng: random.Random) -> tuple[list[Path], list[Path]]:
    imgs = list(imgs)
    rng.shuffle(imgs)
    n_val = max(1, int(round(0.2 * len(imgs)))) if len(imgs) > 1 else 0
    return imgs[n_val:], imgs[:n_val]


def build_datasets(rng: random.Random):
    manifest = json.loads(EVAL_MANIFEST.read_text())
    drive_bercak_eval = get_drive_bercak_eval_sample()
    forbidden_md5s, forbidden_paths = build_forbidden_sets(drive_bercak_eval)

    train_id: list[tuple[Path, int, str]] = []
    val_id: list[tuple[Path, int, str]] = []
    split_stats = {
        "drive": {},
        "plantdoc_train_corn": {},
        "field_train_maize": {},
        "ood": {},
        "leakage_filtered_out": {},
    }

    # 1. Drive maize (up to 180 per class)
    for cls_name in CLASS_NAMES:
        cls_idx = CLASS_TO_IDX[cls_name]
        raw = list_images(DRIVE_DIR / cls_name)
        clean, n_rem = filter_leakage(raw, forbidden_md5s, forbidden_paths)
        if n_rem:
            split_stats["leakage_filtered_out"][f"drive/{cls_name}"] = n_rem
        rng.shuffle(clean)
        clean = clean[:180]
        t_imgs, v_imgs = split_80_20(clean, rng)
        for p in t_imgs:
            train_id.append((p, cls_idx, "drive"))
        for p in v_imgs:
            val_id.append((p, cls_idx, "drive"))
        split_stats["drive"][cls_name] = {"train": len(t_imgs), "val": len(v_imgs)}

    # 2. PlantDoc/train Corn classes
    for pd_cls, cls_name in PLANTDOC_CORN_MAP.items():
        cls_idx = CLASS_TO_IDX[cls_name]
        raw = list_images(PLANTDOC_TRAIN_DIR / pd_cls)
        clean, n_rem = filter_leakage(raw, forbidden_md5s, forbidden_paths)
        if n_rem:
            split_stats["leakage_filtered_out"][f"plantdoc_train/{pd_cls}"] = n_rem
        t_imgs, v_imgs = split_80_20(clean, rng)
        for p in t_imgs:
            train_id.append((p, cls_idx, "field"))
        for p in v_imgs:
            val_id.append((p, cls_idx, "field"))
        split_stats["plantdoc_train_corn"][pd_cls] = {
            "mapped_to": cls_name,
            "train": len(t_imgs),
            "val": len(v_imgs),
        }

    # 3. field_train/maize
    for cls_name in CLASS_NAMES:
        cls_idx = CLASS_TO_IDX[cls_name]
        raw = list_images(FIELD_MAIZE_DIR / cls_name)
        clean, n_rem = filter_leakage(raw, forbidden_md5s, forbidden_paths)
        if n_rem:
            split_stats["leakage_filtered_out"][f"field_train/maize/{cls_name}"] = n_rem
        t_imgs, v_imgs = split_80_20(clean, rng)
        for p in t_imgs:
            train_id.append((p, cls_idx, "field"))
        for p in v_imgs:
            val_id.append((p, cls_idx, "field"))
        split_stats["field_train_maize"][cls_name] = {"train": len(t_imgs), "val": len(v_imgs)}

    # 4. OOD: PlantDoc/train non-corn (up to 12/class) + field_train/non_maize (all 150)
    train_ood: list[tuple[Path, int, str]] = []
    val_ood: list[tuple[Path, int, str]] = []
    bg_paths: list[Path] = []

    pd_non_corn_train_cnt = 0
    pd_non_corn_val_cnt = 0
    pd_non_corn_rem = 0
    for sub in sorted(PLANTDOC_TRAIN_DIR.iterdir()):
        if not sub.is_dir() or sub.name in PLANTDOC_CORN_MAP:
            continue
        raw = list_images(sub)
        clean, n_rem = filter_leakage(raw, forbidden_md5s, forbidden_paths)
        pd_non_corn_rem += n_rem
        rng.shuffle(clean)
        clean = clean[:12]
        t_imgs, v_imgs = split_80_20(clean, rng)
        for p in t_imgs:
            train_ood.append((p, -1, f"plantdoc_non_corn/{sub.name}"))
        for p in v_imgs:
            val_ood.append((p, -1, f"plantdoc_non_corn/{sub.name}"))
        pd_non_corn_train_cnt += len(t_imgs)
        pd_non_corn_val_cnt += len(v_imgs)
    if pd_non_corn_rem:
        split_stats["leakage_filtered_out"]["plantdoc_train_non_corn"] = pd_non_corn_rem
    split_stats["ood"]["plantdoc_train_non_corn"] = {
        "train": pd_non_corn_train_cnt,
        "val": pd_non_corn_val_cnt,
    }

    for sub in sorted(FIELD_NON_MAIZE_DIR.iterdir()):
        if not sub.is_dir():
            continue
        raw = list_images(sub)
        clean, n_rem = filter_leakage(raw, forbidden_md5s, forbidden_paths)
        if n_rem:
            split_stats["leakage_filtered_out"][f"field_non_maize/{sub.name}"] = n_rem
        t_imgs, v_imgs = split_80_20(clean, rng)
        for p in t_imgs:
            train_ood.append((p, -1, f"field_non_maize/{sub.name}"))
            bg_paths.append(p)
        for p in v_imgs:
            val_ood.append((p, -1, f"field_non_maize/{sub.name}"))
        split_stats["ood"][f"field_non_maize/{sub.name}"] = {
            "train": len(t_imgs),
            "val": len(v_imgs),
        }

    # Final MD5 sanity check: zero overlap between train+val and forbidden eval sets
    all_tv_md5s = {file_md5(p) for p, _, _ in train_id + val_id + train_ood + val_ood}
    assert all_tv_md5s.isdisjoint(forbidden_md5s), "LEAKAGE DETECTED against eval sets!"

    return train_id, val_id, train_ood, val_ood, bg_paths, drive_bercak_eval, manifest, split_stats


def make_resnet50(num_classes: int = 4) -> nn.Module:
    model = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V2)
    in_features = model.fc.in_features
    model.fc = nn.Sequential(
        nn.Dropout(p=0.3),
        nn.Linear(in_features, num_classes),
    )
    return model


def make_id_sampler(
    train_id: list[tuple[Path, int, str]],
    num_samples: int = 800,
) -> WeightedRandomSampler:
    """Balance all 4 classes equally AND make field images ~50% of every class."""
    counts = defaultdict(lambda: {"drive": 0, "field": 0})
    for _, label, source in train_id:
        counts[label][source] += 1

    weights = []
    for _, label, source in train_id:
        c_counts = counts[label]
        if c_counts["drive"] > 0 and c_counts["field"] > 0:
            w = 0.5 / c_counts[source]
        else:
            w = 1.0 / (c_counts["drive"] + c_counts["field"])
        weights.append(w)

    return WeightedRandomSampler(weights=weights, num_samples=num_samples, replacement=True)


def make_ood_sampler(
    train_ood: list[tuple[Path, int, str]],
    field_ood_weight: float = 2.0,
    num_samples: int = 800,
) -> WeightedRandomSampler:
    weights = [
        field_ood_weight if source.startswith("field_non_maize") else 1.0
        for _, _, source in train_ood
    ]
    return WeightedRandomSampler(weights=weights, num_samples=num_samples, replacement=True)


def compute_ece(probs: np.ndarray, labels: np.ndarray, n_bins: int = 10) -> float:
    confs = probs.max(axis=1)
    preds = probs.argmax(axis=1)
    accs = (preds == labels).astype(np.float32)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        mask = (confs > bins[i]) & (confs <= bins[i + 1])
        if np.any(mask):
            ece += np.mean(mask) * abs(np.mean(accs[mask]) - np.mean(confs[mask]))
    return float(ece)


def fit_temperature(logits: torch.Tensor, labels: torch.Tensor) -> tuple[float, dict]:
    """Fit scalar Temperature T > 0 on held-out validation logits via L-BFGS."""
    nll_criterion = nn.CrossEntropyLoss()
    pre_nll = float(nll_criterion(logits, labels).item())
    pre_probs = F.softmax(logits, dim=1).cpu().numpy()
    pre_ece = compute_ece(pre_probs, labels.cpu().numpy())

    log_t = nn.Parameter(torch.zeros(1, device=logits.device))
    optimizer = torch.optim.LBFGS([log_t], lr=0.05, max_iter=100)

    def closure():
        optimizer.zero_grad()
        t = torch.exp(log_t).clamp(min=0.05, max=20.0)
        loss = nll_criterion(logits / t, labels)
        loss.backward()
        return loss

    optimizer.step(closure)
    t_val = float(torch.exp(log_t).clamp(min=0.05, max=20.0).item())
    post_nll = float(nll_criterion(logits / t_val, labels).item())
    post_probs = F.softmax(logits / t_val, dim=1).cpu().numpy()
    post_ece = compute_ece(post_probs, labels.cpu().numpy())

    return t_val, {
        "temperature": round(t_val, 4),
        "pre_nll": round(pre_nll, 4),
        "post_nll": round(post_nll, 4),
        "pre_ece": round(pre_ece, 4),
        "post_ece": round(post_ece, 4),
    }


def energy_score(logits: torch.Tensor, T: float = 1.0) -> torch.Tensor:
    return -T * torch.logsumexp(logits / T, dim=1)


def fpr_at_tpr_target(
    id_scores: np.ndarray,
    ood_scores: np.ndarray,
    target_tpr: float = 0.90,
) -> tuple[float, float]:
    """id_scores: higher = more ID (e.g., -E(x)). Returns (fpr, threshold)."""
    y_true = np.concatenate([np.ones(len(id_scores)), np.zeros(len(ood_scores))])
    y_score = np.concatenate([id_scores, ood_scores])
    fpr, tpr, thresholds = roc_curve(y_true, y_score)
    idx = np.where(tpr >= target_tpr)[0][0]
    return float(fpr[idx]), float(thresholds[idx])


@torch.no_grad()
def extract_logits(model: nn.Module, loader: DataLoader, device: torch.device):
    model.eval()
    all_logits, all_labels, all_paths, all_sources = [], [], [], []
    for x, y, paths, sources in loader:
        x = x.to(device, non_blocking=True)
        logits = model(x)
        all_logits.append(logits.cpu())
        all_labels.append(y)
        all_paths.extend(paths)
        all_sources.extend(sources)
    return torch.cat(all_logits, dim=0), torch.cat(all_labels, dim=0), all_paths, all_sources


def evaluate_subset(
    model: nn.Module,
    T: float,
    val_neg_e_thresh_90: float,
    samples: list[tuple[Path, int, str]],
    eval_tf,
    device: torch.device,
) -> dict:
    loader = DataLoader(ImageListDataset(samples, transform=eval_tf), batch_size=32, shuffle=False, num_workers=4)
    logits, labels, _, _ = extract_logits(model, loader, device)
    probs = F.softmax(logits / T, dim=1).numpy()
    preds = probs.argmax(axis=1)
    confs = probs.max(axis=1)
    energies_T = energy_score(logits, T=T).numpy()

    maize_idx = [i for i, (_, lbl, _) in enumerate(samples) if lbl >= 0]
    non_maize_idx = [i for i, (_, lbl, _) in enumerate(samples) if lbl < 0]

    y_true_m = labels[maize_idx].numpy()
    y_pred_m = preds[maize_idx]
    overall_acc = float((y_true_m == y_pred_m).mean())

    per_class_recall = {}
    cm = {c: {c2: 0 for c2 in CLASS_NAMES} for c in CLASS_NAMES}
    for yt, yp in zip(y_true_m, y_pred_m):
        cm[CLASS_NAMES[yt]][CLASS_NAMES[yp]] += 1
    for c_idx, c_name in enumerate(CLASS_NAMES):
        mask = y_true_m == c_idx
        rec = float((y_pred_m[mask] == c_idx).mean()) if mask.any() else 0.0
        per_class_recall[c_name] = {
            "correct": int((y_pred_m[mask] == c_idx).sum()),
            "total": int(mask.sum()),
            "recall": round(rec, 4),
        }

    res = {
        "maize_accuracy": round(overall_acc, 4),
        "maize_correct": int((y_true_m == y_pred_m).sum()),
        "maize_total": len(maize_idx),
        "per_class_recall": per_class_recall,
        "confusion_matrix": cm,
    }

    if non_maize_idx:
        y_ood = np.concatenate([np.ones(len(maize_idx)), np.zeros(len(non_maize_idx))])
        id_neg_e = -energies_T[maize_idx]
        ood_neg_e = -energies_T[non_maize_idx]
        auroc_e = float(roc_auc_score(y_ood, np.concatenate([id_neg_e, ood_neg_e])))
        fpr90, _ = fpr_at_tpr_target(id_neg_e, ood_neg_e, target_tpr=0.90)
        fpr95, _ = fpr_at_tpr_target(id_neg_e, ood_neg_e, target_tpr=0.95)

        non_maize_confs = confs[non_maize_idx]
        conf_fp_060 = int((non_maize_confs >= 0.60).sum())
        id_pass_e90 = int((id_neg_e >= val_neg_e_thresh_90).sum())
        ood_pass_e90 = int((ood_neg_e >= val_neg_e_thresh_90).sum())
        ood_pass_both = int(((non_maize_confs >= 0.60) & (ood_neg_e >= val_neg_e_thresh_90)).sum())

        res["energy_ood"] = {
            "auroc": round(auroc_e, 4),
            "fpr_at_tpr90": round(fpr90, 4),
            "fpr_at_tpr95": round(fpr95, 4),
            "maize_energy_median": round(float(np.median(energies_T[maize_idx])), 4),
            "non_maize_energy_median": round(float(np.median(energies_T[non_maize_idx])), 4),
        }
        res["confident_fp_gate_060"] = {
            "count": conf_fp_060,
            "total_non_maize": len(non_maize_idx),
            "rate": round(conf_fp_060 / len(non_maize_idx), 4),
        }
        res["val_calibrated_energy_gate_tpr90"] = {
            "val_neg_e_thresh_90": round(val_neg_e_thresh_90, 4),
            "maize_pass": f"{id_pass_e90}/{len(maize_idx)}",
            "non_maize_pass_energy": f"{ood_pass_e90}/{len(non_maize_idx)}",
            "non_maize_pass_both_energy_and_conf060": f"{ood_pass_both}/{len(non_maize_idx)}",
        }

    return res


def main() -> None:
    set_seed(SEED)
    rng = random.Random(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    train_id, val_id, train_ood, val_ood, bg_paths, drive_bercak_eval, manifest, split_stats = build_datasets(rng)
    print(
        f"Dataset splits: train_id={len(train_id)}, val_id={len(val_id)}, "
        f"train_ood={len(train_ood)}, val_ood={len(val_ood)}, bg_paths={len(bg_paths)}"
    )
    print(f"Leakage filtered out: {split_stats['leakage_filtered_out']}")

    train_tf = transforms.Compose([
        transforms.RandomResizedCrop(224, scale=(0.5, 1.0)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomVerticalFlip(p=0.3),
        transforms.RandomRotation(degrees=30),
        transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3, hue=0.08),
        transforms.RandomApply([transforms.GaussianBlur(kernel_size=5, sigma=(0.1, 2.0))], p=0.3),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
        transforms.RandomErasing(p=0.25, scale=(0.02, 0.15)),
    ])
    eval_tf = transforms.Compose([
        transforms.Lambda(center_crop_to_square),
        transforms.Resize((224, 224), interpolation=transforms.InterpolationMode.BILINEAR),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])

    epochs = 25
    lr = 2e-4
    model = make_resnet50(num_classes=4).to(device)

    train_id_ds = MaizeTrainDataset(train_id, bg_paths=bg_paths, transform=train_tf, cutmix_prob=0.35, seed=SEED)
    val_id_ds = ImageListDataset(val_id, transform=eval_tf)
    train_ood_ds = ImageListDataset(train_ood, transform=train_tf)
    val_ood_ds = ImageListDataset(val_ood, transform=eval_tf)

    id_sampler = make_id_sampler(train_id, num_samples=800)
    ood_sampler = make_ood_sampler(train_ood, field_ood_weight=2.0, num_samples=800)

    train_id_loader = DataLoader(train_id_ds, batch_size=32, sampler=id_sampler, num_workers=4, pin_memory=True)
    train_ood_loader = DataLoader(train_ood_ds, batch_size=32, sampler=ood_sampler, num_workers=4, pin_memory=True)
    val_id_loader = DataLoader(val_id_ds, batch_size=32, shuffle=False, num_workers=4, pin_memory=True)
    val_ood_loader = DataLoader(val_ood_ds, batch_size=32, shuffle=False, num_workers=4, pin_memory=True)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    scaler = torch.amp.GradScaler("cuda")

    best_score = -1.0
    best_state = None
    best_epoch = -1

    for epoch in range(1, epochs + 1):
        model.train()
        ood_iter = iter(train_ood_loader)
        total_loss = 0.0
        n_batches = 0

        for x_in, y_in, _, _ in train_id_loader:
            x_in = x_in.to(device, non_blocking=True)
            y_in = y_in.to(device, non_blocking=True)
            try:
                x_ood, _, _, _ = next(ood_iter)
            except StopIteration:
                ood_iter = iter(train_ood_loader)
                x_ood, _, _, _ = next(ood_iter)
            x_ood = x_ood.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda"):
                logits_in = model(x_in)
                ce_loss = F.cross_entropy(logits_in, y_in, label_smoothing=0.05)

                logits_ood = model(x_ood)
                log_probs_ood = F.log_softmax(logits_ood, dim=1)
                kl_uniform = -(log_probs_ood.mean(dim=1)).mean()

                e_in = -torch.logsumexp(logits_in, dim=1)
                e_ood = -torch.logsumexp(logits_ood, dim=1)
                energy_loss = (
                    F.relu(e_in - (-8.0)).pow(2).mean()
                    + F.relu((-2.0) - e_ood).pow(2).mean()
                )

                loss = ce_loss + 0.05 * energy_loss + 0.5 * kl_uniform

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            total_loss += float(loss.item())
            n_batches += 1

        scheduler.step()

        val_logits, val_labels, _, _ = extract_logits(model, val_id_loader, device)
        val_preds = val_logits.argmax(dim=1)
        recalls = [
            float((val_preds[val_labels == c] == c).float().mean().item())
            for c in range(4) if (val_labels == c).any()
        ]
        macro_rec = float(np.mean(recalls))
        val_acc = float((val_preds == val_labels).float().mean().item())

        ood_logits, _, _, _ = extract_logits(model, val_ood_loader, device)
        id_neg_e = (-energy_score(val_logits, T=1.0)).numpy()
        ood_neg_e = (-energy_score(ood_logits, T=1.0)).numpy()
        val_auroc = float(roc_auc_score(
            np.concatenate([np.ones(len(id_neg_e)), np.zeros(len(ood_neg_e))]),
            np.concatenate([id_neg_e, ood_neg_e]),
        ))

        sel_score = 0.7 * macro_rec + 0.3 * val_auroc
        if sel_score > best_score:
            best_score = sel_score
            best_state = copy.deepcopy(model.state_dict())
            best_epoch = epoch

        if epoch % 5 == 0 or epoch == epochs:
            print(
                f"Epoch {epoch:02d}/{epochs} | loss={total_loss/n_batches:.4f} "
                f"| val_acc={val_acc*100:.1f}% | val_macro_rec={macro_rec*100:.1f}% "
                f"| val_energy_auroc={val_auroc:.4f}"
            )

    print(f"Best epoch: {best_epoch} (sel_score={best_score:.4f})")
    model.load_state_dict(best_state)

    # Fit Temperature Scaling on held-out val_id
    val_logits, val_labels, _, _ = extract_logits(model, val_id_loader, device)
    T, temp_stats = fit_temperature(val_logits.to(device), val_labels.to(device))
    print(f"Temperature Scaling: {temp_stats}")

    # Calibrate Energy OOD threshold at TPR >= 0.90 on val_id vs val_ood
    ood_logits, _, _, _ = extract_logits(model, val_ood_loader, device)
    val_id_neg_e = (-energy_score(val_logits, T=T)).numpy()
    val_ood_neg_e = (-energy_score(ood_logits, T=T)).numpy()
    val_auroc_T = float(roc_auc_score(
        np.concatenate([np.ones(len(val_id_neg_e)), np.zeros(len(val_ood_neg_e))]),
        np.concatenate([val_id_neg_e, val_ood_neg_e]),
    ))
    val_fpr90, val_neg_e_thresh_90 = fpr_at_tpr_target(val_id_neg_e, val_ood_neg_e, target_tpr=0.90)
    val_fpr95, val_neg_e_thresh_95 = fpr_at_tpr_target(val_id_neg_e, val_ood_neg_e, target_tpr=0.95)
    print(
        f"Val OOD (T={T:.3f}): AUROC={val_auroc_T:.4f}, "
        f"FPR@TPR90={val_fpr90*100:.1f}% (negE_th={val_neg_e_thresh_90:.3f}), "
        f"FPR@TPR95={val_fpr95*100:.1f}% (negE_th={val_neg_e_thresh_95:.3f})"
    )

    # Save checkpoint
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "backbone": "resnet50",
            "model_state_dict": best_state,
            "temperature": T,
            "val_neg_e_thresh_90": val_neg_e_thresh_90,
            "val_neg_e_thresh_95": val_neg_e_thresh_95,
            "class_names": CLASS_NAMES,
            "mean": MEAN,
            "std": STD,
        },
        CKPT_PATH,
    )

    # 1. Evaluate on PlantDoc-Dataset/test/ (Corn classes + 60 sampled non-maize test images)
    pd_test_samples = []
    for pd_cls, cls_name in PLANTDOC_CORN_MAP.items():
        for p in list_images(PLANTDOC_TEST_DIR / pd_cls):
            pd_test_samples.append((p, CLASS_TO_IDX[cls_name], f"plantdoc_test/{pd_cls}"))
    pd_non_corn_test = []
    for sub in sorted(PLANTDOC_TEST_DIR.iterdir()):
        if sub.is_dir() and sub.name not in PLANTDOC_CORN_MAP:
            pd_non_corn_test.extend(list_images(sub))
    eval_rng = random.Random(SEED)
    eval_rng.shuffle(pd_non_corn_test)
    for p in pd_non_corn_test[:60]:
        pd_test_samples.append((p, -1, "plantdoc_test/non_maize"))

    pd_test_res = evaluate_subset(model, T, val_neg_e_thresh_90, pd_test_samples, eval_tf, device)

    # 2. Evaluate on eval_dataset/manifest.json (82 images)
    eval_manifest_samples = []
    for item in manifest:
        lbl = CLASS_TO_IDX[item["expected_disease"]] if item["expected_disease"] else -1
        eval_manifest_samples.append((ROOT / "eval_dataset" / item["path"], lbl, item["category"]))
    eval_manifest_res = evaluate_subset(model, T, val_neg_e_thresh_90, eval_manifest_samples, eval_tf, device)

    # 3. Evaluate on 60 Drive Bercak Daun eval images
    drive_samples = [(p, CLASS_TO_IDX["Bercak Daun"], "drive_bercak") for p in drive_bercak_eval]
    drive_loader = DataLoader(ImageListDataset(drive_samples, transform=eval_tf), batch_size=32, shuffle=False, num_workers=4)
    d_logits, d_labels, _, _ = extract_logits(model, drive_loader, device)
    d_probs = F.softmax(d_logits / T, dim=1).numpy()
    d_preds = d_probs.argmax(axis=1)
    drive_res = {
        "accuracy": round(float((d_preds == d_labels.numpy()).mean()), 4),
        "correct": int((d_preds == d_labels.numpy()).sum()),
        "total": len(drive_bercak_eval),
        "mean_confidence": round(float(d_probs.max(axis=1).mean()), 4),
    }

    results = {
        "backbone": "resnet50",
        "best_epoch": best_epoch,
        "checkpoint_path": str(CKPT_PATH.relative_to(ROOT)),
        "split_stats": split_stats,
        "temp_scaling_val": temp_stats,
        "val_ood": {
            "auroc": round(val_auroc_T, 4),
            "fpr_at_tpr90": round(val_fpr90, 4),
            "val_neg_e_thresh_90": round(val_neg_e_thresh_90, 4),
            "fpr_at_tpr95": round(val_fpr95, 4),
            "val_neg_e_thresh_95": round(val_neg_e_thresh_95, 4),
        },
        "eval_plantdoc_test": pd_test_res,
        "eval_dataset_manifest": eval_manifest_res,
        "eval_drive_bercak_daun_60": drive_res,
    }

    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    RESULTS_PATH.write_text(json.dumps(results, indent=2))
    print(f"\nSaved checkpoint -> {CKPT_PATH}")
    print(f"Saved results -> {RESULTS_PATH}")
    print(json.dumps({
        "plantdoc_test_maize_acc": pd_test_res["maize_accuracy"],
        "plantdoc_test_per_class": pd_test_res["per_class_recall"],
        "plantdoc_test_ood_auroc": pd_test_res["energy_ood"]["auroc"],
        "plantdoc_test_conf_fp": pd_test_res["confident_fp_gate_060"],
        "eval_manifest_maize_acc": eval_manifest_res["maize_accuracy"],
        "eval_manifest_per_class": eval_manifest_res["per_class_recall"],
        "eval_manifest_ood_auroc": eval_manifest_res["energy_ood"]["auroc"],
        "eval_manifest_conf_fp": eval_manifest_res["confident_fp_gate_060"],
        "drive_bercak_60": drive_res,
    }, indent=2))


if __name__ == "__main__":
    main()
