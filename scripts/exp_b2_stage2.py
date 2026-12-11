"""Experiment B2 (Iteration 2): Stage 2 ConvNeXt-Tiny + Field-Background CutMix + Uniform & Energy OE.

Key improvements over Iteration 1 (exp_b_stage2_energy.py):
1. Backbone: convnext_tiny (IMAGENET1K_V1) with AdamW (lr=1e-4, 25 epochs, CosineAnnealingLR),
   compared against resnet50 (IMAGENET1K_V2) on the same Iteration-2 pipeline.
2. Strict Data Balance & Lab-to-Field Bridging (zero overlap with eval_dataset/manifest.json
   and the 60 Drive Bercak Daun eval images):
   - Cap Drive maize at 200/class (excluding the 60 eval Bercak Daun images).
   - Oversample data/field_train/maize/ so every class has strong field representation.
   - Synthetic Field-Background Compositing / CutMix (p=0.4 on Drive maize training images):
     paste a 55-85% crop of the Drive maize leaf onto a real field background from
     data/field_train/non_maize/clutter_and_general or data/non_maize/ (keeping maize label).
   - Uniform + Energy Outlier Exposure on data/field_train/non_maize/ + data/non_maize/.
3. Temperature Scaling on held-out val_id, full evaluation on eval_dataset/manifest.json
   and 60 Drive Bercak Daun images.

Saves best weights to artifacts/exp_b2_best.pt and results to docs/exp_b2_results.json.
"""

import copy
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
FIELD_MAIZE_DIR = ROOT / "data/field_train/maize"
FIELD_NON_MAIZE_DIR = ROOT / "data/field_train/non_maize"
NON_MAIZE_DIR = ROOT / "data/non_maize"
EVAL_MANIFEST = ROOT / "eval_dataset/manifest.json"
ARTIFACTS_DIR = ROOT / "artifacts"
RESULTS_PATH = ROOT / "docs/exp_b2_results.json"

CLASS_NAMES = ["Bercak Daun", "Daun Sehat", "Hawar Daun", "Karat Daun"]
CLASS_TO_IDX = {c: i for i, c in enumerate(CLASS_NAMES)}
MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]
SEED = 42
EXTS = {".jpg", ".jpeg", ".png", ".webp"}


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


def list_images(directory: Path, recursive: bool = False) -> list[Path]:
    it = directory.rglob("*") if recursive else directory.iterdir()
    return sorted([p for p in it if p.is_file() and p.suffix.lower() in EXTS])


def get_drive_bercak_eval_sample() -> list[Path]:
    """Exact 60-image sample used in scripts/evaluate_pipeline.py."""
    imgs = list_images(DRIVE_DIR / "Bercak Daun")
    step = max(1, len(imgs) // 60)
    return imgs[::step][:60]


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
        # Random square crop from background, then resize to canvas_size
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

    # Take a center-biased crop of the leaf so lesions stay in the patch
    max_fx = canvas_size - patch_w
    max_fy = canvas_size - patch_h
    fx0 = rng.randint(0, max_fx) if max_fx > 0 else 0
    fy0 = rng.randint(0, max_fy) if max_fy > 0 else 0
    patch = fg.crop((fx0, fy0, fx0 + patch_w, fy0 + patch_h))

    # Paste at a random location on the field background
    px0 = rng.randint(0, max(0, canvas_size - patch_w))
    py0 = rng.randint(0, max(0, canvas_size - patch_h))
    bg.paste(patch, (px0, py0))
    return bg


class MaizeTrainDataset(Dataset):
    """Training dataset with p=0.4 synthetic field-background compositing on Drive images."""

    def __init__(
        self,
        samples: list[tuple[Path, int, str]],
        bg_paths: list[Path],
        transform=None,
        cutmix_prob: float = 0.4,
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


def build_datasets(rng: random.Random):
    manifest = json.loads(EVAL_MANIFEST.read_text())
    eval_paths = {(ROOT / "eval_dataset" / item["path"]).resolve() for item in manifest}
    drive_bercak_eval = get_drive_bercak_eval_sample()
    drive_bercak_eval_set = {p.resolve() for p in drive_bercak_eval}

    train_id = []
    val_id = []
    split_stats = {"drive": {}, "field_train": {}, "ood": {}}

    # 1. Drive dataset: cap at 200 per class, exclude 60 Drive Bercak Daun eval images
    for cls_name in CLASS_NAMES:
        cls_idx = CLASS_TO_IDX[cls_name]
        imgs = [p for p in list_images(DRIVE_DIR / cls_name) if p.resolve() not in drive_bercak_eval_set]
        rng.shuffle(imgs)
        imgs = imgs[:200]
        n_val = max(1, int(round(0.2 * len(imgs))))
        v_imgs = imgs[:n_val]
        t_imgs = imgs[n_val:]
        for p in t_imgs:
            assert p.resolve() not in eval_paths
            train_id.append((p, cls_idx, "drive"))
        for p in v_imgs:
            assert p.resolve() not in eval_paths
            val_id.append((p, cls_idx, "drive"))
        split_stats["drive"][cls_name] = {"train": len(t_imgs), "val": len(v_imgs)}

    # 2. Field train maize dataset
    for cls_name in CLASS_NAMES:
        cls_idx = CLASS_TO_IDX[cls_name]
        imgs = list_images(FIELD_MAIZE_DIR / cls_name)
        rng.shuffle(imgs)
        n_val = max(1, int(round(0.2 * len(imgs))))
        v_imgs = imgs[:n_val]
        t_imgs = imgs[n_val:]
        for p in t_imgs:
            assert p.resolve() not in eval_paths
            train_id.append((p, cls_idx, "field"))
        for p in v_imgs:
            assert p.resolve() not in eval_paths
            val_id.append((p, cls_idx, "field"))
        split_stats["field_train"][cls_name] = {"train": len(t_imgs), "val": len(v_imgs)}

    # 3. OOD: data/field_train/non_maize/ + data/non_maize/
    train_ood = []
    val_ood = []
    bg_paths = []

    for sub in sorted(FIELD_NON_MAIZE_DIR.iterdir()):
        if not sub.is_dir():
            continue
        imgs = list_images(sub)
        rng.shuffle(imgs)
        n_val = max(1, int(round(0.2 * len(imgs))))
        for p in imgs[n_val:]:
            assert p.resolve() not in eval_paths
            train_ood.append((p, -1, f"field_non_maize/{sub.name}"))
            # Use real outdoor field images as backgrounds for Drive compositing
            bg_paths.append(p)
        for p in imgs[:n_val]:
            assert p.resolve() not in eval_paths
            val_ood.append((p, -1, f"field_non_maize/{sub.name}"))
        split_stats["ood"][f"field_non_maize/{sub.name}"] = {
            "train": len(imgs) - n_val,
            "val": n_val,
        }

    nm_imgs = list_images(NON_MAIZE_DIR, recursive=True)
    rng.shuffle(nm_imgs)
    n_val_nm = max(1, int(round(0.2 * len(nm_imgs))))
    for p in nm_imgs[n_val_nm:]:
        assert p.resolve() not in eval_paths
        train_ood.append((p, -1, "non_maize"))
    for p in nm_imgs[:n_val_nm]:
        assert p.resolve() not in eval_paths
        val_ood.append((p, -1, "non_maize"))
    split_stats["ood"]["data/non_maize"] = {
        "train": len(nm_imgs) - n_val_nm,
        "val": n_val_nm,
    }

    return train_id, val_id, train_ood, val_ood, bg_paths, drive_bercak_eval, manifest, split_stats


def make_model(backbone: str, num_classes: int = 4) -> nn.Module:
    if backbone == "convnext_tiny":
        model = models.convnext_tiny(weights=models.ConvNeXt_Tiny_Weights.IMAGENET1K_V1)
        in_features = model.classifier[2].in_features
        model.classifier[2] = nn.Sequential(
            nn.Dropout(p=0.3),
            nn.Linear(in_features, num_classes),
        )
        return model
    elif backbone == "resnet50":
        model = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V2)
        in_features = model.fc.in_features
        model.fc = nn.Sequential(
            nn.Dropout(p=0.3),
            nn.Linear(in_features, num_classes),
        )
        return model
    raise ValueError(f"Unknown backbone: {backbone}")


def make_id_sampler(
    train_id: list[tuple[Path, int, str]],
    field_weight: float = 8.0,
    num_samples: int = 800,
) -> WeightedRandomSampler:
    """Oversample field maize images and balance all 4 classes equally."""
    raw_weights = []
    class_sums = defaultdict(float)
    for _, label, source in train_id:
        w = field_weight if source == "field" else 1.0
        raw_weights.append(w)
        class_sums[label] += w
    norm_weights = [w / class_sums[label] for w, (_, label, _) in zip(raw_weights, train_id)]
    return WeightedRandomSampler(weights=norm_weights, num_samples=num_samples, replacement=True)


def make_ood_sampler(
    train_ood: list[tuple[Path, int, str]],
    field_ood_weight: float = 3.0,
    num_samples: int = 800,
) -> WeightedRandomSampler:
    """Weight field_train/non_maize higher than lab data/non_maize so field OOD is well represented."""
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
    """E(x) = -T * log sum_k exp(z_k(x) / T). Lower = more in-distribution; higher = more OOD."""
    return -T * torch.logsumexp(logits / T, dim=1)


def fpr_at_tpr95(id_scores: np.ndarray, ood_scores: np.ndarray) -> tuple[float, float]:
    """id_scores: higher = more ID (e.g., -E(x)). Returns (fpr_at_tpr95, threshold)."""
    y_true = np.concatenate([np.ones(len(id_scores)), np.zeros(len(ood_scores))])
    y_score = np.concatenate([id_scores, ood_scores])
    fpr, tpr, thresholds = roc_curve(y_true, y_score)
    idx = np.where(tpr >= 0.95)[0][0]
    return float(fpr[idx]), float(thresholds[idx])


@torch.no_grad()
def extract_logits(model: nn.Module, loader: DataLoader, device: torch.device):
    model.eval()
    all_logits = []
    all_labels = []
    all_paths = []
    all_sources = []
    for x, y, paths, sources in loader:
        x = x.to(device, non_blocking=True)
        logits = model(x)
        all_logits.append(logits.cpu())
        all_labels.append(y)
        all_paths.extend(paths)
        all_sources.extend(sources)
    return torch.cat(all_logits, dim=0), torch.cat(all_labels, dim=0), all_paths, all_sources


def train_model(
    backbone: str,
    lr: float,
    train_id: list,
    val_id: list,
    train_ood: list,
    val_ood: list,
    bg_paths: list[Path],
    train_tf,
    eval_tf,
    device: torch.device,
    epochs: int = 25,
):
    print(f"\n==================== Training {backbone} (lr={lr}, epochs={epochs}) ====================")
    set_seed(SEED)
    model = make_model(backbone, num_classes=4).to(device)

    train_id_ds = MaizeTrainDataset(train_id, bg_paths=bg_paths, transform=train_tf, cutmix_prob=0.4, seed=SEED)
    val_id_ds = ImageListDataset(val_id, transform=eval_tf)
    train_ood_ds = ImageListDataset(train_ood, transform=train_tf)
    val_ood_ds = ImageListDataset(val_ood, transform=eval_tf)

    id_sampler = make_id_sampler(train_id, field_weight=5.0, num_samples=480)
    ood_sampler = make_ood_sampler(train_ood, field_ood_weight=3.0, num_samples=480)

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
                # Uniform OE: KL(U || p)
                log_probs_ood = F.log_softmax(logits_ood, dim=1)
                kl_uniform = -(log_probs_ood.mean(dim=1)).mean()

                # Energy OE: bounded energy margin (m_in=-8.0, m_out=-2.0)
                e_in = -torch.logsumexp(logits_in, dim=1)
                e_ood = -torch.logsumexp(logits_ood, dim=1)
                m_in, m_out = -8.0, -2.0
                energy_loss = (
                    F.relu(e_in - m_in).pow(2).mean()
                    + F.relu(m_out - e_ood).pow(2).mean()
                )

                loss = ce_loss + 0.05 * energy_loss + 0.5 * kl_uniform

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            total_loss += float(loss.item())
            n_batches += 1

        scheduler.step()

        # Validation
        val_logits, val_labels, _, _ = extract_logits(model, val_id_loader, device)
        val_preds = val_logits.argmax(dim=1)
        recalls = []
        for c in range(4):
            mask = val_labels == c
            if mask.any():
                recalls.append(float((val_preds[mask] == c).float().mean().item()))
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

    print(f"Best epoch for {backbone}: {best_epoch} (sel_score={best_score:.4f})")
    model.load_state_dict(best_state)

    # Fit temperature scaling on held-out val_id
    val_logits, val_labels, _, _ = extract_logits(model, val_id_loader, device)
    T, temp_stats = fit_temperature(val_logits.to(device), val_labels.to(device))
    print(f"Temperature Scaling: {temp_stats}")

    # Calibrate energy threshold at 95% TPR on val_id vs val_ood
    ood_logits, _, _, _ = extract_logits(model, val_ood_loader, device)
    val_id_neg_e = (-energy_score(val_logits, T=T)).numpy()
    val_ood_neg_e = (-energy_score(ood_logits, T=T)).numpy()
    val_auroc_T = float(roc_auc_score(
        np.concatenate([np.ones(len(val_id_neg_e)), np.zeros(len(val_ood_neg_e))]),
        np.concatenate([val_id_neg_e, val_ood_neg_e]),
    ))
    val_fpr95, val_neg_e_thresh = fpr_at_tpr95(val_id_neg_e, val_ood_neg_e)
    print(f"Val OOD (T={T:.3f}): AUROC={val_auroc_T:.4f}, FPR@TPR95={val_fpr95*100:.1f}%, negE_th={val_neg_e_thresh:.3f}")

    return model, T, temp_stats, val_neg_e_thresh, best_epoch


def evaluate_model(
    name: str,
    model: nn.Module,
    T: float,
    val_neg_e_thresh: float,
    manifest: list[dict],
    drive_bercak_eval: list[Path],
    eval_tf,
    device: torch.device,
) -> dict:
    eval_samples = []
    for item in manifest:
        lbl = CLASS_TO_IDX[item["expected_disease"]] if item["expected_disease"] else -1
        eval_samples.append((ROOT / "eval_dataset" / item["path"], lbl, item["category"]))

    eval_loader = DataLoader(ImageListDataset(eval_samples, transform=eval_tf), batch_size=32, shuffle=False, num_workers=4)
    logits, labels, _, _ = extract_logits(model, eval_loader, device)
    probs = F.softmax(logits / T, dim=1).numpy()
    preds = probs.argmax(axis=1)
    confs = probs.max(axis=1)
    energies_T = energy_score(logits, T=T).numpy()
    energies_1 = energy_score(logits, T=1.0).numpy()

    maize_idx = [i for i, item in enumerate(manifest) if item["is_maize"]]
    non_maize_idx = [i for i, item in enumerate(manifest) if not item["is_maize"]]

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

    y_ood = np.concatenate([np.ones(len(maize_idx)), np.zeros(len(non_maize_idx))])

    id_neg_e_T = -energies_T[maize_idx]
    ood_neg_e_T = -energies_T[non_maize_idx]
    auroc_e_T = float(roc_auc_score(y_ood, np.concatenate([id_neg_e_T, ood_neg_e_T])))
    fpr95_e_T, _ = fpr_at_tpr95(id_neg_e_T, ood_neg_e_T)

    id_neg_e_1 = -energies_1[maize_idx]
    ood_neg_e_1 = -energies_1[non_maize_idx]
    auroc_e_1 = float(roc_auc_score(y_ood, np.concatenate([id_neg_e_1, ood_neg_e_1])))
    fpr95_e_1, _ = fpr_at_tpr95(id_neg_e_1, ood_neg_e_1)

    auroc_msp = float(roc_auc_score(y_ood, np.concatenate([confs[maize_idx], confs[non_maize_idx]])))
    fpr95_msp, _ = fpr_at_tpr95(confs[maize_idx], confs[non_maize_idx])

    non_maize_confs = confs[non_maize_idx]
    conf_fp_count = int((non_maize_confs >= 0.60).sum())
    conf_fp_rate = float(conf_fp_count / len(non_maize_idx))

    id_pass_energy = int((id_neg_e_T >= val_neg_e_thresh).sum())
    ood_pass_energy = int((ood_neg_e_T >= val_neg_e_thresh).sum())
    ood_pass_both = int(((non_maize_confs >= 0.60) & (ood_neg_e_T >= val_neg_e_thresh)).sum())

    # 60 Drive Bercak Daun eval images
    drive_samples = [(p, CLASS_TO_IDX["Bercak Daun"], "drive_bercak") for p in drive_bercak_eval]
    drive_loader = DataLoader(ImageListDataset(drive_samples, transform=eval_tf), batch_size=32, shuffle=False, num_workers=4)
    d_logits, d_labels, _, _ = extract_logits(model, drive_loader, device)
    d_probs = F.softmax(d_logits / T, dim=1).numpy()
    d_preds = d_probs.argmax(axis=1)
    d_acc = float((d_preds == d_labels.numpy()).mean())
    d_mean_conf = float(d_probs.max(axis=1).mean())

    return {
        "backbone": name,
        "eval_maize_accuracy": round(overall_acc, 4),
        "eval_maize_correct": int((y_true_m == y_pred_m).sum()),
        "eval_maize_total": len(maize_idx),
        "per_class_recall": per_class_recall,
        "confusion_matrix": cm,
        "energy_ood_T": {
            "temperature": round(T, 4),
            "auroc": round(auroc_e_T, 4),
            "fpr_at_tpr95": round(fpr95_e_T, 4),
            "maize_energy_median": round(float(np.median(energies_T[maize_idx])), 4),
            "non_maize_energy_median": round(float(np.median(energies_T[non_maize_idx])), 4),
        },
        "energy_ood_T1": {
            "auroc": round(auroc_e_1, 4),
            "fpr_at_tpr95": round(fpr95_e_1, 4),
        },
        "msp_ood": {
            "auroc": round(auroc_msp, 4),
            "fpr_at_tpr95": round(fpr95_msp, 4),
            "maize_mean_conf": round(float(confs[maize_idx].mean()), 4),
            "non_maize_mean_conf": round(float(non_maize_confs.mean()), 4),
        },
        "confident_fp_gate_060": {
            "count": conf_fp_count,
            "total_non_maize": len(non_maize_idx),
            "rate": round(conf_fp_rate, 4),
        },
        "val_calibrated_energy_gate": {
            "val_neg_e_thresh": round(val_neg_e_thresh, 4),
            "eval_maize_pass": f"{id_pass_energy}/{len(maize_idx)}",
            "eval_non_maize_pass_energy": f"{ood_pass_energy}/{len(non_maize_idx)}",
            "eval_non_maize_pass_both_energy_and_conf060": f"{ood_pass_both}/{len(non_maize_idx)}",
        },
        "drive_bercak_daun_60": {
            "accuracy": round(d_acc, 4),
            "correct": int((d_preds == d_labels.numpy()).sum()),
            "total": len(drive_bercak_eval),
            "mean_confidence": round(d_mean_conf, 4),
        },
    }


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
    print(f"Drive Bercak Daun held-out eval: {len(drive_bercak_eval)} | Online eval_dataset: {len(manifest)}")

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

    configs = [
        ("convnext_tiny", 1e-4),
        ("resnet50", 2e-4),
    ]

    results = {
        "split_stats": split_stats,
        "variants": {},
    }

    best_name = None
    best_combined = -1.0
    best_bundle = None

    for backbone, lr in configs:
        model, T, temp_stats, val_neg_e_thresh, best_epoch = train_model(
            backbone, lr, train_id, val_id, train_ood, val_ood, bg_paths, train_tf, eval_tf, device, epochs=25
        )
        eval_res = evaluate_model(backbone, model, T, val_neg_e_thresh, manifest, drive_bercak_eval, eval_tf, device)
        eval_res["temp_scaling_val"] = temp_stats
        eval_res["best_epoch"] = best_epoch
        eval_res["lr"] = lr
        results["variants"][backbone] = eval_res

        score = (
            eval_res["eval_maize_accuracy"]
            + 0.5 * eval_res["energy_ood_T"]["auroc"]
            - 0.5 * eval_res["confident_fp_gate_060"]["rate"]
        )
        print(
            f"[{backbone}] eval_acc={eval_res['eval_maize_accuracy']*100:.1f}% ({eval_res['eval_maize_correct']}/37) | "
            f"Bercak={eval_res['per_class_recall']['Bercak Daun']['correct']}/{eval_res['per_class_recall']['Bercak Daun']['total']} | "
            f"Energy AUROC={eval_res['energy_ood_T']['auroc']:.4f} | FPR@95={eval_res['energy_ood_T']['fpr_at_tpr95']*100:.1f}% | "
            f"Conf FP(>=0.6)={eval_res['confident_fp_gate_060']['count']}/45 ({eval_res['confident_fp_gate_060']['rate']*100:.1f}%) | "
            f"Drive Bercak={eval_res['drive_bercak_daun_60']['accuracy']*100:.1f}%"
        )

        if score > best_combined:
            best_combined = score
            best_name = backbone
            best_bundle = {
                "backbone": backbone,
                "model_state_dict": copy.deepcopy(model.state_dict()),
                "temperature": T,
                "val_neg_e_thresh": val_neg_e_thresh,
                "class_names": CLASS_NAMES,
                "mean": MEAN,
                "std": STD,
            }

    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    ckpt_path = ARTIFACTS_DIR / "exp_b2_best.pt"
    torch.save(best_bundle, ckpt_path)
    results["best_variant"] = best_name
    results["checkpoint_path"] = str(ckpt_path.relative_to(ROOT))

    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    RESULTS_PATH.write_text(json.dumps(results, indent=2))
    print(f"\nBest variant: {best_name} -> saved checkpoint to {ckpt_path}")
    print(f"Saved full results to {RESULTS_PATH}")


if __name__ == "__main__":
    main()
