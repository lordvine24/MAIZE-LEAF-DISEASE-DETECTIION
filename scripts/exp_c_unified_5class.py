"""Experiment C: Unified 5-Class Cosine + SupCon Classifier with Domain Randomization.

Trains a single EfficientNet-B0 with an L2-normalized 256-d projection head and
Cosine-normalized 5-class classifier (scale=16.0) on:
  - Balanced Drive dataset (data/maize dataset/, capped per class, excluding 60 eval Bercak Daun)
  - Field Maize training set (data/field_train/maize/)
  - Field Non-Maize training set (data/field_train/non_maize/)
  - Non-Maize Alstonia leaves (data/non_maize/)

Strictly NEVER trains or validates on eval_dataset/.
Fits Temperature Scaling on the held-out validation split, then evaluates on:
  1. eval_dataset/manifest.json (82 curated real-world images: 37 Maize, 45 Non-Maize)
  2. 60 held-out Drive Bercak Daun images
"""

import json
import random
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from scipy.optimize import minimize_scalar
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from torchvision import models, transforms

ROOT = Path("/home/mmutuma/projects/vine")
DRIVE_DIR = ROOT / "data/maize dataset"
FIELD_MAIZE_DIR = ROOT / "data/field_train/maize"
FIELD_NON_MAIZE_DIR = ROOT / "data/field_train/non_maize"
EXTRA_NON_MAIZE_DIR = ROOT / "data/non_maize"
EVAL_MANIFEST = ROOT / "eval_dataset/manifest.json"

ARTIFACT_PATH = ROOT / "artifacts/exp_c_best.pt"
RESULTS_PATH = ROOT / "docs/exp_c_results.json"

MAIZE_CLASSES = ["Bercak Daun", "Daun Sehat", "Hawar Daun", "Karat Daun"]
ALL_CLASSES = MAIZE_CLASSES + ["Non-Maize"]
CLASS_TO_IDX = {name: i for i, name in enumerate(ALL_CLASSES)}

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp"}
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

SEED = 42
DRIVE_CAP_PER_CLASS = 85
VAL_RATIO = 0.20
BATCH_SIZE = 32
EPOCHS = 25
COSINE_SCALE = 16.0
SUPCON_WEIGHT = 0.25
SUPCON_TEMP = 0.1


def set_seed(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def list_images(directory: Path, recursive: bool = False) -> list[Path]:
    it = directory.rglob("*") if recursive else directory.iterdir()
    return sorted([p for p in it if p.is_file() and p.suffix.lower() in IMAGE_EXTS])


def get_drive_bercak_eval_sample() -> list[Path]:
    """Exact 60-image evenly spaced sample from Drive Bercak Daun matching evaluate_pipeline.py."""
    imgs = list_images(DRIVE_DIR / "Bercak Daun", recursive=False)
    step = max(1, len(imgs) // 60)
    return imgs[::step][:60]


def build_datasets_records() -> tuple[list[dict], list[dict], list[Path]]:
    """Build stratified train/val records with zero leakage from eval_dataset or Drive eval."""
    rng = random.Random(SEED)
    drive_eval_paths = get_drive_bercak_eval_sample()
    drive_eval_set = {p.resolve() for p in drive_eval_paths}

    all_records: list[dict] = []

    # 1. Balanced Drive maize dataset (exclude the 60 eval Bercak Daun images)
    for cls_name in MAIZE_CLASSES:
        imgs = [
            p for p in list_images(DRIVE_DIR / cls_name)
            if p.resolve() not in drive_eval_set
        ]
        rng.shuffle(imgs)
        capped = imgs[:DRIVE_CAP_PER_CLASS]
        for p in capped:
            all_records.append({
                "path": p,
                "label": CLASS_TO_IDX[cls_name],
                "class_name": cls_name,
                "source": "drive",
                "sample_weight": 1.0,
            })

    # 2. Field train maize
    for cls_name in MAIZE_CLASSES:
        imgs = list_images(FIELD_MAIZE_DIR / cls_name)
        for p in imgs:
            all_records.append({
                "path": p,
                "label": CLASS_TO_IDX[cls_name],
                "class_name": cls_name,
                "source": "field_maize",
                "sample_weight": 2.0,
            })

    # 3. Field train non-maize
    for sub in sorted(FIELD_NON_MAIZE_DIR.iterdir()):
        if not sub.is_dir():
            continue
        imgs = list_images(sub)
        for p in imgs:
            all_records.append({
                "path": p,
                "label": CLASS_TO_IDX["Non-Maize"],
                "class_name": "Non-Maize",
                "source": f"field_non_maize_{sub.name}",
                "sample_weight": 1.5,
            })

    # 4. Extra non-maize (Alstonia Scholaris)
    extra_imgs = list_images(EXTRA_NON_MAIZE_DIR, recursive=True)
    for p in extra_imgs:
        all_records.append({
            "path": p,
            "label": CLASS_TO_IDX["Non-Maize"],
            "class_name": "Non-Maize",
            "source": "alstonia",
            "sample_weight": 0.75,
        })

    # Stratified split by (label, source)
    groups = defaultdict(list)
    for rec in all_records:
        groups[(rec["label"], rec["source"])].append(rec)

    train_records, val_records = [], []
    for key in sorted(groups.keys()):
        items = groups[key]
        rng.shuffle(items)
        n_val = max(1, int(round(len(items) * VAL_RATIO))) if len(items) >= 5 else 0
        val_records.extend(items[:n_val])
        train_records.extend(items[n_val:])

    # Safety check: no eval_dataset paths in train or val
    eval_root = (ROOT / "eval_dataset").resolve()
    for rec in train_records + val_records:
        rp = rec["path"].resolve()
        assert eval_root not in rp.parents, f"Leakage detected: {rp}"
        assert rp not in drive_eval_set, f"Drive eval leakage detected: {rp}"

    return train_records, val_records, drive_eval_paths


class ImageRecordDataset(Dataset):
    def __init__(self, records: list[dict], transform: transforms.Compose) -> None:
        self.records = records
        self.transform = transform

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int]:
        rec = self.records[idx]
        with Image.open(rec["path"]) as im:
            im = im.convert("RGB")
            x = self.transform(im)
        return x, rec["label"]


class CosineClassifier(nn.Module):
    def __init__(self, in_features: int, num_classes: int, scale: float = 16.0) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.empty(num_classes, in_features))
        nn.init.xavier_uniform_(self.weight)
        self.scale = scale

    def forward(self, features: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        feat_norm = F.normalize(features, p=2, dim=1)
        w_norm = F.normalize(self.weight, p=2, dim=1)
        logits = self.scale * F.linear(feat_norm, w_norm)
        return logits, feat_norm


class UnifiedCosineModel(nn.Module):
    def __init__(self, num_classes: int = 5, proj_dim: int = 256, scale: float = 16.0) -> None:
        super().__init__()
        backbone = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.DEFAULT)
        in_features = backbone.classifier[1].in_features
        backbone.classifier = nn.Identity()
        self.backbone = backbone
        self.proj = nn.Sequential(
            nn.Dropout(p=0.3),
            nn.Linear(in_features, proj_dim, bias=False),
            nn.BatchNorm1d(proj_dim),
        )
        self.head = CosineClassifier(proj_dim, num_classes=num_classes, scale=scale)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.backbone(x)
        z = self.proj(h)
        return self.head(z)


def supcon_loss(features: torch.Tensor, labels: torch.Tensor, temperature: float = 0.1) -> torch.Tensor:
    """Supervised Contrastive Loss on L2-normalized features."""
    device = features.device
    batch_size = features.shape[0]
    if batch_size < 2:
        return torch.tensor(0.0, device=device)

    sim = torch.matmul(features, features.T) / temperature
    # Numerical stability
    sim_max, _ = torch.max(sim, dim=1, keepdim=True)
    logits = sim - sim_max.detach()

    labels = labels.contiguous().view(-1, 1)
    mask_pos = torch.eq(labels, labels.T).float().to(device)
    logits_mask = torch.ones_like(mask_pos) - torch.eye(batch_size, device=device)
    mask_pos = mask_pos * logits_mask

    exp_logits = torch.exp(logits) * logits_mask
    log_prob = logits - torch.log(exp_logits.sum(1, keepdim=True) + 1e-8)

    pos_per_row = mask_pos.sum(1)
    valid = pos_per_row > 0
    if not valid.any():
        return torch.tensor(0.0, device=device)

    mean_log_prob_pos = (mask_pos[valid] * log_prob[valid]).sum(1) / pos_per_row[valid]
    return -mean_log_prob_pos.mean()


def make_sampler(records: list[dict]) -> WeightedRandomSampler:
    class_counts = Counter(r["label"] for r in records)
    weights = []
    for r in records:
        cls_w = 1.0 / class_counts[r["label"]]
        weights.append(cls_w * r["sample_weight"])
    return WeightedRandomSampler(weights, num_samples=len(records), replacement=True)


@torch.no_grad()
def collect_logits(model: nn.Module, loader: DataLoader, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    model.eval()
    all_logits, all_labels = [], []
    for x, y in loader:
        x = x.to(device)
        logits, _ = model(x)
        all_logits.append(logits.cpu())
        all_labels.append(y)
    return torch.cat(all_logits, dim=0), torch.cat(all_labels, dim=0)


def fit_temperature(logits: torch.Tensor, labels: torch.Tensor) -> float:
    def nll(temp: float) -> float:
        return float(F.cross_entropy(logits / temp, labels).item())

    res = minimize_scalar(nll, bounds=(0.1, 10.0), method="bounded")
    return float(res.x)


@torch.no_grad()
def predict_paths(
    model: nn.Module,
    paths: list[Path],
    transform: transforms.Compose,
    device: torch.device,
    temperature: float,
) -> list[dict]:
    model.eval()
    results = []
    for p in paths:
        with Image.open(p) as im:
            x = transform(im.convert("RGB")).unsqueeze(0).to(device)
        logits, _ = model(x)
        scaled = logits[0] / temperature
        probs = F.softmax(scaled, dim=0).cpu().numpy()
        raw_probs = F.softmax(logits[0], dim=0).cpu().numpy()

        p_non_maize = float(probs[4])
        p_maize = float(1.0 - p_non_maize)
        pred_5_idx = int(np.argmax(probs))
        pred_is_maize = pred_5_idx != 4

        maize_probs = probs[:4]
        pred_disease_idx = int(np.argmax(maize_probs))
        disease_cond_conf = float(maize_probs[pred_disease_idx] / max(float(maize_probs.sum()), 1e-8))

        results.append({
            "pred_5_idx": pred_5_idx,
            "pred_5_class": ALL_CLASSES[pred_5_idx],
            "pred_is_maize": bool(pred_is_maize),
            "p_maize": round(p_maize, 4),
            "p_non_maize": round(p_non_maize, 4),
            "pred_disease": MAIZE_CLASSES[pred_disease_idx],
            "max_maize_prob": round(float(maize_probs[pred_disease_idx]), 4),
            "disease_cond_conf": round(disease_cond_conf, 4),
            "probs": {ALL_CLASSES[i]: round(float(probs[i]), 4) for i in range(5)},
            "raw_probs": {ALL_CLASSES[i]: round(float(raw_probs[i]), 4) for i in range(5)},
        })
    return results


def summarize_eval(records: list[dict], title: str) -> dict:
    tp = sum(1 for r in records if r["is_maize"] and r["pred_is_maize"])
    fn = sum(1 for r in records if r["is_maize"] and not r["pred_is_maize"])
    fp = sum(1 for r in records if not r["is_maize"] and r["pred_is_maize"])
    tn = sum(1 for r in records if not r["is_maize"] and not r["pred_is_maize"])

    total = len(records)
    maize_total = tp + fn
    non_maize_total = fp + tn

    stage1_acc = (tp + tn) / total if total else 0.0
    maize_tpr = tp / maize_total if maize_total else 0.0
    non_maize_fpr = fp / non_maize_total if non_maize_total else 0.0
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    f1 = (2 * precision * maize_tpr / (precision + maize_tpr)) if (precision + maize_tpr) else 0.0

    # Confident FP rate: non-maize predicted as maize with max_maize_prob >= 0.60 (or p_maize >= 0.60)
    non_maize_recs = [r for r in records if not r["is_maize"]]
    conf_fp_max60 = sum(1 for r in non_maize_recs if r["pred_is_maize"] and r["max_maize_prob"] >= 0.60)
    conf_fp_pmaize60 = sum(1 for r in non_maize_recs if r["pred_is_maize"] and r["p_maize"] >= 0.60)

    # Maize 4-class disease accuracy
    maize_recs = [r for r in records if r["is_maize"] and r["expected_disease"]]
    s2_correct_all = sum(1 for r in maize_recs if r["pred_disease"] == r["expected_disease"])
    s2_correct_e2e = sum(1 for r in maize_recs if r["pred_is_maize"] and r["pred_disease"] == r["expected_disease"])

    per_class_recall = {}
    cm = defaultdict(lambda: defaultdict(int))
    for r in maize_recs:
        cm[r["expected_disease"]][r["pred_5_class"]] += 1
    for cls_name in MAIZE_CLASSES:
        cls_items = [r for r in maize_recs if r["expected_disease"] == cls_name]
        if cls_items:
            per_class_recall[cls_name] = {
                "n": len(cls_items),
                "stage1_tpr": round(sum(1 for r in cls_items if r["pred_is_maize"]) / len(cls_items), 4),
                "disease_only_recall": round(sum(1 for r in cls_items if r["pred_disease"] == cls_name) / len(cls_items), 4),
                "e2e_recall": round(sum(1 for r in cls_items if r["pred_is_maize"] and r["pred_disease"] == cls_name) / len(cls_items), 4),
            }

    # Threshold sweep on p_maize
    sweep = []
    for th in [0.3, 0.4, 0.5, 0.6, 0.7, 0.8]:
        s_tp = sum(1 for r in records if r["is_maize"] and r["p_maize"] >= th)
        s_fp = sum(1 for r in records if not r["is_maize"] and r["p_maize"] >= th)
        s_acc = (s_tp + (non_maize_total - s_fp)) / total if total else 0.0
        s_tpr = s_tp / maize_total if maize_total else 0.0
        s_fpr = s_fp / non_maize_total if non_maize_total else 0.0
        sweep.append({
            "threshold": th,
            "acc": round(s_acc, 4),
            "tpr": round(s_tpr, 4),
            "fpr": round(s_fpr, 4),
        })

    by_cat = defaultdict(list)
    for r in records:
        by_cat[r["category"]].append(r)
    cat_summary = {}
    for cat, items in sorted(by_cat.items()):
        expected = items[0]["expected_disease"]
        cat_summary[cat] = {
            "count": len(items),
            "is_maize": items[0]["is_maize"],
            "pred_maize": sum(1 for x in items if x["pred_is_maize"]),
            "conf_ge_0.60_max_maize": sum(1 for x in items if x["pred_is_maize"] and x["max_maize_prob"] >= 0.60),
            "mean_p_maize": round(float(np.mean([x["p_maize"] for x in items])), 4),
            "disease_only_correct": sum(1 for x in items if expected and x["pred_disease"] == expected) if expected else None,
            "e2e_correct": sum(1 for x in items if expected and x["pred_is_maize"] and x["pred_disease"] == expected) if expected else None,
            "pred_distribution": dict(Counter(x["pred_5_class"] for x in items)),
        }

    print(f"\n================ {title} ================")
    print(f"Total: {total} | Maize: {maize_total} | Non-Maize: {non_maize_total}")
    print(f"Stage 1 (argmax != Non-Maize): TP={tp}, FN={fn}, FP={fp}, TN={tn}")
    print(f"  Acc={stage1_acc*100:.2f}% | Maize TPR={maize_tpr*100:.2f}% | Non-Maize FPR={non_maize_fpr*100:.2f}% | Prec={precision*100:.2f}% | F1={f1*100:.2f}%")
    if non_maize_total:
        print(f"  Confident FP (>=0.60): max_maize_prob={conf_fp_max60}/{non_maize_total} ({conf_fp_max60/non_maize_total*100:.2f}%), p_maize={conf_fp_pmaize60}/{non_maize_total} ({conf_fp_pmaize60/non_maize_total*100:.2f}%)")
    if maize_recs:
        print(f"Stage 2 (4-class on Maize, n={len(maize_recs)}):")
        print(f"  Disease-only Acc = {s2_correct_all}/{len(maize_recs)} ({s2_correct_all/len(maize_recs)*100:.2f}%)")
        print(f"  End-to-End Acc   = {s2_correct_e2e}/{len(maize_recs)} ({s2_correct_e2e/len(maize_recs)*100:.2f}%)")
        for cls_name, stats in per_class_recall.items():
            print(f"    {cls_name:<12} (n={stats['n']:2d}): S1_TPR={stats['stage1_tpr']*100:5.1f}% | Disease_Rec={stats['disease_only_recall']*100:5.1f}% | E2E_Rec={stats['e2e_recall']*100:5.1f}%")
    if maize_total and non_maize_total:
        print("  p_maize threshold sweep:")
        for s in sweep:
            print(f"    th={s['threshold']:.1f}: Acc={s['acc']*100:5.1f}% | TPR={s['tpr']*100:5.1f}% | FPR={s['fpr']*100:5.1f}%")
    print("  By category:")
    for cat, cs in cat_summary.items():
        extra = ""
        if cs["disease_only_correct"] is not None:
            extra = f" | Dis={cs['disease_only_correct']}/{cs['count']} | E2E={cs['e2e_correct']}/{cs['count']}"
        print(f"    {cat:<26} n={cs['count']:2d} | pred_maize={cs['pred_maize']:2d} | conf>=0.6={cs['conf_ge_0.60_max_maize']:2d} | mean_p_maize={cs['mean_p_maize']*100:5.1f}%{extra}")

    return {
        "total": total,
        "tp": tp,
        "fn": fn,
        "fp": fp,
        "tn": tn,
        "stage1_accuracy": round(stage1_acc, 4),
        "maize_tpr": round(maize_tpr, 4),
        "non_maize_fpr": round(non_maize_fpr, 4),
        "precision": round(precision, 4),
        "f1": round(f1, 4),
        "confident_fp_max_maize_ge_0.6": conf_fp_max60,
        "confident_fp_p_maize_ge_0.6": conf_fp_pmaize60,
        "confident_fp_rate_max_maize_ge_0.6": round(conf_fp_max60 / non_maize_total, 4) if non_maize_total else None,
        "confident_fp_rate_p_maize_ge_0.6": round(conf_fp_pmaize60 / non_maize_total, 4) if non_maize_total else None,
        "maize_4class_acc_disease_only": round(s2_correct_all / len(maize_recs), 4) if maize_recs else None,
        "maize_4class_acc_e2e": round(s2_correct_e2e / len(maize_recs), 4) if maize_recs else None,
        "per_class_recall": per_class_recall,
        "confusion_matrix_5class": {k: dict(v) for k, v in cm.items()},
        "threshold_sweep": sweep,
        "by_category": cat_summary,
    }


def main() -> None:
    set_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    train_records, val_records, drive_eval_paths = build_datasets_records()
    print(f"Train samples: {len(train_records)} | Val samples: {len(val_records)} | Drive Bercak eval: {len(drive_eval_paths)}")
    print("Train class dist:", dict(Counter(r["class_name"] for r in train_records)))
    print("Val class dist  :", dict(Counter(r["class_name"] for r in val_records)))

    train_tf = transforms.Compose([
        transforms.RandomResizedCrop(224, scale=(0.40, 1.0), ratio=(0.75, 1.33)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomVerticalFlip(p=0.3),
        transforms.RandomRotation(degrees=25),
        transforms.RandomPerspective(distortion_scale=0.2, p=0.3),
        transforms.ColorJitter(brightness=0.35, contrast=0.35, saturation=0.35, hue=0.08),
        transforms.RandomApply([transforms.GaussianBlur(kernel_size=5, sigma=(0.1, 2.0))], p=0.25),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        transforms.RandomErasing(p=0.2, scale=(0.02, 0.15)),
    ])
    eval_tf = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])

    train_ds = ImageRecordDataset(train_records, train_tf)
    val_ds = ImageRecordDataset(val_records, eval_tf)

    train_loader = DataLoader(
        train_ds,
        batch_size=BATCH_SIZE,
        sampler=make_sampler(train_records),
        num_workers=4,
        pin_memory=True,
        drop_last=True,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=4,
        pin_memory=True,
    )

    model = UnifiedCosineModel(num_classes=5, proj_dim=256, scale=COSINE_SCALE).to(device)
    ce_criterion = nn.CrossEntropyLoss(label_smoothing=0.05)
    optimizer = torch.optim.AdamW([
        {"params": model.backbone.parameters(), "lr": 2e-4},
        {"params": model.proj.parameters(), "lr": 1e-3},
        {"params": model.head.parameters(), "lr": 1e-3},
    ], weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS, eta_min=1e-6)

    ARTIFACT_PATH.parent.mkdir(parents=True, exist_ok=True)
    best_val_f1 = -1.0
    best_epoch = -1

    for epoch in range(1, EPOCHS + 1):
        model.train()
        total_loss = 0.0
        n_batches = 0
        for x, y in train_loader:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            optimizer.zero_grad()
            logits, feat_norm = model(x)
            loss_ce = ce_criterion(logits, y)
            loss_sc = supcon_loss(feat_norm, y, temperature=SUPCON_TEMP)
            loss = loss_ce + SUPCON_WEIGHT * loss_sc
            loss.backward()
            optimizer.step()
            total_loss += float(loss.item())
            n_batches += 1
        scheduler.step()

        val_logits, val_labels = collect_logits(model, val_loader, device)
        val_preds = val_logits.argmax(dim=1).numpy()
        val_y = val_labels.numpy()
        val_acc = float((val_preds == val_y).mean())
        val_f1 = float(f1_score(val_y, val_preds, average="macro"))

        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            best_epoch = epoch
            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "val_acc": val_acc,
                "val_macro_f1": val_f1,
                "classes": ALL_CLASSES,
                "cosine_scale": COSINE_SCALE,
            }, ARTIFACT_PATH)

        if epoch % 5 == 0 or epoch == 1 or epoch == EPOCHS:
            print(f"Epoch {epoch:02d}/{EPOCHS:02d} | train_loss={total_loss/n_batches:.4f} | val_acc={val_acc*100:.2f}% | val_macro_f1={val_f1:.4f} | best_f1={best_val_f1:.4f} (ep {best_epoch})")

    # Load best checkpoint and fit Temperature Scaling on held-out validation split
    ckpt = torch.load(ARTIFACT_PATH, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    val_logits, val_labels = collect_logits(model, val_loader, device)
    nll_before = float(F.cross_entropy(val_logits, val_labels).item())
    temperature = fit_temperature(val_logits, val_labels)
    nll_after = float(F.cross_entropy(val_logits / temperature, val_labels).item())
    print(f"\nTemperature Scaling on Val: T={temperature:.4f} | NLL {nll_before:.4f} -> {nll_after:.4f}")

    ckpt["temperature"] = temperature
    ckpt["val_nll_before"] = nll_before
    ckpt["val_nll_after"] = nll_after
    torch.save(ckpt, ARTIFACT_PATH)

    # Evaluate on eval_dataset/manifest.json
    manifest = json.loads(EVAL_MANIFEST.read_text())
    eval_paths = [ROOT / "eval_dataset" / item["path"] for item in manifest]
    eval_preds = predict_paths(model, eval_paths, eval_tf, device, temperature)
    online_records = [{**item, **pred} for item, pred in zip(manifest, eval_preds)]
    online_summary = summarize_eval(online_records, "EXP C: CURATED ONLINE TEST SET (n=82)")

    # Evaluate on 60 Drive Bercak Daun images
    drive_preds = predict_paths(model, drive_eval_paths, eval_tf, device, temperature)
    drive_records = [
        {
            "category": "drive_Bercak Daun",
            "is_maize": True,
            "expected_disease": "Bercak Daun",
            "path": str(p.relative_to(ROOT)),
            **pred,
        }
        for p, pred in zip(drive_eval_paths, drive_preds)
    ]
    drive_summary = summarize_eval(drive_records, "EXP C: DRIVE BERCAK DAUN SAMPLE (n=60)")

    results = {
        "experiment": "Exp C: Unified 5-Class Cosine/SupCon Classifier",
        "backbone": "efficientnet_b0",
        "cosine_scale": COSINE_SCALE,
        "supcon_weight": SUPCON_WEIGHT,
        "best_epoch": best_epoch,
        "val_acc": round(float(ckpt["val_acc"]), 4),
        "val_macro_f1": round(float(ckpt["val_macro_f1"]), 4),
        "temperature": round(temperature, 4),
        "val_nll_before": round(nll_before, 4),
        "val_nll_after": round(nll_after, 4),
        "train_count": len(train_records),
        "val_count": len(val_records),
        "online_summary": online_summary,
        "drive_bercak_summary": drive_summary,
        "online_records": online_records,
        "drive_bercak_records": drive_records,
    }
    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    RESULTS_PATH.write_text(json.dumps(results, indent=2))
    print(f"\nSaved best weights to {ARTIFACT_PATH}")
    print(f"Saved full results to {RESULTS_PATH}")


if __name__ == "__main__":
    main()
