"""Iteration 5 Stage 2: ConvNeXt-Tiny (frozen early blocks + differential LR + Cosine head) + CutMix ONLY on Drive images."""

import json
import random
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from torchvision import models, transforms

from scripts.train_stage2_iter4 import build_excluded_sets, fit_temperature, md5_file

ROOT = Path("/home/mmutuma/projects/vine")
DRIVE_DIR = ROOT / "data/maize dataset"
PLANTDOC_TRAIN = ROOT / "data/PlantDoc-Dataset/train"
FIELD_TRAIN = ROOT / "data/field_train/maize"
FIELD_NON_MAIZE = ROOT / "data/field_train/non_maize"
EVAL_V2 = ROOT / "eval_dataset_v2/clean_manifest.json"

CLASSES = ["Bercak Daun", "Daun Sehat", "Hawar Daun", "Karat Daun"]
MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
SEED = 42


class ConvNeXt4Cosine(nn.Module):
    def __init__(self, scale: float = 16.0, dropout: float = 0.25) -> None:
        super().__init__()
        bb = models.convnext_tiny(weights=models.ConvNeXt_Tiny_Weights.IMAGENET1K_V1)
        self.features = bb.features
        self.avgpool = bb.avgpool
        self.norm = bb.classifier[0]
        self.flatten = nn.Flatten(1)
        self.drop = nn.Dropout(dropout)
        self.weight = nn.Parameter(torch.randn(4, 768) * 0.02)
        self.scale = nn.Parameter(torch.tensor(scale))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.drop(self.flatten(self.norm(self.avgpool(self.features(x)))))
        return self.scale * (F.normalize(x, dim=1) @ F.normalize(self.weight, dim=1).t())


class DomainBridgedDataset(Dataset):
    def __init__(self, items: list[tuple[Path, int, bool]], bg_paths: list[Path], tf, cutmix_p: float = 0.45) -> None:
        self.items = items
        self.bg_paths = bg_paths
        self.tf = tf
        self.cutmix_p = cutmix_p

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int):
        p, y, is_drive = self.items[idx]
        with Image.open(p) as im:
            im = im.convert("RGB")
        if is_drive and self.bg_paths and random.random() < self.cutmix_p:
            bg_p = random.choice(self.bg_paths)
            with Image.open(bg_p) as bg:
                bg = bg.convert("RGB").resize((256, 256), Image.BILINEAR)
            im_r = im.resize((256, 256), Image.BILINEAR)
            frac = random.uniform(0.55, 0.82)
            cw, ch = int(256 * frac), int(256 * frac)
            sx, sy = random.randint(0, 256 - cw), random.randint(0, 256 - ch)
            dx, dy = random.randint(0, 256 - cw), random.randint(0, 256 - ch)
            bg.paste(im_r.crop((sx, sy, sx + cw, sy + ch)), (dx, dy))
            im = bg
        return self.tf(im), y


def main() -> None:
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    excl_paths, excl_hashes = build_excluded_sets()

    def collect(folder: Path, limit: int | None = None) -> list[Path]:
        if not folder.exists():
            return []
        out = [p for p in sorted(folder.iterdir()) if p.suffix.lower() in (".jpg", ".jpeg", ".png") and str(p.resolve()) not in excl_paths and md5_file(p) not in excl_hashes]
        random.shuffle(out)
        return out[:limit] if limit else out

    train_items, val_items = [], []
    sources = {
        0: (collect(DRIVE_DIR / "Bercak Daun", 150), collect(PLANTDOC_TRAIN / "Corn Gray leaf spot") + collect(FIELD_TRAIN / "Bercak Daun")),
        1: (collect(DRIVE_DIR / "Daun Sehat", 150), []),
        2: (collect(DRIVE_DIR / "Hawar Daun", 150), collect(PLANTDOC_TRAIN / "Corn leaf blight") + collect(FIELD_TRAIN / "Hawar Daun")),
        3: (collect(DRIVE_DIR / "Karat Daun", 150), collect(PLANTDOC_TRAIN / "Corn rust leaf") + collect(FIELD_TRAIN / "Karat Daun")),
    }
    for cls_idx, (drv, fld) in sources.items():
        n_dv = max(1, int(0.2 * len(drv)))
        val_items += [(p, cls_idx, True) for p in drv[:n_dv]]
        train_items += [(p, cls_idx, True) for p in drv[n_dv:]]
        if fld:
            n_fv = max(1, int(0.2 * len(fld)))
            val_items += [(p, cls_idx, False) for p in fld[:n_fv]]
            for p in fld[n_fv:]:
                train_items.extend([(p, cls_idx, False)] * 3)

    bg_paths = []
    for d in sorted(FIELD_NON_MAIZE.iterdir()):
        if d.is_dir():
            bg_paths += collect(d, 50)

    train_tf = transforms.Compose([
        transforms.RandomResizedCrop(224, scale=(0.6, 1.0), ratio=(0.85, 1.15)),
        transforms.RandomHorizontalFlip(0.5),
        transforms.RandomVerticalFlip(0.5),
        transforms.RandomRotation(25),
        transforms.ColorJitter(brightness=0.25, contrast=0.25, saturation=0.2, hue=0.03),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])
    val_tf = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])

    counts = Counter(y for _, y, _ in train_items)
    weights = [1.0 / counts[y] for _, y, _ in train_items]
    sampler = WeightedRandomSampler(weights, num_samples=len(train_items), replacement=True)
    train_loader = DataLoader(DomainBridgedDataset(train_items, bg_paths, train_tf), batch_size=32, sampler=sampler, num_workers=4, pin_memory=True)
    val_loader = DataLoader(DomainBridgedDataset(val_items, [], val_tf, cutmix_p=0.0), batch_size=32, shuffle=False, num_workers=4)

    model = ConvNeXt4Cosine().to(device)
    for i in range(5):
        for p in model.features[i].parameters():
            p.requires_grad = False
    bb_params = [p for i in range(5, len(model.features)) for p in model.features[i].parameters() if p.requires_grad]
    head_params = list(model.norm.parameters()) + [model.weight, model.scale]
    opt = torch.optim.AdamW([{"params": bb_params, "lr": 3e-5}, {"params": head_params, "lr": 4e-4}], weight_decay=0.05)
    epochs = 22
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    best_score, best_state, best_T = -1.0, None, 1.0
    for ep in range(1, epochs + 1):
        model.train()
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            loss = F.cross_entropy(model(x), y, label_smoothing=0.05)
            opt.zero_grad(); loss.backward(); opt.step()
        sched.step()
        model.eval()
        vl, vy = [], []
        with torch.no_grad():
            for x, y in val_loader:
                vl.append(model(x.to(device))); vy.append(y.to(device))
        vl, vy = torch.cat(vl), torch.cat(vy)
        vacc = float((vl.argmax(1) == vy).float().mean())
        if vacc >= best_score:
            best_score = vacc
            best_T = fit_temperature(vl, vy)
            best_state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
        if ep in (1, 10, 15, 22):
            print(f"[iter5_convnext_cosine] ep={ep:02d} val_acc={vacc*100:.1f}% best={best_score*100:.1f}%")

    model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    model.eval()
    manifest = json.loads(EVAL_V2.read_text())
    maize_recs = [r for r in manifest if r["is_maize"]]
    correct = 0
    by_cls = defaultdict(list)
    cm = defaultdict(lambda: defaultdict(int))
    with torch.no_grad():
        for r in maize_recs:
            with Image.open(ROOT / r["path"]) as im:
                x = val_tf(im.convert("RGB")).unsqueeze(0).to(device)
            pred = CLASSES[int(F.softmax(model(x)[0] / best_T, dim=0).argmax())]
            ok = pred == r["expected_disease"]
            correct += int(ok)
            by_cls[r["expected_disease"]].append(ok)
            cm[r["expected_disease"]][pred] += 1

    acc = correct / len(maize_recs)
    recalls = {c: round(sum(by_cls[c]) / len(by_cls[c]), 4) for c in CLASSES}
    print(f"\n==> iter5_convnext_cosine on eval_dataset_v2 (n=38): Acc={acc*100:.1f}% ({correct}/38) | Recalls={recalls}")
    print("    CM:", {k: dict(v) for k, v in cm.items()})

    torch.save({"state_dict": best_state, "temperature": best_T, "class_names": CLASSES}, ROOT / "artifacts/stage2_iter5_best.pt")
    (ROOT / "docs/stage2_iter5_results.json").write_text(json.dumps({
        "val_acc": round(best_score, 4),
        "temperature": round(best_T, 4),
        "eval_v2_acc": round(acc, 4),
        "per_class_recall": recalls,
        "confusion": {k: dict(v) for k, v in cm.items()},
    }, indent=2))


if __name__ == "__main__":
    main()
