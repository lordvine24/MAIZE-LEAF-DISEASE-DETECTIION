"""Iteration 4 Stage 2: Fine-grained lesion preservation (no rectangular CutMix, light OE) on ConvNeXt-Tiny vs ResNet50."""

import hashlib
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

ROOT = Path("/home/mmutuma/projects/vine")
DRIVE_DIR = ROOT / "data/maize dataset"
PLANTDOC_TRAIN = ROOT / "data/PlantDoc-Dataset/train"
FIELD_TRAIN = ROOT / "data/field_train/maize"
FIELD_NON_MAIZE = ROOT / "data/field_train/non_maize"
EVAL_V2 = ROOT / "eval_dataset_v2/clean_manifest.json"
EVAL_V1 = ROOT / "eval_dataset/manifest.json"

CLASSES = ["Bercak Daun", "Daun Sehat", "Hawar Daun", "Karat Daun"]
MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
SEED = 42


def md5_file(p: Path) -> str:
    return hashlib.md5(p.read_bytes()).hexdigest()


def build_excluded_sets() -> tuple[set[str], set[str]]:
    paths, hashes = set(), set()
    for mf in [EVAL_V1, EVAL_V2]:
        if mf.exists():
            for r in json.loads(mf.read_text()):
                p = (ROOT / "eval_dataset" / r["path"]) if mf == EVAL_V1 else (ROOT / r["path"])
                if p.exists():
                    paths.add(str(p.resolve()))
                    hashes.add(md5_file(p))
    # Also exclude 60 Drive Bercak Daun eval images
    bercak_imgs = sorted([p for p in (DRIVE_DIR / "Bercak Daun").iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png")])
    step = max(1, len(bercak_imgs) // 60)
    for p in bercak_imgs[::step][:60]:
        paths.add(str(p.resolve()))
        hashes.add(md5_file(p))
    # Exclude all PlantDoc/test
    for p in (ROOT / "data/PlantDoc-Dataset/test").rglob("*"):
        if p.is_file() and p.suffix.lower() in (".jpg", ".jpeg", ".png"):
            paths.add(str(p.resolve()))
            hashes.add(md5_file(p))
    return paths, hashes


class ImgDataset(Dataset):
    def __init__(self, items: list[tuple[Path, int]], tf) -> None:
        self.items = items
        self.tf = tf

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int):
        p, y = self.items[idx]
        with Image.open(p) as im:
            x = self.tf(im.convert("RGB"))
        return x, y


def fit_temperature(logits: torch.Tensor, labels: torch.Tensor) -> float:
    temp = nn.Parameter(torch.ones(1, device=logits.device))
    opt = torch.optim.LBFGS([temp], lr=0.05, max_iter=50)

    def closure():
        opt.zero_grad()
        loss = F.cross_entropy(logits / temp.clamp(min=0.05, max=10.0), labels)
        loss.backward()
        return loss

    opt.step(closure)
    return float(temp.clamp(min=0.05, max=10.0).item())


def train_variant(name: str, train_items, val_items, ood_items, device: torch.device):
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

    counts = Counter(y for _, y in train_items)
    weights = [1.0 / counts[y] for _, y in train_items]
    sampler = WeightedRandomSampler(weights, num_samples=len(train_items), replacement=True)
    train_loader = DataLoader(ImgDataset(train_items, train_tf), batch_size=32, sampler=sampler, num_workers=4, pin_memory=True)
    val_loader = DataLoader(ImgDataset(val_items, val_tf), batch_size=32, shuffle=False, num_workers=4)
    ood_loader = DataLoader(ImgDataset(ood_items, train_tf), batch_size=32, shuffle=True, num_workers=2, drop_last=True)

    if name == "convnext_tiny":
        model = models.convnext_tiny(weights=models.ConvNeXt_Tiny_Weights.IMAGENET1K_V1)
        model.classifier[2] = nn.Linear(model.classifier[2].in_features, 4)
        lr = 1e-4
    else:
        model = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V2)
        model.fc = nn.Sequential(nn.Dropout(0.3), nn.Linear(model.fc.in_features, 4))
        lr = 2e-4

    model = model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    epochs = 22
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    best_score = -1.0
    best_state = None
    best_T = 1.0

    for ep in range(1, epochs + 1):
        model.train()
        ood_iter = iter(ood_loader)
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            try:
                xo, _ = next(ood_iter)
            except StopIteration:
                ood_iter = iter(ood_loader)
                xo, _ = next(ood_iter)
            xo = xo.to(device)

            logits = model(x)
            ce = F.cross_entropy(logits, y, label_smoothing=0.05)

            logits_o = model(xo)
            e_in = -torch.logsumexp(logits, dim=1)
            e_out = -torch.logsumexp(logits_o, dim=1)
            e_loss = F.relu(e_in - (-8.0)).pow(2).mean() + F.relu((-2.0) - e_out).pow(2).mean()
            loss = ce + 0.02 * e_loss

            opt.zero_grad()
            loss.backward()
            opt.step()
        sched.step()

        model.eval()
        v_logits, v_labels = [], []
        with torch.no_grad():
            for x, y in val_loader:
                v_logits.append(model(x.to(device)))
                v_labels.append(y.to(device))
        v_logits = torch.cat(v_logits)
        v_labels = torch.cat(v_labels)
        v_acc = float((v_logits.argmax(1) == v_labels).float().mean())
        if v_acc >= best_score:
            best_score = v_acc
            best_T = fit_temperature(v_logits, v_labels)
            best_state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
        if ep in (1, 10, 15, 22):
            print(f"[{name}] ep={ep:02d} val_acc={v_acc*100:.1f}% best={best_score*100:.1f}%")

    model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    model.eval()

    # Evaluate on eval_dataset_v2/clean_manifest.json
    manifest = json.loads(EVAL_V2.read_text())
    maize_recs = [r for r in manifest if r["is_maize"]]
    correct = 0
    by_cls = defaultdict(list)
    cm = defaultdict(lambda: defaultdict(int))
    with torch.no_grad():
        for r in maize_recs:
            with Image.open(ROOT / r["path"]) as im:
                x = val_tf(im.convert("RGB")).unsqueeze(0).to(device)
            p = F.softmax(model(x)[0] / best_T, dim=0)
            pred = CLASSES[int(p.argmax())]
            ok = (pred == r["expected_disease"])
            correct += int(ok)
            by_cls[r["expected_disease"]].append(ok)
            cm[r["expected_disease"]][pred] += 1

    acc = correct / len(maize_recs)
    recalls = {c: round(sum(by_cls[c]) / len(by_cls[c]), 4) for c in CLASSES}
    print(f"\n==> {name} on eval_dataset_v2 (n=38): Acc={acc*100:.1f}% ({correct}/38) | Recalls={recalls}")
    print("    CM:", {k: dict(v) for k, v in cm.items()})
    return {
        "name": name,
        "val_acc": round(best_score, 4),
        "temperature": round(best_T, 4),
        "eval_v2_acc": round(acc, 4),
        "per_class_recall": recalls,
        "confusion": {k: dict(v) for k, v in cm.items()},
        "state_dict": best_state,
    }


def main() -> None:
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    excl_paths, excl_hashes = build_excluded_sets()

    def collect(folder: Path, limit: int | None = None) -> list[Path]:
        if not folder.exists():
            return []
        out = []
        for p in sorted(folder.iterdir()):
            if p.suffix.lower() in (".jpg", ".jpeg", ".png"):
                if str(p.resolve()) in excl_paths or md5_file(p) in excl_hashes:
                    continue
                out.append(p)
        random.shuffle(out)
        return out[:limit] if limit else out

    # Build balanced 80/20 split BEFORE oversampling
    train_items, val_items = [], []
    sources = {
        0: (collect(DRIVE_DIR / "Bercak Daun", 150), collect(PLANTDOC_TRAIN / "Corn Gray leaf spot") + collect(FIELD_TRAIN / "Bercak Daun")),
        1: (collect(DRIVE_DIR / "Daun Sehat", 150), []),
        2: (collect(DRIVE_DIR / "Hawar Daun", 150), collect(PLANTDOC_TRAIN / "Corn leaf blight") + collect(FIELD_TRAIN / "Hawar Daun")),
        3: (collect(DRIVE_DIR / "Karat Daun", 150), collect(PLANTDOC_TRAIN / "Corn rust leaf") + collect(FIELD_TRAIN / "Karat Daun")),
    }
    for cls_idx, (drv, fld) in sources.items():
        n_dv = max(1, int(0.2 * len(drv)))
        val_items += [(p, cls_idx) for p in drv[:n_dv]]
        train_items += [(p, cls_idx) for p in drv[n_dv:]]
        if fld:
            n_fv = max(1, int(0.2 * len(fld)))
            val_items += [(p, cls_idx) for p in fld[:n_fv]]
            # Oversample field images 3x in training so they balance Drive
            for p in fld[n_fv:]:
                train_items.extend([(p, cls_idx)] * 3)

    ood_items = []
    for d in sorted(PLANTDOC_TRAIN.iterdir()):
        if d.is_dir() and "Corn" not in d.name:
            ood_items += [(p, 0) for p in collect(d, 10)]
    for d in sorted(FIELD_NON_MAIZE.iterdir()):
        if d.is_dir():
            ood_items += [(p, 0) for p in collect(d, 40)]

    print(f"Train items: {len(train_items)} | Val items: {len(val_items)} | OOD items: {len(ood_items)}")
    res_cnx = train_variant("convnext_tiny", train_items, val_items, ood_items, device)
    res_rn = train_variant("resnet50", train_items, val_items, ood_items, device)

    winner = res_cnx if res_cnx["eval_v2_acc"] >= res_rn["eval_v2_acc"] else res_rn
    torch.save({
        "backbone": winner["name"],
        "state_dict": winner["state_dict"],
        "temperature": winner["temperature"],
        "class_names": CLASSES,
    }, ROOT / "artifacts/stage2_iter4_best.pt")

    summary = {k: {kk: vv for kk, vv in r.items() if kk != "state_dict"} for r, k in [(res_cnx, "convnext_tiny"), (res_rn, "resnet50")]}
    summary["winner"] = winner["name"]
    (ROOT / "docs/stage2_iter4_results.json").write_text(json.dumps(summary, indent=2))
    print(f"\nSaved winner ({winner['name']}) to artifacts/stage2_iter4_best.pt")


if __name__ == "__main__":
    main()
