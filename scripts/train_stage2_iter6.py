"""Iteration 6 Stage 2: EfficientNet-V2-S vs ResNet50 with clean field Daun Sehat, selective Drive CutMix, light OE, and 2x-flip TTA."""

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


class SelectiveCutMixDataset(Dataset):
    def __init__(self, items: list[tuple[Path, int, bool]], bg_paths: list[Path], tf, cutmix_p: float = 0.40) -> None:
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
            frac = random.uniform(0.55, 0.85)
            cw, ch = int(256 * frac), int(256 * frac)
            sx, sy = random.randint(0, 256 - cw), random.randint(0, 256 - ch)
            dx, dy = random.randint(0, 256 - cw), random.randint(0, 256 - ch)
            bg.paste(im_r.crop((sx, sy, sx + cw, sy + ch)), (dx, dy))
            im = bg
        return self.tf(im), y


def build_model(arch: str) -> tuple[nn.Module, float]:
    if arch == "efficientnet_v2_s":
        m = models.efficientnet_v2_s(weights=models.EfficientNet_V2_S_Weights.IMAGENET1K_V1)
        m.classifier[1] = nn.Linear(m.classifier[1].in_features, 4)
        return m, 1.5e-4
    if arch == "resnet50":
        m = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V2)
        m.fc = nn.Sequential(nn.Dropout(0.3), nn.Linear(m.fc.in_features, 4))
        return m, 2e-4
    raise ValueError(arch)


def train_and_eval(arch: str, train_items, val_items, ood_items, bg_paths, device: torch.device) -> dict:
    train_tf = transforms.Compose([
        transforms.RandomResizedCrop(224, scale=(0.55, 1.0), ratio=(0.85, 1.15)),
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
    train_loader = DataLoader(SelectiveCutMixDataset(train_items, bg_paths, train_tf, 0.40), batch_size=32, sampler=sampler, num_workers=4, pin_memory=True)
    val_loader = DataLoader(SelectiveCutMixDataset(val_items, [], val_tf, 0.0), batch_size=32, shuffle=False, num_workers=4)
    ood_loader = DataLoader(SelectiveCutMixDataset(ood_items, [], train_tf, 0.0), batch_size=32, shuffle=True, num_workers=2, drop_last=True)

    model, lr = build_model(arch)
    model = model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    epochs = 22
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    best_score, best_state, best_T = -1.0, None, 1.0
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
            log_probs_o = F.log_softmax(logits_o, dim=1)
            kl_uniform = -(log_probs_o.mean(dim=1)).mean()
            e_in = -torch.logsumexp(logits, dim=1)
            e_out = -torch.logsumexp(logits_o, dim=1)
            e_loss = F.relu(e_in - (-8.0)).pow(2).mean() + F.relu((-2.0) - e_out).pow(2).mean()

            loss = ce + 0.15 * kl_uniform + 0.03 * e_loss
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
            print(f"[{arch}] ep={ep:02d} val_acc={vacc*100:.1f}% best={best_score*100:.1f}%")

    model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    model.eval()

    manifest = json.loads(EVAL_V2.read_text())
    maize_recs = [r for r in manifest if r["is_maize"]]
    correct_single = 0
    correct_tta = 0
    by_cls_single = defaultdict(list)
    by_cls_tta = defaultdict(list)
    with torch.no_grad():
        for r in maize_recs:
            with Image.open(ROOT / r["path"]) as im:
                rgb = im.convert("RGB")
                x1 = val_tf(rgb).unsqueeze(0).to(device)
                x2 = val_tf(rgb.transpose(Image.FLIP_LEFT_RIGHT)).unsqueeze(0).to(device)
            p1 = F.softmax(model(x1)[0] / best_T, dim=0)
            p2 = F.softmax(model(x2)[0] / best_T, dim=0)
            ptta = 0.5 * (p1 + p2)
            ok1 = CLASSES[int(p1.argmax())] == r["expected_disease"]
            okt = CLASSES[int(ptta.argmax())] == r["expected_disease"]
            correct_single += int(ok1)
            correct_tta += int(okt)
            by_cls_single[r["expected_disease"]].append(ok1)
            by_cls_tta[r["expected_disease"]].append(okt)

    acc1 = correct_single / len(maize_recs)
    acct = correct_tta / len(maize_recs)
    rec1 = {c: round(sum(by_cls_single[c]) / len(by_cls_single[c]), 4) for c in CLASSES}
    rect = {c: round(sum(by_cls_tta[c]) / len(by_cls_tta[c]), 4) for c in CLASSES}
    print(f"\n==> {arch} on eval_v2 (n=38): Single={acc1*100:.1f}% ({correct_single}/38) {rec1}")
    print(f"    2x-Flip TTA            : TTA   ={acct*100:.1f}% ({correct_tta}/38) {rect}")
    return {
        "arch": arch,
        "val_acc": round(best_score, 4),
        "temperature": round(best_T, 4),
        "eval_v2_single_acc": round(acc1, 4),
        "eval_v2_tta_acc": round(acct, 4),
        "per_class_single": rec1,
        "per_class_tta": rect,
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
        out = [p for p in sorted(folder.iterdir()) if p.suffix.lower() in (".jpg", ".jpeg", ".png") and str(p.resolve()) not in excl_paths and md5_file(p) not in excl_hashes]
        random.shuffle(out)
        return out[:limit] if limit else out

    train_items, val_items = [], []
    sources = {
        0: (collect(DRIVE_DIR / "Bercak Daun", 150), collect(PLANTDOC_TRAIN / "Corn Gray leaf spot") + collect(FIELD_TRAIN / "Bercak Daun")),
        1: (collect(DRIVE_DIR / "Daun Sehat", 150), collect(FIELD_TRAIN / "Daun Sehat_clean")),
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
            mult = 6 if cls_idx == 1 else 3
            for p in fld[n_fv:]:
                train_items.extend([(p, cls_idx, False)] * mult)

    ood_items = []
    for d in sorted(PLANTDOC_TRAIN.iterdir()):
        if d.is_dir() and "Corn" not in d.name:
            ood_items += [(p, 0, False) for p in collect(d, 10)]
    for d in sorted(FIELD_NON_MAIZE.iterdir()):
        if d.is_dir():
            ood_items += [(p, 0, False) for p in collect(d, 40)]

    bg_paths = []
    for d in sorted(FIELD_NON_MAIZE.iterdir()):
        if d.is_dir():
            bg_paths += collect(d, 50)

    print(f"Train={len(train_items)} Val={len(val_items)} OOD={len(ood_items)} BG={len(bg_paths)}")
    res_eff = train_and_eval("efficientnet_v2_s", train_items, val_items, ood_items, bg_paths, device)
    res_rn = train_and_eval("resnet50", train_items, val_items, ood_items, bg_paths, device)

    winner = res_eff if res_eff["eval_v2_single_acc"] >= res_rn["eval_v2_single_acc"] else res_rn
    torch.save({
        "arch": winner["arch"],
        "state_dict": winner["state_dict"],
        "temperature": winner["temperature"],
        "class_names": CLASSES,
    }, ROOT / "artifacts/stage2_iter6_best.pt")

    summary = {k: {kk: vv for kk, vv in r.items() if kk != "state_dict"} for r, k in [(res_eff, "efficientnet_v2_s"), (res_rn, "resnet50")]}
    summary["winner"] = winner["arch"]
    (ROOT / "docs/stage2_iter6_results.json").write_text(json.dumps(summary, indent=2))
    print(f"\nWinner: {winner['arch']} -> artifacts/stage2_iter6_best.pt")


if __name__ == "__main__":
    main()
