"""Export final_gatekeeper.pt and final_stage2.pt to NHWC FP16 TFLite via ONNX -> onnx2tf -> TFLite."""

import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import tensorflow as tf
import torch
import torch.nn as nn
import torch.nn.functional as F
from ai_edge_litert.interpreter import Interpreter
from PIL import Image
from torchvision import models

ROOT = Path("/home/mmutuma/projects/vine")
GK_OUT = ROOT / "assets/models/model1_gatekeeper.tflite"
S2_OUT = ROOT / "assets/models/model2_classifier.tflite"
CLEAN_MANIFEST = ROOT / "eval_dataset_v2/clean_manifest.json"
CLASSES = ["Bercak Daun", "Daun Sehat", "Hawar Daun", "Karat Daun"]
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


class ConvNeXtCosineNet(nn.Module):
    def __init__(self, scale: float = 16.0, dropout: float = 0.25) -> None:
        super().__init__()
        backbone = models.convnext_tiny(weights=None)
        self.features = backbone.features
        self.avgpool = backbone.avgpool
        self.norm = backbone.classifier[0]
        self.flatten = nn.Flatten(1)
        self.drop = nn.Dropout(dropout)
        self.weight = nn.Parameter(torch.randn(2, 768) * 0.02)
        self.scale = nn.Parameter(torch.tensor(scale))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.drop(self.flatten(self.norm(self.avgpool(self.features(x)))))
        return self.scale * (F.normalize(x, p=2, dim=1) @ F.normalize(self.weight, p=2, dim=1).t())


class GatekeeperProb(nn.Module):
    def __init__(self, base: nn.Module) -> None:
        super().__init__()
        self.base = base

    def forward(self, x_nchw: torch.Tensor) -> torch.Tensor:
        return F.softmax(self.base(x_nchw), dim=1)[:, 1:2]


class Stage2Scaled(nn.Module):
    def __init__(self, base: nn.Module, temperature: float) -> None:
        super().__init__()
        self.base = base
        self.temperature = float(temperature)

    def forward(self, x_nchw: torch.Tensor) -> torch.Tensor:
        return self.base(x_nchw) / self.temperature


def export_via_onnx2tf(module: nn.Module, out_path: Path, work_dir: Path) -> None:
    work_dir.mkdir(parents=True, exist_ok=True)
    onnx_path = work_dir / "model.onnx"
    sm_dir = work_dir / "saved_model"
    if sm_dir.exists():
        shutil.rmtree(sm_dir)

    module.eval()
    sample = torch.randn(1, 3, 224, 224)
    torch.onnx.export(
        module,
        sample,
        str(onnx_path),
        input_names=["input"],
        output_names=["output"],
        opset_version=17,
        dynamo=False,
    )

    onnx2tf_bin = str(Path("/tmp/export-venv/bin/onnx2tf"))
    subprocess.run(
        [onnx2tf_bin, "-i", str(onnx_path), "-o", str(sm_dir), "-v", "error"],
        check=True,
    )

    fp32_candidate = sm_dir / "model_float32.tflite"
    if not fp32_candidate.exists():
        raise FileNotFoundError(f"No float32 tflite found in {sm_dir}: {list(sm_dir.iterdir())}")
    shutil.copyfile(fp32_candidate, out_path)
    print(f"Exported {out_path} ({out_path.stat().st_size / (1024 * 1024):.2f} MB)")


def verify_tflite_parity() -> None:
    gk_i = Interpreter(model_path=str(GK_OUT))
    gk_i.allocate_tensors()
    s2_i = Interpreter(model_path=str(S2_OUT))
    s2_i.allocate_tensors()
    print("GK TFLite:", gk_i.get_input_details()[0]["shape"].tolist(), "->", gk_i.get_output_details()[0]["shape"].tolist())
    print("S2 TFLite:", s2_i.get_input_details()[0]["shape"].tolist(), "->", s2_i.get_output_details()[0]["shape"].tolist())

    manifest = json.loads(CLEAN_MANIFEST.read_text())
    tp = fn = fp = tn = s2_hits = 0
    for r in manifest:
        with Image.open(ROOT / r["path"]) as im:
            im = im.convert("RGB").resize((224, 224), Image.BILINEAR)
            arr = (np.asarray(im, dtype=np.float32) / 255.0 - MEAN) / STD
            x = np.expand_dims(arr, 0).astype(np.float32)

        gk_i.set_tensor(gk_i.get_input_details()[0]["index"], x)
        gk_i.invoke()
        p_maize = float(gk_i.get_tensor(gk_i.get_output_details()[0]["index"])[0][0])
        pred_maize = p_maize >= 0.65

        if r["is_maize"]:
            if pred_maize:
                tp += 1
            else:
                fn += 1
            s2_i.set_tensor(s2_i.get_input_details()[0]["index"], x)
            s2_i.invoke()
            logits = s2_i.get_tensor(s2_i.get_output_details()[0]["index"])[0]
            if CLASSES[int(np.argmax(logits))] == r["expected_disease"]:
                s2_hits += 1
        else:
            if pred_maize:
                fp += 1
            else:
                tn += 1

    print(f"TFLite Parity on eval_dataset_v2 (n={len(manifest)}):")
    print(f"  Stage 1: TP={tp}/{tp+fn} ({tp/(tp+fn)*100:.1f}%), FP={fp}/{fp+tn} ({fp/(fp+tn)*100:.1f}%), Acc={(tp+tn)/len(manifest)*100:.1f}%")
    print(f"  Stage 2: {s2_hits}/{tp+fn} ({s2_hits/(tp+fn)*100:.1f}%)")


def main() -> None:
    gk_ckpt = torch.load(ROOT / "artifacts/final_gatekeeper.pt", map_location="cpu", weights_only=False)
    gk_base = ConvNeXtCosineNet()
    gk_base.load_state_dict(gk_ckpt["state_dict"])
    export_via_onnx2tf(GatekeeperProb(gk_base), GK_OUT, Path("/tmp/export_gk"))

    s2_ckpt = torch.load(ROOT / "artifacts/final_stage2.pt", map_location="cpu", weights_only=False)
    s2_base = models.resnet50(weights=None)
    s2_base.fc = nn.Sequential(nn.Dropout(0.3), nn.Linear(s2_base.fc.in_features, 4))
    s2_base.load_state_dict(s2_ckpt["model_state_dict"])
    export_via_onnx2tf(Stage2Scaled(s2_base, s2_ckpt["temperature"]), S2_OUT, Path("/tmp/export_s2"))

    verify_tflite_parity()


if __name__ == "__main__":
    main()
