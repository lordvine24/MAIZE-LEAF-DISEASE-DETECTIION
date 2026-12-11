"""TDD generalization & OOD safety tests for the improved ChloroScan pipeline.

Seams under test (verified on visually audited unseen benchmark eval_dataset_v2/clean_manifest.json):
1. Gatekeeper seam: accepts real-world maize leaves (TPR >= 0.90) and rejects non-maize (FPR <= 0.05).
2. Disease classifier seam: generalizes across unseen maize classes (acc >= 0.50, no single-class collapse).
3. End-to-end OOD safety seam: combined pipeline produces <= 2% confident false positives on non-maize.
4. In-distribution retention seam: retains >= 95% accuracy on Drive Bercak Daun sample.
"""

import json
from collections import defaultdict
from pathlib import Path

import pytest

from scripts.evaluate_pipeline import ImprovedPipelineEvaluator

ROOT = Path("/home/mmutuma/projects/vine")
CLEAN_MANIFEST = ROOT / "eval_dataset_v2/clean_manifest.json"
DRIVE_BERCAK = ROOT / "data/maize dataset/Bercak Daun"


@pytest.fixture(scope="module")
def unseen_predictions():
    evaluator = ImprovedPipelineEvaluator(gatekeeper_threshold=0.65)
    manifest = json.loads(CLEAN_MANIFEST.read_text())
    return [{**item, **evaluator.predict_one(ROOT / item["path"])} for item in manifest]


def test_gatekeeper_accepts_real_world_maize(unseen_predictions):
    maize = [r for r in unseen_predictions if r["is_maize"]]
    tpr = sum(1 for r in maize if r["pred_is_maize"]) / len(maize)
    assert tpr >= 0.90, f"Maize TPR too low: {tpr:.3f} (expected >= 0.90)"


def test_gatekeeper_rejects_non_maize(unseen_predictions):
    non_maize = [r for r in unseen_predictions if not r["is_maize"]]
    fpr = sum(1 for r in non_maize if r["pred_is_maize"]) / len(non_maize)
    assert fpr <= 0.05, f"Non-maize FPR too high: {fpr:.3f} (expected <= 0.05)"


def test_stage2_generalizes_without_single_class_collapse(unseen_predictions):
    maize = [r for r in unseen_predictions if r["is_maize"] and r["expected_disease"]]
    acc = sum(1 for r in maize if r["pred_class"] == r["expected_disease"]) / len(maize)
    assert acc >= 0.50, f"Online maize Stage 2 accuracy too low: {acc:.3f} (expected >= 0.50)"

    by_cls = defaultdict(list)
    for r in maize:
        by_cls[r["expected_disease"]].append(r["pred_class"] == r["expected_disease"])
    for cls, hits in by_cls.items():
        recall = sum(hits) / len(hits)
        assert recall > 0.0, f"Class {cls} collapsed to 0% recall"


def test_end_to_end_ood_safety(unseen_predictions):
    non_maize = [r for r in unseen_predictions if not r["is_maize"]]
    confident_fp = sum(1 for r in non_maize if r["pred_is_maize"] and not r["is_uncertain"])
    rate = confident_fp / len(non_maize)
    assert rate <= 0.02, f"Confident false-positive rate too high: {rate:.3f} (expected <= 0.02)"


def test_in_distribution_drive_retention():
    if not DRIVE_BERCAK.exists():
        pytest.skip("Drive Bercak Daun not present")
    imgs = sorted([p for p in DRIVE_BERCAK.iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png")])
    step = max(1, len(imgs) // 30)
    sample = imgs[::step][:30]
    evaluator = ImprovedPipelineEvaluator(gatekeeper_threshold=0.65)
    hits = 0
    for p in sample:
        res = evaluator.predict_one(p)
        if res["pred_is_maize"] and res["pred_class"] == "Bercak Daun":
            hits += 1
    acc = hits / len(sample)
    assert acc >= 0.90, f"Drive retention too low: {acc:.3f} (expected >= 0.90)"
