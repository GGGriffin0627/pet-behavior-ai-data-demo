"""Evaluate model predictions against independently reviewed human labels."""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

from audit import LABELS, read_csv

ROOT = Path(__file__).resolve().parent


def evaluate(predictions_path: Path, min_reviewers: int = 2) -> dict:
    manifest = {r["clip_id"]: r for r in read_csv(ROOT / "data" / "manifest.csv")}
    annotations = defaultdict(list)
    for row in read_csv(ROOT / "data" / "annotations.csv"):
        annotations[row["clip_id"]].append(row)
    predictions = read_csv(predictions_path)
    if not predictions:
        raise ValueError("预测文件为空；需包含 clip_id,predicted_label 两列")
    if not {"clip_id", "predicted_label"}.issubset(predictions[0]):
        raise ValueError("预测文件缺少 clip_id 或 predicted_label 列")
    seen = set()
    cases = []
    skipped = Counter()
    for row in predictions:
        clip_id = row["clip_id"]
        pred = row["predicted_label"]
        if clip_id in seen:
            raise ValueError("预测文件存在重复 clip_id：" + clip_id)
        seen.add(clip_id)
        if clip_id not in manifest:
            skipped["unknown_clip"] += 1
            continue
        if pred not in LABELS:
            skipped["invalid_prediction"] += 1
            continue
        human = annotations[clip_id]
        if not human:
            skipped["unreviewed"] += 1
            continue
        if len(human) < min_reviewers:
            skipped["insufficient_reviewers"] += 1
            continue
        if any(a.get("status") != "labeled" or a.get("label") not in LABELS for a in human):
            skipped["uncertain_review"] += 1
            continue
        if any(a.get("multiple_dogs") == "1" for a in human):
            skipped["multiple_dogs_without_target"] += 1
            continue
        human_labels = {a["label"] for a in human}
        if len(human_labels) != 1:
            skipped["reviewer_conflict"] += 1
            continue
        reference = next(iter(human_labels))
        cases.append({
            "clip_id": clip_id,
            "reference": reference,
            "prediction": pred,
            "correct": pred == reference,
            "dim": any(a["lighting"] == "dim" for a in human),
            "occluded": any(a["occluded"] == "1" for a in human),
        })
    matrix = {actual: {pred: 0 for pred in LABELS} for actual in LABELS}
    for case in cases:
        matrix[case["reference"]][case["prediction"]] += 1
    by_label = {}
    for label in LABELS:
        tp = matrix[label][label]
        support = sum(matrix[label].values())
        predicted = sum(matrix[actual][label] for actual in LABELS)
        by_label[label] = {
            "support": support,
            "precision": round(tp / predicted, 3) if predicted else None,
            "recall": round(tp / support, 3) if support else None,
        }
    def slice_accuracy(name):
        subset = [c for c in cases if c[name]]
        return {"count": len(subset), "accuracy": round(sum(c["correct"] for c in subset) / len(subset), 3) if subset else None}
    return {
        "evaluated": len(cases),
        "accuracy": round(sum(c["correct"] for c in cases) / len(cases), 3) if cases else None,
        "skipped": dict(skipped),
        "by_label": by_label,
        "confusion_matrix": matrix,
        "dim": slice_accuracy("dim"),
        "occluded": slice_accuracy("occluded"),
        "incorrect_clip_ids": [c["clip_id"] for c in cases if not c["correct"]],
        "reference_note": (
            f"仅采用至少 {min_reviewers} 位标注者、状态为确定、标签无分歧且目标犬明确的人工标签；"
            "未使用来源标签作为测试真值。"
            + ("单人结果仅供初步排错，不作为正式模型准确率。" if min_reviewers == 1 else "")
        ),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("predictions", type=Path, help="CSV with clip_id,predicted_label")
    parser.add_argument("--provisional", action="store_true", help="允许单人标注用于初步排错，不作为正式模型准确率")
    args = parser.parse_args()
    try:
        print(json.dumps(evaluate(args.predictions, min_reviewers=1 if args.provisional else 2), ensure_ascii=False, indent=2))
    except ValueError as error:
        parser.error(str(error))
