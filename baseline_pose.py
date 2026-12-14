"""Small, transparent dog-pose kNN baseline with dog-disjoint validation."""

from __future__ import annotations

import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np

from audit import LABELS, read_csv

ROOT = Path(__file__).resolve().parent
TRAIN = ROOT / "data" / "train_manifest.csv"
TEST = ROOT / "data" / "manifest.csv"
SKELETONS = ROOT / "skeletons"
OUTPUT = ROOT / "data" / "predictions_pose_baseline.csv"


def pose_features(clip_id: str) -> np.ndarray:
    path = SKELETONS / f"dog_{clip_id}.npz"
    with np.load(path) as data:
        dog = np.asarray(data["skeletons"][1], dtype=np.float64)
        boxes = np.asarray(data["boxes"][1], dtype=np.float64)
        image_size = np.asarray(data["image_size"], dtype=np.float64)
    box_w = boxes[:, 2] - boxes[:, 0]
    box_h = boxes[:, 3] - boxes[:, 1]
    valid_box = (boxes[:, 4] > 0.1) & (box_w > 2) & (box_h > 2)
    width = np.maximum(box_w, 2)
    height = np.maximum(box_h, 2)
    center_x = (boxes[:, 0] + boxes[:, 2]) / 2
    center_y = (boxes[:, 1] + boxes[:, 3]) / 2
    norm_x = (dog[:, :, 0] - center_x[:, None]) / width[:, None]
    norm_y = (dog[:, :, 1] - center_y[:, None]) / height[:, None]
    visible = (dog[:, :, 2] >= 0.25) & valid_box[:, None]
    features = []
    for joint in range(17):
        mask = visible[:, joint]
        if mask.any():
            x = np.clip(norm_x[mask, joint], -2, 2)
            y = np.clip(norm_y[mask, joint], -2, 2)
            features.extend((float(mask.mean()), float(np.abs(x).mean()), float(y.mean()), float(x.std()), float(y.std())))
        else:
            features.extend((0.0,) * 5)
    if valid_box.any():
        aspect = box_w[valid_box] / height[valid_box]
        area = box_w[valid_box] * box_h[valid_box] / max(float(np.prod(image_size)), 1)
        cx = center_x[valid_box] / max(image_size[0], 1)
        cy = center_y[valid_box] / max(image_size[1], 1)
        travel = np.hypot(np.diff(cx), np.diff(cy))
        features.extend((
            float(valid_box.mean()),
            float(aspect.mean()),
            float(aspect.std()),
            float(area.mean()),
            float(travel.mean()) if len(travel) else 0.0,
            float(travel.sum()),
            float(np.hypot(cx[-1] - cx[0], cy[-1] - cy[0])),
        ))
    else:
        features.extend((0.0,) * 7)
    result = np.asarray(features, dtype=np.float64)
    if not np.isfinite(result).all():
        raise ValueError(f"姿态特征包含无效数值：{clip_id}")
    return result


def predict_knn(train_x: np.ndarray, train_y: list[str], query_x: np.ndarray, k: int) -> list[str]:
    mean = train_x.mean(axis=0)
    std = train_x.std(axis=0)
    std[std < 1e-6] = 1.0
    train_scaled = (train_x - mean) / std
    query_scaled = (query_x - mean) / std
    predictions = []
    for query in query_scaled:
        distances = np.sqrt(np.mean((train_scaled - query) ** 2, axis=1))
        neighbors = np.argsort(distances)[:k]
        scores = {label: 0.0 for label in LABELS}
        for index in neighbors:
            scores[train_y[index]] += 1.0 / max(float(distances[index]), 1e-4)
        predictions.append(max(LABELS, key=lambda label: (scores[label], -LABELS.index(label))))
    return predictions


def balanced_recall(actual: list[str], predicted: list[str]) -> float:
    recalls = []
    for label in LABELS:
        indices = [i for i, value in enumerate(actual) if value == label]
        if indices:
            recalls.append(sum(predicted[i] == label for i in indices) / len(indices))
    return sum(recalls) / len(recalls)


def main():
    train_rows = read_csv(TRAIN)
    test_rows = read_csv(TEST)
    if not train_rows or not test_rows:
        raise SystemExit("缺少训练或测试清单")
    train_dogs = {row["dog_id"] for row in train_rows}
    test_dogs = {row["dog_id"] for row in test_rows}
    train_videos = {row["source_video_id"] for row in train_rows}
    test_videos = {row["source_video_id"] for row in test_rows}
    if train_dogs & test_dogs or train_videos & test_videos:
        raise SystemExit("训练集与测试集存在犬只或原始视频重叠")
    train_x = np.stack([pose_features(row["clip_id"]) for row in train_rows])
    test_x = np.stack([pose_features(row["clip_id"]) for row in test_rows])
    train_y = [row["source_label"] for row in train_rows]
    cv = {}
    for k in (1, 3, 5):
        predictions = [""] * len(train_rows)
        for dog_id in train_dogs:
            held_out = [i for i, row in enumerate(train_rows) if row["dog_id"] == dog_id]
            development = [i for i, row in enumerate(train_rows) if row["dog_id"] != dog_id]
            guessed = predict_knn(train_x[development], [train_y[i] for i in development], train_x[held_out], k)
            for index, label in zip(held_out, guessed):
                predictions[index] = label
        cv[k] = {
            "dog_grouped_accuracy": round(sum(a == b for a, b in zip(train_y, predictions)) / len(train_y), 3),
            "dog_grouped_balanced_recall": round(balanced_recall(train_y, predictions), 3),
        }
    chosen_k = max((1, 3, 5), key=lambda k: (cv[k]["dog_grouped_balanced_recall"], -abs(k - 3)))
    predicted = predict_knn(train_x, train_y, test_x, chosen_k)
    with OUTPUT.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=("clip_id", "predicted_label", "source_label", "source_match"))
        writer.writeheader()
        for row, label in zip(test_rows, predicted):
            writer.writerow({
                "clip_id": row["clip_id"],
                "predicted_label": label,
                "source_label": row["source_label"],
                "source_match": "1" if label == row["source_label"] else "0",
            })
    source_agreement = sum(p == row["source_label"] for p, row in zip(predicted, test_rows)) / len(test_rows)
    print(json.dumps({
        "train_clips": len(train_rows),
        "train_dogs": len(train_dogs),
        "test_clips": len(test_rows),
        "test_dogs": len(test_dogs),
        "chosen_k": chosen_k,
        "cross_validation": cv,
        "test_agreement_with_source_labels": round(source_agreement, 3),
        "test_prediction_distribution": dict(Counter(predicted)),
        "prediction_file": str(OUTPUT.relative_to(ROOT)).replace("\\", "/"),
        "note": "测试集来源标签含待复核片段；一致率仅作流程验证，不作为正式模型准确率。",
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
