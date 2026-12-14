"""Data and annotation quality checks for the local video labeling prototype."""

from __future__ import annotations

import csv
import hashlib
from collections import Counter, defaultdict
from pathlib import Path

LABELS = ("walking_run", "sitting", "lying_sleeping", "eating_drinking")
ANNOTATION_FIELDS = (
    "clip_id",
    "reviewer",
    "label",
    "description",
    "lighting",
    "occluded",
    "multiple_dogs",
    "status",
    "notes",
    "updated_at",
)


def read_csv(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def run_audit(root: Path) -> dict:
    manifest = read_csv(root / "data" / "manifest.csv")
    annotations = read_csv(root / "data" / "annotations.csv")
    issues = []
    seen_ids = set()
    seen_hashes = {}
    by_clip = defaultdict(list)
    source_labels = {}

    for row in manifest:
        clip_id = row.get("clip_id", "").strip()
        if not clip_id:
            issues.append({"severity": "error", "clip_id": "", "message": "清单存在空 clip_id"})
            continue
        if clip_id in seen_ids:
            issues.append({"severity": "error", "clip_id": clip_id, "message": "清单 clip_id 重复"})
        seen_ids.add(clip_id)
        source_labels[clip_id] = row.get("source_label", "")
        if source_labels[clip_id] not in LABELS:
            issues.append({"severity": "error", "clip_id": clip_id, "message": "原始标签不在四类范围内"})
        try:
            start = float(row["start_sec"])
            end = float(row["end_sec"])
            duration = float(row["duration_sec"])
            if start < 0 or end <= start or abs((end - start) - duration) > 0.05:
                issues.append({"severity": "error", "clip_id": clip_id, "message": "时间区间与时长不一致"})
        except (KeyError, TypeError, ValueError):
            issues.append({"severity": "error", "clip_id": clip_id, "message": "时间字段无效"})
        file_name = row.get("video_file", "")
        if file_name != clip_id + ".mp4":
            issues.append({"severity": "error", "clip_id": clip_id, "message": "视频文件名与 clip_id 不匹配"})
            continue
        path = root / "videos" / file_name
        if not path.is_file():
            issues.append({"severity": "error", "clip_id": clip_id, "message": "视频文件缺失"})
            continue
        with path.open("rb") as handle:
            header = handle.read(12)
        if len(header) < 12 or header[4:8] != b"ftyp":
            issues.append({"severity": "error", "clip_id": clip_id, "message": "视频文件不是有效的 MP4 容器"})
        digest = sha256(path)
        if digest in seen_hashes:
            issues.append({"severity": "warning", "clip_id": clip_id, "message": "与 " + seen_hashes[digest] + " 的视频内容完全重复"})
        seen_hashes[digest] = clip_id

    annotation_keys = set()
    for row in annotations:
        clip_id = row.get("clip_id", "")
        reviewer = row.get("reviewer", "")
        description = row.get("description", "").strip()
        if clip_id not in seen_ids:
            issues.append({"severity": "error", "clip_id": clip_id, "message": "标注指向未知视频"})
        if not reviewer:
            issues.append({"severity": "error", "clip_id": clip_id, "message": "标注者为空"})
        key = (clip_id, reviewer)
        if key in annotation_keys:
            issues.append({"severity": "error", "clip_id": clip_id, "message": "同一标注者重复提交"})
        annotation_keys.add(key)
        if row.get("label") not in LABELS:
            issues.append({"severity": "error", "clip_id": clip_id, "message": "人工标签无效"})
        if not description:
            issues.append({"severity": "warning", "clip_id": clip_id, "message": "缺少动作文字描述"})
        if row.get("lighting") not in ("normal", "dim", "unknown"):
            issues.append({"severity": "error", "clip_id": clip_id, "message": "光照标记无效"})
        if row.get("occluded") not in ("0", "1") or row.get("multiple_dogs") not in ("0", "1"):
            issues.append({"severity": "error", "clip_id": clip_id, "message": "场景布尔标记无效"})
        if row.get("status") not in ("labeled", "uncertain"):
            issues.append({"severity": "error", "clip_id": clip_id, "message": "复核状态无效"})
        if "遮挡" in description and row.get("occluded") == "0":
            issues.append({"severity": "warning", "clip_id": clip_id, "message": "描述提到遮挡，但未勾选主体被遮挡"})
        if row.get("multiple_dogs") == "1" and row.get("status") == "labeled":
            issues.append({"severity": "warning", "clip_id": clip_id, "message": "多犬片段未指定目标犬，建议标为待复核"})
        if row.get("status") == "labeled" and row.get("label") == "walking_run" and ("站立" in description or "站着" in description) and not ("走" in description or "跑" in description):
            issues.append({"severity": "warning", "clip_id": clip_id, "message": "描述为站立，行为标签为行走 / 跑动，请核实"})
        if row.get("status") == "labeled" and row.get("label") == "sitting" and ("趴着" in description or "趴卧" in description) and "坐" not in description:
            issues.append({"severity": "warning", "clip_id": clip_id, "message": "描述为趴卧，行为标签为坐姿，请核实描述"})
        by_clip[clip_id].append(row)

    compared = 0
    agreed = 0
    source_mismatches = []
    reviewer_conflicts = []
    for clip_id, group in by_clip.items():
        labels = {row.get("label") for row in group}
        if len(group) >= 2:
            compared += 1
            if len(labels) == 1:
                agreed += 1
            else:
                reviewer_conflicts.append(clip_id)
        if any(row.get("label") != source_labels.get(clip_id) for row in group):
            source_mismatches.append(clip_id)

    return {
        "counts": {
            "clips": len(manifest),
            "videos_present": sum((root / "videos" / row.get("video_file", "")).is_file() for row in manifest),
            "annotations": len(annotations),
            "clips_annotated": len(by_clip),
            "source_label_distribution": dict(Counter(row.get("source_label", "") for row in manifest)),
            "manual_label_distribution": dict(Counter(row.get("label", "") for row in annotations)),
            "uncertain_annotations": sum(row.get("status") == "uncertain" for row in annotations),
            "dim_annotations": sum(row.get("lighting") == "dim" for row in annotations),
            "occluded_annotations": sum(row.get("occluded") == "1" for row in annotations),
            "multiple_dogs_annotations": sum(row.get("multiple_dogs") == "1" for row in annotations),
        },
        "review": {
            "double_labeled_clips": compared,
            "reviewer_agreement": round(agreed / compared, 3) if compared else None,
            "reviewer_conflicts": sorted(reviewer_conflicts),
            "source_label_mismatches": sorted(source_mismatches),
        },
        "issues": issues,
    }


if __name__ == "__main__":
    import json
    print(json.dumps(run_audit(Path(__file__).resolve().parent), ensure_ascii=False, indent=2))
