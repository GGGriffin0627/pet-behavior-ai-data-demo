"""Download the source clips or pose files needed to inspect this project locally."""

from __future__ import annotations

import argparse
import csv
import os
import re
import tempfile
from pathlib import Path
from urllib.parse import quote
from urllib.request import Request, urlopen


ROOT = Path(__file__).resolve().parent
SOURCE = "https://huggingface.co/datasets/melodyyyyy123/PRS-Group28-data/resolve/main/data"
CLIP_ID = re.compile(r"d\d+_v\d+_c\d+")


def rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def download(name: str, url: str, directory: Path, dry_run: bool) -> None:
    if Path(name).name != name:
        raise ValueError(f"不安全的文件名：{name}")
    target = directory / name
    if target.is_file() and target.stat().st_size > 0:
        print(f"已有：{target.relative_to(ROOT)}")
        return
    if dry_run:
        print(f"将下载：{target.relative_to(ROOT)} <- {url}")
        return

    directory.mkdir(exist_ok=True)
    request = Request(url, headers={"User-Agent": "pet-behavior-ai-data-demo/1.0"})
    temporary = None
    try:
        with urlopen(request, timeout=60) as response:
            with tempfile.NamedTemporaryFile(dir=directory, suffix=".tmp", delete=False) as handle:
                temporary = Path(handle.name)
                while block := response.read(1024 * 1024):
                    handle.write(block)
        if not temporary or temporary.stat().st_size == 0:
            raise ValueError(f"下载内容为空：{name}")
        os.replace(temporary, target)
        print(f"已下载：{target.relative_to(ROOT)}")
    finally:
        if temporary and temporary.exists():
            temporary.unlink()


def main() -> None:
    parser = argparse.ArgumentParser(description="从原数据集下载项目需要的视频或姿态文件")
    parser.add_argument("--videos", action="store_true", help="下载 20 段标注视频")
    parser.add_argument("--pose", action="store_true", help="下载训练和测试用的姿态文件")
    parser.add_argument("--limit", type=int, help="只处理前 N 个文件，便于试运行")
    parser.add_argument("--dry-run", action="store_true", help="只显示下载计划")
    args = parser.parse_args()
    if not (args.videos or args.pose):
        parser.error("请选择 --videos 或 --pose")
    if args.limit is not None and args.limit < 1:
        parser.error("--limit 必须大于 0")

    if args.videos:
        for row in rows(ROOT / "data" / "manifest.csv")[: args.limit]:
            name = row["video_file"]
            if not name.endswith(".mp4"):
                raise ValueError(f"视频文件名不正确：{name}")
            download(name, f"{SOURCE}/dog_behavior/{quote(name)}", ROOT / "videos", args.dry_run)

    if args.pose:
        clip_ids = dict.fromkeys(
            row["clip_id"]
            for manifest in ("train_manifest.csv", "manifest.csv")
            for row in rows(ROOT / "data" / manifest)
        )
        for clip_id in list(clip_ids)[: args.limit]:
            if not CLIP_ID.fullmatch(clip_id):
                raise ValueError(f"片段编号不正确：{clip_id}")
            name = f"dog_{clip_id}.npz"
            download(name, f"{SOURCE}/skeletons_generated/{quote(name)}", ROOT / "skeletons", args.dry_run)


if __name__ == "__main__":
    main()
