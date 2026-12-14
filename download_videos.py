"""Download the selected clips from their original dataset for local use only."""

from __future__ import annotations

import argparse
import csv
import os
import tempfile
from pathlib import Path
from urllib.parse import quote
from urllib.request import Request, urlopen


ROOT = Path(__file__).resolve().parent
MANIFEST = ROOT / "data" / "manifest.csv"
VIDEOS = ROOT / "videos"
BASE_URL = (
    "https://huggingface.co/datasets/melodyyyyy123/PRS-Group28-data"
    "/resolve/main/data/dog_behavior/"
)


def main() -> None:
    parser = argparse.ArgumentParser(description="从原始数据集下载选中的视频片段")
    parser.add_argument("--limit", type=int, default=None, help="只下载前 N 段，便于试运行")
    parser.add_argument("--dry-run", action="store_true", help="仅显示下载计划")
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit 必须大于 0")

    with MANIFEST.open("r", encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if args.limit is not None:
        rows = rows[: args.limit]
    VIDEOS.mkdir(exist_ok=True)

    for row in rows:
        name = row["video_file"]
        if Path(name).name != name or not name.endswith(".mp4"):
            raise ValueError(f"不安全的视频文件名：{name}")
        target = VIDEOS / name
        url = BASE_URL + quote(name)
        if target.is_file() and target.stat().st_size > 0:
            print(f"已有：{name}")
            continue
        if args.dry_run:
            print(f"将下载：{name} <- {url}")
            continue
        request = Request(url, headers={"User-Agent": "pet-behavior-ai-data-demo/1.0"})
        temporary = None
        try:
            with urlopen(request, timeout=60) as response:
                with tempfile.NamedTemporaryFile(dir=VIDEOS, suffix=".tmp", delete=False) as handle:
                    temporary = Path(handle.name)
                    while block := response.read(1024 * 1024):
                        handle.write(block)
            if not temporary or temporary.stat().st_size == 0:
                raise ValueError(f"下载内容为空：{name}")
            os.replace(temporary, target)
            print(f"已下载：{name}")
        finally:
            if temporary and temporary.exists():
                temporary.unlink()


if __name__ == "__main__":
    main()
