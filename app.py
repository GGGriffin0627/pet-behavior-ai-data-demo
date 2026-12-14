"""Local, dependency-free pet behavior video annotation app."""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import tempfile
import threading
from datetime import datetime, timezone
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote, urlparse

from audit import ANNOTATION_FIELDS, LABELS, read_csv, run_audit

ROOT = Path(__file__).resolve().parent
MANIFEST = ROOT / "data" / "manifest.csv"
ANNOTATIONS = ROOT / "data" / "annotations.csv"
LOCK = threading.Lock()


def load_manifest() -> list[dict[str, str]]:
    return read_csv(MANIFEST)


def save_annotation(payload: dict) -> dict[str, str]:
    clips = {row["clip_id"]: row for row in load_manifest()}
    clip_id = str(payload.get("clip_id", "")).strip()
    reviewer = str(payload.get("reviewer", "")).strip()
    label = str(payload.get("label", "")).strip()
    description = str(payload.get("description", "")).strip()
    lighting = str(payload.get("lighting", "")).strip()
    status = str(payload.get("status", "")).strip()
    notes = str(payload.get("notes", "")).strip()
    if clip_id not in clips:
        raise ValueError("未知视频")
    if not re.fullmatch(r"[A-Za-z0-9_\-]{2,30}", reviewer):
        raise ValueError("标注者 ID 需为 2–30 位英文字母、数字、下划线或连字符")
    if label not in LABELS:
        raise ValueError("请选择有效行为标签")
    if not description or len(description) > 300:
        raise ValueError("动作描述需为 1–300 字")
    if lighting not in ("normal", "dim", "unknown"):
        raise ValueError("请选择光照情况")
    if status not in ("labeled", "uncertain"):
        raise ValueError("请选择确定程度")
    if len(notes) > 500:
        raise ValueError("备注不能超过 500 字")
    if not isinstance(payload.get("occluded"), bool) or not isinstance(payload.get("multiple_dogs"), bool):
        raise ValueError("场景标记需为布尔值")
    row = {
        "clip_id": clip_id,
        "reviewer": reviewer,
        "label": label,
        "description": description,
        "lighting": lighting,
        "occluded": "1" if payload["occluded"] else "0",
        "multiple_dogs": "1" if payload["multiple_dogs"] else "0",
        "status": status,
        "notes": notes,
        "updated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    with LOCK:
        rows = [r for r in read_csv(ANNOTATIONS) if (r.get("clip_id"), r.get("reviewer")) != (clip_id, reviewer)]
        rows.append(row)
        rows.sort(key=lambda r: (r["clip_id"], r["reviewer"]))
        ANNOTATIONS.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile("w", encoding="utf-8", newline="", dir=ANNOTATIONS.parent, delete=False) as handle:
            temporary = Path(handle.name)
            writer = csv.DictWriter(handle, fieldnames=ANNOTATION_FIELDS)
            writer.writeheader()
            writer.writerows(rows)
        os.replace(temporary, ANNOTATIONS)
    return row


class Handler(BaseHTTPRequestHandler):
    def send_json(self, value, status=HTTPStatus.OK):
        body = json.dumps(value, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def send_file(self, path: Path, content_type: str, write_body=True):
        size = path.stat().st_size
        start, end = 0, size - 1
        range_header = self.headers.get("Range", "")
        status = HTTPStatus.OK
        if range_header:
            match = re.fullmatch(r"bytes=(\d+)-(\d*)", range_header)
            if not match:
                self.send_error(HTTPStatus.REQUESTED_RANGE_NOT_SATISFIABLE)
                return
            start = int(match.group(1))
            end = int(match.group(2)) if match.group(2) else size - 1
            if start >= size or end < start:
                self.send_error(HTTPStatus.REQUESTED_RANGE_NOT_SATISFIABLE)
                return
            end = min(end, size - 1)
            status = HTTPStatus.PARTIAL_CONTENT
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(end - start + 1))
        self.send_header("Accept-Ranges", "bytes")
        if status == HTTPStatus.PARTIAL_CONTENT:
            self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
        self.end_headers()
        if write_body:
            with path.open("rb") as handle:
                handle.seek(start)
                remaining = end - start + 1
                while remaining:
                    block = handle.read(min(1024 * 1024, remaining))
                    if not block:
                        break
                    self.wfile.write(block)
                    remaining -= len(block)

    def route_get(self, write_body=True):
        path = unquote(urlparse(self.path).path)
        if path in ("/", "/index.html"):
            self.send_file(ROOT / "index.html", "text/html; charset=utf-8", write_body)
        elif path == "/api/clips":
            manifest = load_manifest()
            self.send_json([
                {
                    "clip_id": row["clip_id"],
                    "source_video_id": row["source_video_id"],
                    "dog_id": row["dog_id"],
                    "duration_sec": row["duration_sec"],
                    "video_url": "/videos/" + row["video_file"],
                }
                for row in manifest
            ])
        elif path == "/api/annotations":
            self.send_json(read_csv(ANNOTATIONS))
        elif path == "/api/audit":
            self.send_json(run_audit(ROOT))
        elif path.startswith("/videos/"):
            file_name = path.removeprefix("/videos/")
            allowed = {row["video_file"] for row in load_manifest()}
            if file_name not in allowed:
                self.send_error(HTTPStatus.NOT_FOUND)
                return
            video_path = ROOT / "videos" / file_name
            if not video_path.is_file():
                self.send_error(HTTPStatus.NOT_FOUND)
                return
            self.send_file(video_path, "video/mp4", write_body)
        else:
            self.send_error(HTTPStatus.NOT_FOUND)

    def do_GET(self):
        self.route_get()

    def do_HEAD(self):
        self.route_get(write_body=False)

    def do_POST(self):
        if urlparse(self.path).path != "/api/annotations":
            self.send_error(HTTPStatus.NOT_FOUND)
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if not 0 < length <= 100_000:
                raise ValueError("请求内容长度无效")
            payload = json.loads(self.rfile.read(length))
            if not isinstance(payload, dict):
                raise ValueError("请求必须是 JSON 对象")
            self.send_json(save_annotation(payload), HTTPStatus.CREATED)
        except (ValueError, json.JSONDecodeError) as exc:
            self.send_json({"error": str(exc)}, HTTPStatus.BAD_REQUEST)


def main():
    parser = argparse.ArgumentParser(description="Local pet video annotation prototype")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    if not MANIFEST.exists():
        raise SystemExit("缺少 data/manifest.csv")
    server = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    print(f"标注工具已启动：http://127.0.0.1:{args.port}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
