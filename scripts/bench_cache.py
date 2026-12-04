#!/usr/bin/env python3
"""缓存/标签总览基准：冷加载、单图保存后刷新、连续翻页。

用临时数据集运行，不修改现有项目。示例：
  .venv/bin/python scripts/bench_cache.py --n 500 --pages 30
"""
from __future__ import annotations

import argparse
import json
import sys
import tempfile
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from segstudio.cache import CacheStore
from segstudio.config import AppConfig
from segstudio.projects.queries import ProjectQueries, filter_label_index
from segstudio.projects.review import ReviewStore
from segstudio.projects.writes import ProjectWrites


def timed(label, fn, repeat=1):
    started = time.perf_counter()
    result = None
    for _ in range(repeat):
        result = fn()
    elapsed = (time.perf_counter() - started) * 1000 / repeat
    print(f"{label:<32} {elapsed:9.2f} ms")
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--pages", type=int, default=30)
    args = ap.parse_args()

    with tempfile.TemporaryDirectory(prefix="segstudio-bench-") as tmp:
        root = Path(tmp)
        images = root / "ds" / "images" / "train"
        labels = root / "ds" / "labels" / "train"
        images.mkdir(parents=True)
        labels.mkdir(parents=True)
        blank = np.zeros((64, 64, 3), np.uint8)
        for i in range(args.n):
            name = f"{i:06d}.png"
            cv2.imwrite(str(images / name), blank)
            if i % 2 == 0:
                (labels / f"{i:06d}.txt").write_text(
                    "0 0.5 0.5 0.2 0.2\n", encoding="utf-8")
        projects = root / "projects.json"
        projects.write_text(json.dumps({
            "host": "127.0.0.1", "port": 0,
            "projects": [{"id": "bench", "name": "Bench", "task": "detect",
                          "format": "yolo", "classes": ["a"],
                          "image_dir": str(images.parent), "label_dir": str(labels.parent)}],
        }), encoding="utf-8")

        cfg = AppConfig(projects, root, review=ReviewStore(root / "review"))
        cache = CacheStore()
        queries = ProjectQueries(cfg.repo, cache)
        writes = ProjectWrites(cfg.repo, cfg.review, cache)
        pid = "bench"

        print(f"dataset: {args.n} images")
        timed("cold listing", lambda: queries.listing(pid))
        timed("cold label index", lambda: queries.label_index(pid))
        timed("cached label index", lambda: queries.label_index(pid), repeat=20)

        rel = "train/000001.png"
        shape = {"type": "rect", "label": "a", "points": [[8, 8], [40, 40]]}
        writes.save_annotation(pid, rel, [shape], 64, 64)
        timed("listing after 1 save", lambda: queries.listing(pid))
        timed("label index after 1 save", lambda: queries.label_index(pid))

        index = queries.label_index(pid)
        pending = set()
        timed(f"{args.pages} label pages (full rebuild)",
              lambda: [filter_label_index(index, pending)[0][:100]
                       for _ in range(args.pages)],
              repeat=1)


if __name__ == "__main__":
    main()
