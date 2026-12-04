"""数据集布局解析与轻量指纹，供调参分析和历史记录共用。

这里只依赖 ultralytics 的 YAML 读取与数据集路径规则；train_tuning 与
tuning_history 都从本模块导入，避免两边互相 import 形成环。
"""
from __future__ import annotations

import hashlib
from pathlib import Path

from segstudio.datasets.yaml import load_yaml, parse_names

def _resolve_root(data: dict, yaml_path: Path) -> Path:
    # Mirror check_det_dataset: a relative `path` is relative to the process,
    # with DATASETS_DIR as fallback, NOT automatically relative to the YAML.
    root = Path(str(data.get("path") or yaml_path.parent)).expanduser()
    if not root.is_absolute() and not root.exists():
        from ultralytics.data.utils import DATASETS_DIR
        root = DATASETS_DIR / root
    return root.resolve()


def _iter_images(path: Path):
    from ultralytics.data.utils import IMG_FORMATS
    extensions = {"." + ext for ext in IMG_FORMATS}
    if path.is_dir():
        yield from (p.absolute() for p in sorted(path.rglob("*")) if p.suffix.lower() in extensions and p.is_file())
    elif path.is_file() and path.suffix.lower() not in extensions:
        for line in path.read_text(encoding="utf-8-sig").splitlines():
            entry = line.strip()
            if entry:
                # Ultralytics makes only './' entries relative to the list file.
                p = path.parent / entry[2:] if entry.startswith("./") else Path(entry)
                if p.suffix.lower() in extensions:
                    yield p.absolute()
    elif path.suffix.lower() in extensions:
        yield path.absolute()


def dataset_layout(yaml_path: Path) -> tuple[dict, list[str], dict[str, list[Path]]]:
    data = load_yaml(yaml_path)
    names = parse_names(data, strict=True)
    root = _resolve_root(data, yaml_path)
    splits = {}
    for split in ("train", "val"):
        raw = data.get(split)
        if raw is not None and not isinstance(raw, (str, list)):
            raise ValueError(f"{split} 必须是路径或路径列表")
        entries = raw if isinstance(raw, list) else [raw]
        images = []
        for entry in entries:
            if not entry:
                continue
            if not isinstance(entry, str):
                raise ValueError(f"{split} 中的路径必须是字符串")
            path = (root / entry).resolve()
            if not path.exists() and isinstance(raw, str) and raw.startswith("../"):
                path = (root / raw[3:]).resolve()
            if not path.exists():
                raise ValueError(f"{split} 路径不存在: {path}")
            images.extend(_iter_images(path))
        # Preserve repeated entries: duplicates within a split affect training.
        splits[split] = sorted(images)
    if not splits["train"]:
        raise ValueError("训练集没有可读取的图片，请检查 train 路径")
    return data, names, splits


def label_for(img: Path) -> Path:
    parts = list(img.parts)
    # Exact same 'images' substitution as img2label_paths; no sidecar fallback.
    for index in range(len(parts) - 1, -1, -1):
        if parts[index] == "images":
            parts[index] = "labels"
            break
    return Path(*parts).with_suffix(".txt")


def dataset_signature(yaml_path: Path, splits: dict[str, list[Path]]) -> str:
    """Fingerprint paths and file metadata, not a full content hash of the dataset."""
    digest = hashlib.sha256(yaml_path.read_bytes())
    for split, paths in splits.items():
        for image in paths:
            for path in (image, label_for(image)):
                try:
                    info = path.stat()
                    stamp = f"{info.st_size}:{info.st_mtime_ns}"
                except OSError:
                    stamp = "missing"
                digest.update(f"\n{split}:{path}:{stamp}".encode("utf-8"))
    return digest.hexdigest()
