"""把外部文件夹追加到现有项目的业务流程（不依赖 HTTP Handler）。"""
from __future__ import annotations

import shutil
from pathlib import Path

import segstudio.datasets.tools as dataset_tools
from segstudio.common import IMG_EXTS
from segstudio.contracts import ResolvedProject
from segstudio.projects.data import image_path, label_base, write_annotation
from segstudio.projects.store import resolve_path as _resolve_path_impl
PKG = Path(__file__).resolve().parent

IMPORT_SOURCES = {"auto", "images", "labelme", "yolo", "coco", "voc"}


def _clean_path_text(v) -> str:
    s = "" if v is None else str(v)
    return s.strip().strip('"').strip("'").strip()


def _resolve_path(p: str | None) -> Path | None:
    return _resolve_path_impl(p, PKG)


def import_into_project(repo, proj: ResolvedProject, opts: dict) -> dict:
    """把外部文件夹的新数据追加到现有项目（自动转换到项目的标注格式）。"""
    raw_src = _clean_path_text(opts.get("source_dir"))
    src_dir = _resolve_path(raw_src)
    if src_dir is None or not src_dir.is_dir():
        raise ValueError(f"数据文件夹不存在: {raw_src or '(空)'}")
    source = str(opts.get("source") or "auto").lower()
    if source not in IMPORT_SOURCES:
        raise ValueError(f"source 只能是 {'/'.join(sorted(IMPORT_SOURCES))}")
    on_conflict = str(opts.get("on_conflict") or "rename")
    if on_conflict not in ("rename", "skip"):
        raise ValueError("on_conflict 只能是 rename / skip")
    split_pref = str(opts.get("split") or "auto")
    if split_pref not in ("auto", "train", "val"):
        raise ValueError("split 只能是 auto / train / val")
    add_classes = bool(opts.get("add_classes", True))
    if proj["image_dir"] is None or not proj["image_dir"].is_dir():
        raise ValueError("项目的图片目录不存在，请先在「项目设置」中配置")

    warnings: list[str] = []
    if source == "images":
        samples = []
        for p in sorted(src_dir.rglob("*"), key=lambda x: str(x).lower()):
            if p.is_file() and p.suffix.lower() in IMG_EXTS:
                samples.append({"image": p,
                                "rel": str(p.relative_to(src_dir)).replace("\\", "/"),
                                "width": 0, "height": 0, "shapes": [],
                                "has_labels": False, "split": None})
    else:
        if source == "auto":
            source = dataset_tools.detect_source(src_dir)
        loaded = dataset_tools.load_samples(src_dir, source, proj["task"],
                                            class_names=proj["classes"])
        samples = loaded["samples"]
        warnings.extend(loaded["warnings"])
    if not samples:
        raise ValueError("源目录中没有找到可导入的图片")

    classes = list(proj["classes"])
    added: list[str] = []
    dropped = 0
    for s in samples:
        kept = []
        for sh in s["shapes"]:
            lab = sh["label"]
            if lab not in classes:
                if add_classes:
                    classes.append(lab)
                    added.append(lab)
                else:
                    dropped += 1
                    continue
            kept.append(sh)
        s["shapes"] = kept
    if dropped:
        warnings.append(f"{dropped} 个标注属于未知类别，已跳过（可勾选自动补充类别）")
    if added:
        repo.update(proj["id"], {"classes": classes})
        proj = repo.get(proj["id"])
        warnings.append("已补充类别: " + ", ".join(sorted(set(added))))

    is_yolo = proj["format"] == "yolo"
    used: dict[str, set[str]] = {}
    if is_yolo:
        for split in ("train", "val"):
            stems: set[str] = set()
            labels_dir = label_base(proj, split)
            for d in (proj["image_dir"] / split, labels_dir / split if labels_dir else None):
                if d and d.is_dir():
                    stems.update(p.stem.lower() for p in d.iterdir() if p.is_file())
            used[split] = stems
    else:
        stems = {p.stem.lower() for p in proj["image_dir"].iterdir() if p.is_file()}
        if proj["label_dir"] and proj["label_dir"] != proj["image_dir"]:
            stems.update(p.stem.lower() for p in proj["label_dir"].iterdir()
                         if p.is_file())
        used[""] = stems

    imported = skipped = 0
    for s in samples:
        split = (split_pref if split_pref != "auto" else (s.get("split") or "train")) \
            if is_yolo else ""
        ext = s["image"].suffix.lower()
        name_rel = s["rel"]
        if is_yolo:
            # 目标划分目录已体现 train/val，文件名里不再重复
            parts = name_rel.split("/", 1)
            if len(parts) > 1 and parts[0] in ("train", "val"):
                name_rel = parts[1]
        name = dataset_tools.dest_name(name_rel, ext, used[split], on_conflict)
        if name is None:
            skipped += 1
            continue
        rel_dest = f"{split}/{name}" if is_yolo else name
        dst = image_path(proj, rel_dest)
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(s["image"], dst)
        if s.get("has_labels"):
            w, h = int(s.get("width") or 0), int(s.get("height") or 0)
            if not w or not h:
                w, h = dataset_tools.image_size(s["image"])
            if w and h:
                write_annotation(proj, rel_dest, s["shapes"], w, h)
            else:
                warnings.append(f"{name}: 读取尺寸失败，未写入标注")
        imported += 1

    return {"ok": True, "format": proj["format"], "source": source,
            "imported": imported, "skipped": skipped,
            "classes_added": sorted(set(added)),
            "warnings": warnings[:200]}


