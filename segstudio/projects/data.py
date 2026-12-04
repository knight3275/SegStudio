"""项目数据访问：图片列表、路径解析、标注读写包装。"""
from pathlib import Path

import segstudio.annotations.io as annotation_io
from segstudio.common import IMG_EXTS, safe_rel
from segstudio.contracts import Annotation, ImageEntry, ResolvedProject, Shape

def image_path(proj: ResolvedProject, rel: str) -> Path:
    return proj["image_dir"] / rel


def label_path(proj: ResolvedProject, rel: str) -> Path:
    return annotation_io.label_path(proj["image_dir"], proj["label_dir"],
                                    proj["format"], rel)


def label_rel(proj: ResolvedProject, rel: str) -> str:
    return annotation_io.label_rel(proj["image_dir"], proj["format"], rel)


def rel_ok(proj: ResolvedProject, rel: str) -> bool:
    """图片与标注路径都必须在项目目录内。"""
    if safe_rel(proj["image_dir"], rel) is None:
        return False
    return safe_rel(label_base(proj, rel), label_rel(proj, rel)) is not None


def project_context(proj) -> tuple:
    """影响任务结果的配置快照；用于检测运行期间项目是否被修改。"""
    return tuple(str(proj.get(k)) for k in
                 ("image_dir", "label_dir", "format", "task", "classes"))


def label_base(proj: ResolvedProject, rel: str = "") -> Path | None:
    return annotation_io.label_base(proj["image_dir"], proj["label_dir"],
                                    proj["format"], rel)


def read_annotation(proj: ResolvedProject, rel: str) -> Annotation:
    return annotation_io.read_annotation(proj["image_dir"], proj["label_dir"],
                                         proj["format"], proj["task"],
                                         proj["classes"], rel)


def write_annotation(proj: ResolvedProject, rel: str, shapes: list[Shape],
                     w: int, h: int) -> None:
    annotation_io.write_annotation(proj["image_dir"], proj["label_dir"],
                                   proj["format"], proj["task"], proj["classes"],
                                   rel, shapes, w, h)


def list_images(proj: ResolvedProject) -> list[ImageEntry]:
    """返回 [{rel, split, name, has_label}]。rel 作为图片唯一 id。

    - LabelMe：递归扫描 image_dir，标注 JSON 与图片同目录同名（或 label_dir 镜像）。
    - YOLO：优先 images/train、images/val；没有分层时退回直接扫描 image_dir。
    """
    img_dir = proj["image_dir"]
    if img_dir is None or not img_dir.exists():
        return []
    out = []
    if proj["format"] == "labelme":
        files = [f for f in img_dir.rglob("*")
                 if f.is_file() and f.suffix.lower() in IMG_EXTS]
        for f in sorted(files, key=lambda x: str(x).lower()):
            rel = f.relative_to(img_dir).as_posix()
            has_label = label_path(proj, rel).exists()
            out.append({"rel": rel, "split": None, "name": f.name, "has_label": has_label})
    else:
        bases = [(split, img_dir / split) for split in ("train", "val")
                 if (img_dir / split).is_dir()]
        if not bases:
            bases = [(None, img_dir)]
        default_split = img_dir.name if img_dir.name in ("train", "val") else None
        for split, sub in bases:
            files = [f for f in sub.rglob("*")
                     if f.is_file() and f.suffix.lower() in IMG_EXTS]
            for f in sorted(files, key=lambda x: str(x).lower()):
                rel = f.relative_to(img_dir).as_posix()
                has_label = label_path(proj, rel).exists()
                # 数据集根目录 / images / images 直接选 train 时都要能识别划分
                sub_split = split or default_split or next(
                    (p for p in rel.split("/") if p in ("train", "val")), None)
                out.append({"rel": rel, "split": sub_split, "name": f.name,
                            "has_label": has_label})
    return out


def project_stats(proj: ResolvedProject) -> dict:
    try:
        listing = list_images(proj)
    except Exception as e:  # noqa: BLE001
        return {"image_count": 0, "labeled_count": 0, "unlabeled_count": 0,
                "splits": [], "error": str(e)}
    return {
        "image_count": len(listing),
        "labeled_count": sum(1 for x in listing if x["has_label"]),
        "unlabeled_count": sum(1 for x in listing if not x["has_label"]),
        "splits": sorted({x["split"] for x in listing if x["split"]}),
    }
