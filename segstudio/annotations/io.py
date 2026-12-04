"""标注文件读写与格式转换（LabelMe JSON / YOLO txt）。

统一 shape 结构（坐标为原图像素）：
    {"type": "polygon" | "rect" | "obb", "label": str, "points": [[x, y], ...]}
"""
import json
import math
import os
import tempfile
from pathlib import Path

import cv2
import numpy as np

from segstudio.annotations.parse import labelme_to_shape, parse_yolo_line, yolo_to_shape
from segstudio.common import img_stem
from segstudio.contracts import Annotation, Format, Shape, Task

def _images_root(path: Path | None) -> Path | None:
    """找到路径中名为 images 的目录（YOLO 标准布局）。"""
    if path is None:
        return None
    for anc in (path, *path.parents):
        if anc.name.lower() == "images":
            return anc
    return None


def label_rel(image_dir: Path | None, fmt: Format, rel: str) -> str:
    """图片 rel 对应的标注相对路径。

    YOLO 标准布局下把 ``images/train/a.png`` 映射到 ``train/a.txt``，
    这样 image_dir 选数据集根、images、images/train 都能找到 labels 下的标签。
    """
    if fmt != "yolo":
        return img_stem(rel) + ".json"
    img = (image_dir / rel) if image_dir is not None else None
    images_root = _images_root(img)
    if images_root is not None:
        try:
            return img.relative_to(images_root).with_suffix(".txt").as_posix()  # type: ignore[union-attr]
        except ValueError:
            pass
    return Path(rel).with_suffix(".txt").as_posix()


def label_base(image_dir: Path | None, label_dir: Path | None,
               fmt: Format, rel: str = "") -> Path | None:
    """标注根目录；YOLO 未配置 label_dir 时自动推断同级 labels/。"""
    if label_dir:
        return label_dir
    if fmt == "yolo" and image_dir is not None:
        images_root = _images_root(image_dir / rel if rel else image_dir)
        if images_root is not None:
            sibling = images_root.parent / "labels"
            if sibling.is_dir():
                return sibling
    return image_dir


def label_path(image_dir: Path | None, label_dir: Path | None,
               fmt: Format, rel: str) -> Path:
    base = label_base(image_dir, label_dir, fmt, rel)
    return base / label_rel(image_dir, fmt, rel)  # type: ignore[operator]


def image_dims(image_dir: Path, label_dir: Path | None,
               fmt: Format, rel: str) -> tuple[int, int]:
    """图片 (宽, 高)。LabelMe 优先读 JSON 中记录的尺寸。"""
    if fmt == "labelme":
        lp = label_path(image_dir, label_dir, fmt, rel)
        try:
            if lp.exists():
                d = json.loads(lp.read_text(encoding="utf-8"))
                w, h = d.get("imageWidth"), d.get("imageHeight")
                if w and h:
                    return int(w), int(h)
        except Exception:  # noqa: BLE001
            pass
    img = cv2.imread(str(image_dir / rel))
    if img is None:
        return 0, 0
    return img.shape[1], img.shape[0]


def read_annotation(image_dir: Path, label_dir: Path | None, fmt: Format,
                    task: Task, classes: list[str], rel: str) -> Annotation:
    """读标注，返回统一 shape 结构。"""
    w, h = image_dims(image_dir, label_dir, fmt, rel)
    shapes: list[dict] = []
    meta: dict = {}
    lp = label_path(image_dir, label_dir, fmt, rel)
    if lp.exists():
        if fmt == "labelme":
            d = json.loads(lp.read_text(encoding="utf-8"))
            if not isinstance(d, dict) or not isinstance(d.get("shapes", []), list):
                raise ValueError("LabelMe 文件结构无效")
            meta = {"version": d.get("version", "4.0.6"),
                    "flags": d.get("flags", {}),
                    "imagePath": d.get("imagePath", rel)}
            for i, s in enumerate(d.get("shapes", [])):
                try:
                    shapes.append(labelme_to_shape(s, classes))
                except ValueError as e:
                    raise ValueError(f"第 {i + 1} 个 shape 无效: {e}") from None
        else:
            for line_no, line in enumerate(lp.read_text(encoding="utf-8").splitlines(), 1):
                line = line.strip()
                if not line:
                    continue
                try:
                    cls, vals = parse_yolo_line(line)
                    shapes.append(yolo_to_shape(cls, vals, task, classes, w, h))
                except ValueError as e:
                    raise ValueError(f"第 {line_no} 行无效: {e}") from None
    return {"format": fmt, "task": task, "classes": classes,
            "width": w, "height": h, "shapes": shapes, "meta": meta}


def _clamp(v: float, lo: float = 0.0, hi: float = 1.0) -> float:
    return max(lo, min(hi, v))


def polygon_area(pts: list) -> float:
    if len(pts) < 3:
        return 0.0
    s = 0.0
    for i in range(len(pts)):
        x1, y1 = pts[i]
        x2, y2 = pts[(i + 1) % len(pts)]
        s += x1 * y2 - x2 * y1
    return abs(s) / 2


def validate_shape(sh: Shape, task: Task) -> None:
    """检查图形是否有有效面积，不合法时抛 ValueError。"""
    typ = sh.get("type")
    pts = sh.get("points") or []
    if typ == "rect":
        if len(pts) < 2:
            raise ValueError("矩形至少需要两个角点")
        (x1, y1), (x2, y2) = pts[0], pts[-1]
        if abs(x2 - x1) < 1e-6 or abs(y2 - y1) < 1e-6:
            raise ValueError("矩形宽或高为 0")
        return
    if typ == "polygon":
        if len(pts) < 3:
            raise ValueError("多边形至少需要 3 个点")
        if polygon_area(pts) < 1e-6:
            raise ValueError("多边形面积为 0")
        if task == "detect":
            xs = [p[0] for p in pts]
            ys = [p[1] for p in pts]
            if max(xs) - min(xs) < 1e-6 or max(ys) - min(ys) < 1e-6:
                raise ValueError("多边形外接框宽或高为 0")
        return
    if typ == "obb":
        if len(pts) < 3:
            raise ValueError("旋转框至少需要 3 个点")
        if polygon_area(pts) < 1e-6:
            raise ValueError("旋转框面积为 0")
        return
    raise ValueError(f"不支持的图形类型: {typ}")


def shape_to_yolo_line(sh: Shape, w: int, h: int,
                       task: Task, classes: list[str]) -> str | None:
    """单个 shape -> 一行 YOLO 标签（归一化）。无效时返回 None。"""
    if not w or not h:
        return None
    label = sh.get("label", "")
    if label not in classes:
        return None
    idx = classes.index(label)
    pts = sh.get("points") or []
    if not pts:
        return None
    if sh.get("type") == "rect":
        (x1, y1), (x2, y2) = pts[0], pts[-1]
    else:
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        x1, x2 = min(xs), max(xs)
        y1, y2 = min(ys), max(ys)

    if task == "detect":
        bw, bh = abs(x2 - x1) / w, abs(y2 - y1) / h
        if bw <= 0 or bh <= 0:
            return None
        cx = _clamp((x1 + x2) / 2 / w)
        cy = _clamp((y1 + y2) / 2 / h)
        return f"{idx} {cx:.6f} {cy:.6f} {_clamp(bw):.6f} {_clamp(bh):.6f}"

    if sh.get("type") == "rect":
        pts = [[x1, y1], [x2, y1], [x2, y2], [x1, y2]]

    if task == "obb":
        if len(pts) != 4:
            try:
                rect = cv2.minAreaRect(np.array(pts, dtype=np.float32))
                pts = [[float(x), float(y)] for x, y in cv2.boxPoints(rect)]
            except Exception:  # noqa: BLE001
                return None
        vals = [v for p in pts[:4]
                for v in (_clamp(p[0] / w), _clamp(p[1] / h))]
        return f"{idx} " + " ".join(f"{v:.6f}" for v in vals)

    if len(pts) < 3:
        return None
    vals = [v for p in pts for v in (_clamp(p[0] / w), _clamp(p[1] / h))]
    return f"{idx} " + " ".join(f"{v:.6f}" for v in vals)


def shape_to_labelme(sh: Shape) -> dict:
    typ = "rectangle" if sh.get("type") == "rect" else "polygon"
    pts = sh.get("points") or []
    if sh.get("type") == "rect" and len(pts) >= 2:
        pts = [pts[0], pts[-1]]
    return {
        "label": sh.get("label", "object"),
        "points": [[float(p[0]), float(p[1])] for p in pts],
        "group_id": None,
        "description": "",
        "shape_type": typ,
        "flags": {},
        "mask": None,
    }


def encode_yolo_annotation(shapes: list[Shape], w: int, h: int, task: Task,
                           classes: list[str], *, strict: bool = True) -> str:
    """把 shapes 编码成 YOLO txt 内容。

    strict=True 用于编辑器保存：任一 shape 无法编码就抛 ValueError；
    strict=False 用于数据集导出：跳过无法编码的 shape。
    """
    lines = []
    for i, sh in enumerate(shapes):
        line = shape_to_yolo_line(sh, w, h, task, classes)
        if line is None:
            if strict:
                raise ValueError(f"第 {i + 1} 个标注无法转换为 YOLO 格式")
            continue
        lines.append(line)
    return "\n".join(lines) + ("\n" if lines else "")


def encode_labelme_annotation(shapes: list[Shape], image_path: str, w: int, h: int,
                              *, reviewed: bool = True) -> str:
    """把 shapes 编码成 LabelMe JSON 文本（编辑器保存 / 数据集导出共用）。"""
    doc = {
        "version": "4.0.6",
        "flags": {"reviewed": True} if reviewed else {},
        "shapes": [shape_to_labelme(s) for s in shapes],
        "imagePath": image_path,
        "imageHeight": h,
        "imageWidth": w,
        "imageData": None,
    }
    return json.dumps(doc, ensure_ascii=False, indent=2)


def _atomic_write_text(path: Path, text: str) -> None:
    fd, name = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp",
                                dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(text)
        os.replace(name, path)
    except Exception:
        try:
            os.unlink(name)
        except OSError:
            pass
        raise


def write_annotation(image_dir: Path, label_dir: Path | None, fmt: Format,
                     task: Task, classes: list[str], rel: str,
                     shapes: list[Shape], w: int, h: int) -> None:
    """把统一 shape 写回原生格式（整批校验通过后才原子写入）。"""
    if not (math.isfinite(w) and math.isfinite(h)) or w <= 0 or h <= 0:
        raise ValueError("图片宽高无效，无法保存标注")
    missing = sorted({str(s.get("label", "")) for s in shapes
                      if s.get("label") not in classes})
    if missing:
        raise ValueError("标注类别不在项目中: " + ", ".join(missing))
    for i, s in enumerate(shapes):
        for p in s.get("points") or []:
            try:
                x, y = float(p[0]), float(p[1])
            except (TypeError, ValueError, IndexError):
                raise ValueError(f"第 {i + 1} 个标注点格式无效") from None
            if not (math.isfinite(x) and math.isfinite(y)):
                raise ValueError(f"第 {i + 1} 个标注坐标不是有限数值")
        try:
            validate_shape(s, task)
        except ValueError as e:
            raise ValueError(f"第 {i + 1} 个标注无效: {e}") from None
    lp = label_path(image_dir, label_dir, fmt, rel)
    lp.parent.mkdir(parents=True, exist_ok=True)
    if fmt == "labelme":
        text = encode_labelme_annotation(shapes, rel, w, h)
    else:
        text = encode_yolo_annotation(shapes, w, h, task, classes)
    _atomic_write_text(lp, text)
