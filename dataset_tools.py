"""数据集整理 / 格式转换。

支持源格式：LabelMe JSON、YOLO txt、COCO JSON、Pascal VOC XML（可自动识别）。
支持目标：YOLO 训练集（images/labels + data.yaml）和/或 LabelMe（图片 + 同名 JSON）。
按比例自动划分 train/val，并尽量按类别组合分层抽样。

只读取源目录，所有产物写到输出目录；输出目录必须不存在或为空。
"""
import json
import random
import re
import shutil
import xml.etree.ElementTree as ET
from collections import defaultdict
from pathlib import Path

import annotation_io
from common import IMG_EXTS
from contracts import LoadResult, Shape, Task
SOURCES = {"auto", "labelme", "yolo", "coco", "voc"}
TARGETS = {"yolo", "labelme", "both"}
TASKS = {"detect", "segment", "obb"}


class Stopped(Exception):
    """用户主动停止。"""


# --------------------------------------------------------------------------- #
#  通用工具
# --------------------------------------------------------------------------- #
def image_size(path: Path) -> tuple[int, int]:
    try:
        from PIL import Image
        with Image.open(path) as im:
            return im.size
    except Exception:  # noqa: BLE001
        pass
    try:
        import cv2
        img = cv2.imread(str(path))
        if img is not None:
            return img.shape[1], img.shape[0]
    except Exception:  # noqa: BLE001
        pass
    return 0, 0


def _iter_files(root: Path, exts: set[str], max_n: int = 200):
    n = 0
    for p in root.rglob("*"):
        if p.is_file() and p.suffix.lower() in exts:
            yield p
            n += 1
            if n >= max_n:
                return


def _norm_rel(path: Path, root: Path) -> str:
    return str(path.relative_to(root)).replace("\\", "/")


def _parse_classes_text(v) -> list[str]:
    if isinstance(v, str):
        v = re.split(r"[,，\n]", v)
    return [str(x).strip() for x in (v or []) if str(x).strip()]


def _parse_data_yaml(path: Path) -> list[str]:
    """从 data.yaml 里读取 names 列表（支持 dict / list / 行内数组写法）。"""
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except Exception:  # noqa: BLE001
        return []
    entries: list[tuple[int, str]] = []
    seq: list[str] = []
    in_names = False
    for line in lines:
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        if not in_names:
            if s.startswith("names:"):
                rest = s[len("names:"):].strip()
                in_names = True
                if rest.startswith("["):
                    inner = rest.strip("[]")
                    return [x.strip().strip("'\"") for x in inner.split(",") if x.strip()]
            continue
        if not (line.startswith((" ", "\t")) or s.startswith("-")):
            break
        if s.startswith("-"):
            seq.append(s[1:].strip().strip("'\""))
        elif ":" in s:
            k, v = s.split(":", 1)
            try:
                entries.append((int(k.strip()), v.strip().strip("'\"")))
            except ValueError:
                seq.append(v.strip().strip("'\""))
        else:
            seq.append(s.strip("'\""))
    if entries:
        return [name for _, name in sorted(entries)]
    return seq


# --------------------------------------------------------------------------- #
#  源格式识别
# --------------------------------------------------------------------------- #
def read_classes(root: Path, extra_dirs: tuple = ()) -> list[str]:
    """从 data.yaml 或 classes.txt 读取类别名（找不到返回空列表）。"""
    cands = [root / "data.yaml", root / "classes.txt",
             root.parent / "data.yaml", root.parent / "classes.txt"]
    for d in extra_dirs:
        if d:
            cands.extend([d / "data.yaml", d / "classes.txt"])
    seen = set()
    for p in cands:
        key = str(p)
        if key in seen or not p.is_file():
            continue
        seen.add(key)
        try:
            if p.name == "data.yaml":
                names = _parse_data_yaml(p)
            else:
                names = [ln.strip() for ln in p.read_text(encoding="utf-8").splitlines()
                         if ln.strip()]
        except Exception:  # noqa: BLE001
            continue
        if names:
            return names
    return []


def _candidate_jsons(root: Path) -> list[Path]:
    out = []
    for p in (root, root / "annotations"):
        if p.is_dir():
            out.extend(sorted(p.glob("*.json")))
    return out


def _yolo_layout(root: Path):
    """返回 (images_root, labels_root|None) 或 None。"""
    if (root / "images").is_dir():
        labels = root / "labels"
        return root / "images", (labels if labels.is_dir() else None)
    if root.name.lower() in ("images", "imgs") and (root.parent / "labels").is_dir():
        return root, root.parent / "labels"
    if root.parent.name.lower() in ("images", "imgs"):
        labels_root = root.parent.parent / "labels"
        if (labels_root / root.name).is_dir():
            return root, labels_root / root.name
        if labels_root.is_dir():
            return root, labels_root
    if (root / "labels").is_dir():
        return root, root / "labels"
    if any(p.suffix.lower() in IMG_EXTS for p in root.iterdir() if p.is_file()) \
            and (any(root.glob("*.txt")) or (root.parent / "labels").is_dir()):
        return root, (root if any(root.glob("*.txt")) else root.parent / "labels")
    return None


def infer_task(root: Path, source: str | None = None,
               label_dir: Path | None = None) -> Task | None:
    """根据标注内容推断任务类型，无法可靠判断时返回 None。

    - YOLO：class + 4 个数 → detect；class + 多个点（非 8 个数）→ segment
    - LabelMe：只有 rectangle → detect；出现 polygon → segment
    - VOC → detect
    """
    if source is None:
        try:
            source = detect_source(root)
        except ValueError:
            return None
    if source == "voc":
        return "detect"
    if source == "yolo":
        layout = _yolo_layout(root)
        labels = label_dir or (layout[1] if layout else None)
        if labels is None:
            return None
        counts: set[int] = set()
        seen = 0
        for f in _iter_files(labels, {".txt"}, max_n=60):
            if f.name.lower() == "classes.txt":
                continue
            try:
                for line in f.read_text(encoding="utf-8").splitlines():
                    parts = line.split()
                    if len(parts) >= 2:
                        counts.add(len(parts))
                        seen += 1
                        break
            except OSError:
                continue
            if seen >= 20:
                break
        if not counts:
            return None
        if counts == {5}:
            return "detect"
        if 9 in counts:
            # 8 个坐标既可能是 OBB，也可能是 4 点多边形，无法仅凭行内容区分
            return None
        if all(c > 5 for c in counts):
            return "segment"
        return None
    if source == "labelme":
        kinds: set[str] = set()
        for j in _iter_files(root, {".json"}, max_n=50):
            try:
                d = json.loads(j.read_text(encoding="utf-8"))
            except Exception:  # noqa: BLE001
                continue
            if not isinstance(d, dict) or "shapes" not in d:
                continue
            for s in d.get("shapes", []):
                st = s.get("shape_type", "polygon")
                if st == "rectangle":
                    kinds.add("rect")
                elif st in ("polygon", "linestrip"):
                    kinds.add("polygon")
            if "polygon" in kinds:
                break
        if "polygon" in kinds:
            return "segment"
        if kinds == {"rect"}:
            return "detect"
    return None


def detect_source(root: Path) -> str:
    """自动识别源格式：coco / voc / yolo / labelme。"""
    for j in _candidate_jsons(root):
        try:
            d = json.loads(j.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001
            continue
        if isinstance(d, dict) and "images" in d and "annotations" in d:
            return "coco"
    for x in _iter_files(root, {".xml"}, max_n=200):
        try:
            if b"<annotation" in x.read_bytes()[:400]:
                return "voc"
        except OSError:
            continue
    if _yolo_layout(root) is not None:
        return "yolo"
    for j in _iter_files(root, {".json"}, max_n=50):
        try:
            d = json.loads(j.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001
            continue
        if isinstance(d, dict) and "shapes" in d:
            return "labelme"
    raise ValueError("无法自动识别数据格式，请在页面上手动指定源格式")


# --------------------------------------------------------------------------- #
#  各格式读取 -> [{"image","rel","width","height","shapes"}]
#  shape: {"type": polygon|rect|obb, "label": str, "points": [[x,y],...]}（像素坐标）
# --------------------------------------------------------------------------- #
def load_labelme(root: Path, label_dir=None) -> LoadResult:
    warnings: list[str] = []
    samples, classes = [], []
    no_json = unsupported = 0
    label_base = Path(label_dir) if label_dir else None
    files = sorted((p for p in root.rglob("*")
                    if p.is_file() and p.suffix.lower() in IMG_EXTS),
                   key=lambda x: str(x).lower())
    for img in files:
        rel = _norm_rel(img, root)
        jp = (label_base / Path(rel).with_suffix(".json")) if label_base else img.with_suffix(".json")
        w = h = 0
        shapes = []
        if jp.exists():
            try:
                d = json.loads(jp.read_text(encoding="utf-8"))
            except Exception as e:  # noqa: BLE001
                warnings.append(f"{jp.name}: JSON 解析失败 ({e})")
                d = {}
            w, h = int(d.get("imageWidth") or 0), int(d.get("imageHeight") or 0)
            for s in d.get("shapes", []):
                st = s.get("shape_type", "polygon")
                pts = s.get("points") or []
                if st in ("polygon", "linestrip"):
                    typ = "polygon"
                elif st == "rectangle":
                    typ = "rect"
                else:
                    unsupported += 1
                    continue
                if len(pts) < 2:
                    continue
                label = str(s.get("label") or "object")
                shapes.append({"type": typ, "label": label,
                               "points": [[float(p[0]), float(p[1])] for p in pts]})
                if label not in classes:
                    classes.append(label)
        else:
            no_json += 1
        if not w or not h:
            w, h = image_size(img)
        if not w or not h:
            warnings.append(f"{img.name}: 读取图片尺寸失败，跳过")
            continue
        samples.append({"image": img, "rel": rel,
                        "width": w, "height": h, "shapes": shapes,
                        "has_labels": jp.exists(), "split": None})
    if no_json:
        warnings.append(f"{no_json} 张图片没有同名 JSON，按无标注处理")
    if unsupported:
        warnings.append(f"共跳过 {unsupported} 个不支持的 shape（仅支持 polygon / rectangle）")
    return {"samples": samples, "classes": classes, "warnings": warnings}


def load_yolo(root: Path, task: Task, class_names=None,
              label_dir=None) -> LoadResult:
    warnings: list[str] = []
    if label_dir:
        labels_root = Path(label_dir)
        images_root = root / "images" if (root / "images").is_dir() else root
    else:
        layout = _yolo_layout(root)
        if layout is None:
            raise ValueError("没有找到 YOLO 的 images/ 与 labels/ 目录结构")
        images_root, labels_root = layout
    classes = []
    for y in (root / "data.yaml", root.parent / "data.yaml", images_root.parent / "data.yaml"):
        if y.is_file():
            classes = _parse_data_yaml(y)
            if classes:
                break
    if not classes:
        # 其次读取 classes.txt（YOLO 数据集常把类别名放这里）
        classes = read_classes(images_root, (root, labels_root))
    if not classes and class_names:
        # 都没有时，按类别 id 对应目标项目已有的类别名
        classes = list(class_names)
    base_classes = list(classes)   # 解码时固定，不再边解码边追加
    extra_classes: list[str] = []
    samples = []
    no_label = 0
    files = sorted((p for p in images_root.rglob("*")
                    if p.is_file() and p.suffix.lower() in IMG_EXTS),
                   key=lambda x: str(x).lower())
    for img in files:
        rel = _norm_rel(img, images_root)
        if labels_root is not None:
            # 统一映射：images/train/a.png、images 下的 train/a.png、
            # 以及 images/train 直接作为根目录时，都能找到 labels 下的标签
            lp = annotation_io.label_path(images_root, labels_root, "yolo", rel)
            if not lp.exists():
                alt = labels_root / Path(rel).with_suffix(".txt")
                if alt.exists():
                    lp = alt
        else:
            lp = img.with_suffix(".txt")
        w, h = image_size(img)
        if not w or not h:
            warnings.append(f"{img.name}: 读取图片尺寸失败，跳过")
            continue
        shapes = []
        if not lp.exists():
            no_label += 1
        else:
            try:
                lines = lp.read_text(encoding="utf-8").splitlines()
            except Exception as e:  # noqa: BLE001
                warnings.append(f"{lp.name}: 读取失败 ({e})")
                lines = []
            for line in lines:
                parts = line.split()
                if len(parts) < 5:
                    continue
                try:
                    cls = int(float(parts[0]))
                    vals = [float(x) for x in parts[1:]]
                except ValueError:
                    warnings.append(f"{lp.name}: 跳过无法解析的行: {line.strip()[:60]}")
                    continue
                label = (base_classes[cls] if 0 <= cls < len(base_classes)
                         else f"class{cls}")
                if label not in base_classes and label not in extra_classes:
                    extra_classes.append(label)
                if len(vals) == 4:
                    cx, cy, bw, bh = vals
                    x1, y1 = (cx - bw / 2) * w, (cy - bh / 2) * h
                    x2, y2 = (cx + bw / 2) * w, (cy + bh / 2) * h
                    shapes.append({"type": "rect", "label": label,
                                   "points": [[x1, y1], [x2, y2]]})
                elif len(vals) >= 6 and len(vals) % 2 == 0:
                    pts = [[vals[i] * w, vals[i + 1] * h] for i in range(0, len(vals), 2)]
                    typ = "obb" if task == "obb" and len(pts) == 4 else "polygon"
                    shapes.append({"type": typ, "label": label, "points": pts})
                else:
                    warnings.append(f"{lp.name}: 跳过点数不完整的行")
        parts = rel.split("/", 1)
        split = parts[0] if len(parts) > 1 and parts[0] in ("train", "val") else None
        samples.append({"image": img, "rel": rel,
                        "width": w, "height": h, "shapes": shapes,
                        "has_labels": lp.exists(), "split": split})
    if no_label:
        warnings.append(f"{no_label} 张图片没有对应标签文件，按无标注处理")
    return {"samples": samples, "classes": base_classes + extra_classes,
            "warnings": warnings}


def load_samples(root: Path, source: str, task: Task, *,
                 class_names=None, label_dir: Path | None = None) -> LoadResult:
    """统一加载入口：各格式解析逻辑独立，返回结构一致。"""
    if source == "labelme":
        return load_labelme(root, label_dir=label_dir)
    if source == "yolo":
        return load_yolo(root, task, class_names=class_names,
                         label_dir=label_dir)
    if source == "coco":
        return load_coco(root, task)
    if source == "voc":
        return load_voc(root)
    raise ValueError(f"不支持的源格式: {source}")


def _coco_json(root: Path) -> Path:
    for j in _candidate_jsons(root):
        try:
            d = json.loads(j.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001
            continue
        if isinstance(d, dict) and "images" in d and "annotations" in d:
            return j
    jsons = list(_iter_files(root, {".json"}, max_n=20))
    for j in jsons:
        try:
            d = json.loads(j.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001
            continue
        if isinstance(d, dict) and "images" in d and "annotations" in d:
            return j
    raise ValueError("没有找到 COCO 格式的 JSON（需包含 images 和 annotations）")


def load_coco(root: Path, task: Task) -> LoadResult:
    warnings: list[str] = []
    j = _coco_json(root)
    d = json.loads(j.read_text(encoding="utf-8"))
    cats = {c["id"]: str(c.get("name", c["id"])) for c in d.get("categories", [])}
    classes = [cats[c["id"]] for c in d.get("categories", []) if c["id"] in cats]
    images = {im["id"]: im for im in d.get("images", [])}
    anns = defaultdict(list)
    for a in d.get("annotations", []):
        anns[a.get("image_id")].append(a)

    first_name = next(iter(images.values()), {}).get("file_name", "")
    bases = [root, j.parent, root / "images", j.parent / "images", j.parent.parent / "images"]
    base = next((b for b in bases if first_name and (b / first_name).is_file()), root)

    samples = []
    for iid, im in sorted(images.items(), key=lambda kv: str(kv[1].get("file_name", ""))):
        fn = im.get("file_name", "")
        img = base / fn
        if not img.is_file():
            img = root / fn
        if not img.is_file():
            warnings.append(f"找不到图片: {fn}")
            continue
        w = int(im.get("width") or 0)
        h = int(im.get("height") or 0)
        if not w or not h:
            w, h = image_size(img)
        if not w or not h:
            warnings.append(f"{fn}: 读取图片尺寸失败，跳过")
            continue
        shapes = []
        for a in anns.get(iid, []):
            label = cats.get(a.get("category_id"), f"class{a.get('category_id')}")
            if label not in classes:
                classes.append(label)
            seg = a.get("segmentation")
            if task == "segment" and isinstance(seg, list) and seg:
                for poly in seg:
                    if len(poly) >= 6:
                        pts = [[float(poly[i]), float(poly[i + 1])] for i in range(0, len(poly) - 1, 2)]
                        shapes.append({"type": "polygon", "label": label, "points": pts})
                if seg and isinstance(seg[0], list) and len(seg[0]) >= 6:
                    continue
            bbox = a.get("bbox")
            if bbox and len(bbox) == 4:
                x, y, bw, bh = [float(v) for v in bbox]
                shapes.append({"type": "rect", "label": label,
                               "points": [[x, y], [x + bw, y + bh]]})
            elif task == "segment":
                warnings.append(f"{fn}: 标注缺少 segmentation/bbox，跳过")
        samples.append({"image": img, "rel": _norm_rel(img, root) if img.is_relative_to(root) else img.name,
                        "width": w, "height": h, "shapes": shapes,
                        "has_labels": bool(anns.get(iid)), "split": None})
    return {"samples": samples, "classes": classes, "warnings": warnings}


def load_voc(root: Path) -> LoadResult:
    warnings: list[str] = []
    xmls = sorted(root.rglob("*.xml"), key=lambda x: str(x).lower())
    if not xmls:
        raise ValueError("没有找到 VOC 的 *.xml 标注文件")
    index = {}
    for p in root.rglob("*"):
        if p.is_file() and p.suffix.lower() in IMG_EXTS:
            index.setdefault(p.name, p)
            index.setdefault(p.stem, p)
    samples, classes = [], []
    for xp in xmls:
        try:
            tree = ET.parse(xp)
            node = tree.getroot()
        except Exception as e:  # noqa: BLE001
            warnings.append(f"{xp.name}: XML 解析失败 ({e})")
            continue
        fn = (node.findtext("filename") or "").strip()
        img = index.get(fn) or index.get(Path(fn).stem)
        if img is None:
            img = xp.parent / fn
        if img is None or not img.is_file():
            warnings.append(f"{xp.name}: 找不到对应图片 ({fn or 'filename 为空'})")
            continue
        w = int(node.findtext("size/width") or 0)
        h = int(node.findtext("size/height") or 0)
        if not w or not h:
            w, h = image_size(img)
        if not w or not h:
            warnings.append(f"{img.name}: 读取图片尺寸失败，跳过")
            continue
        shapes = []
        for obj in node.findall("object"):
            label = (obj.findtext("name") or "object").strip()
            bb = obj.find("bndbox")
            if bb is None:
                continue
            try:
                x1 = float(bb.findtext("xmin"))
                y1 = float(bb.findtext("ymin"))
                x2 = float(bb.findtext("xmax"))
                y2 = float(bb.findtext("ymax"))
            except (TypeError, ValueError):
                warnings.append(f"{xp.name}: 跳过无效 bndbox")
                continue
            shapes.append({"type": "rect", "label": label, "points": [[x1, y1], [x2, y2]]})
            if label not in classes:
                classes.append(label)
        rel = _norm_rel(img, root) if img.is_relative_to(root) else img.name
        samples.append({"image": img, "rel": rel, "width": w, "height": h, "shapes": shapes,
                        "has_labels": True, "split": None})
    return {"samples": samples, "classes": classes, "warnings": warnings}


# --------------------------------------------------------------------------- #
#  标注转换（统一由 annotation_io 实现）
# --------------------------------------------------------------------------- #
def shape_to_yolo(sh: Shape, w: int, h: int,
                  task: Task, classes: list[str]) -> str | None:
    return annotation_io.shape_to_yolo_line(sh, w, h, task, classes)


def shape_to_labelme(sh: Shape) -> dict:
    return annotation_io.shape_to_labelme(sh)


def _safe_stem(rel: str) -> str:
    stem = rel.rsplit(".", 1)[0]
    stem = stem.replace("/", "__").replace("\\", "__")
    return re.sub(r'[<>:"|?*]', "_", stem)


def _dest_name(rel: str, ext: str, used: set[str]) -> str:
    """按「不含扩展名的 stem」判重，避免 .jpg/.png 同名导致标签互相覆盖。"""
    base = _safe_stem(rel)
    stem = base
    n = 1
    while stem.lower() in used:
        stem = f"{base}__{n}"
        n += 1
    used.add(stem.lower())
    return stem + ext


# --------------------------------------------------------------------------- #
#  划分 / 类别
# --------------------------------------------------------------------------- #
def split_samples(samples: list[dict], val_ratio: float, seed: int):
    if val_ratio <= 0:
        return [(s, "train") for s in samples]
    groups = defaultdict(list)
    for s in samples:
        key = tuple(sorted({sh["label"] for sh in s["shapes"]}))
        groups[key].append(s)
    rnd = random.Random(seed)
    pairs = []
    for _, items in groups.items():
        rnd.shuffle(items)
        n_val = int(round(len(items) * val_ratio))
        if len(items) > 1:
            n_val = max(1, n_val)
        else:
            n_val = 0
        for i, s in enumerate(items):
            pairs.append((s, "val" if i < n_val else "train"))
    if len(pairs) >= 2 and not any(sp == "val" for _, sp in pairs):
        i = rnd.randrange(len(pairs))
        pairs[i] = (pairs[i][0], "val")
    return pairs


def build_classes(user_classes, source_classes, samples, warnings: list[str]) -> list[str]:
    classes = list(user_classes) if user_classes else list(source_classes)
    seen = set(classes)
    extra = []
    for s in samples:
        for sh in s["shapes"]:
            if sh["label"] not in seen:
                seen.add(sh["label"])
                classes.append(sh["label"])
                extra.append(sh["label"])
    if extra:
        warnings.append("自动补充类别: " + ", ".join(extra))
    return classes


# --------------------------------------------------------------------------- #
#  主流程
# --------------------------------------------------------------------------- #
def _resolve_label_dir(body: dict) -> Path | None:
    raw = str(body.get("label_dir") or "").strip()
    if not raw:
        return None
    p = Path(raw).expanduser().resolve()
    if not p.is_dir():
        raise ValueError(f"标注目录不存在: {p}")
    return p


def validate_scan(body: dict) -> dict:
    """转换前的轻量校验（只要输入目录，不需要输出目录）。"""
    source = str(body.get("source") or "auto").lower()
    task = str(body.get("task") or "detect").lower()
    if source not in SOURCES:
        raise ValueError(f"source 只能是 {'/'.join(sorted(SOURCES))}")
    if task not in TASKS:
        raise ValueError(f"task 只能是 {'/'.join(sorted(TASKS))}")
    inp = str(body.get("input_dir") or "").strip()
    if not inp:
        raise ValueError("输入目录不能为空")
    input_dir = Path(inp).expanduser().resolve()
    if not input_dir.is_dir():
        raise ValueError(f"输入目录不存在: {input_dir}")
    label_dir = _resolve_label_dir(body)
    return {"source": source, "task": task, "input_dir": str(input_dir),
            "label_dir": str(label_dir) if label_dir else None,
            "classes": _parse_classes_text(body.get("classes"))}


def scan(cfg: dict) -> dict:
    """统计图片与标注数量，供转换前询问「漏标注/背景样本」怎么处理。"""
    input_dir = Path(cfg["input_dir"])
    source = cfg["source"]
    if source == "auto":
        source = detect_source(input_dir)
    task = cfg["task"]
    label_dir = Path(cfg["label_dir"]) if cfg.get("label_dir") else None
    warnings: list[str] = []
    loaded = load_samples(input_dir, source, task,
                          class_names=cfg.get("classes") or None,
                          label_dir=label_dir)
    samples, src_classes = loaded["samples"], loaded["classes"]
    warnings.extend(loaded["warnings"])
    classes = build_classes(cfg.get("classes"), src_classes, samples, warnings)
    unlabeled = [s for s in samples if not s.get("has_labels")]
    return {
        "source": source,
        "task": task,
        "total": len(samples),
        "labeled": len(samples) - len(unlabeled),
        "unlabeled": len(unlabeled),
        "unlabeled_samples": [s["rel"] for s in unlabeled[:10]],
        "classes": classes,
        "warnings": warnings[:50],
    }


def validate_config(body: dict) -> dict:
    source = str(body.get("source") or "auto").lower()
    target = str(body.get("target") or "yolo").lower()
    task = str(body.get("task") or "detect").lower()
    if source not in SOURCES:
        raise ValueError(f"source 只能是 {'/'.join(sorted(SOURCES))}")
    if target not in TARGETS:
        raise ValueError(f"target 只能是 {'/'.join(sorted(TARGETS))}")
    if task not in TASKS:
        raise ValueError(f"task 只能是 {'/'.join(sorted(TASKS))}")
    inp = str(body.get("input_dir") or "").strip()
    out = str(body.get("output_dir") or "").strip()
    if not inp:
        raise ValueError("输入目录不能为空")
    if not out:
        raise ValueError("输出目录不能为空")
    input_dir = Path(inp).expanduser().resolve()
    output_dir = Path(out).expanduser().resolve()
    if not input_dir.is_dir():
        raise ValueError(f"输入目录不存在: {input_dir}")
    if output_dir.exists():
        if not output_dir.is_dir():
            raise ValueError(f"输出路径不是目录: {output_dir}")
        if any(output_dir.iterdir()):
            raise ValueError("输出目录必须为空或不存在，请换一个目录")
    if output_dir == input_dir or input_dir in output_dir.parents or output_dir in input_dir.parents:
        raise ValueError("输出目录不能与输入目录相同或互相包含")
    try:
        val_ratio = float(body.get("val_ratio", 0.2))
    except (TypeError, ValueError):
        raise ValueError("val 比例必须是数字") from None
    if not 0 <= val_ratio <= 0.9:
        raise ValueError("val 比例应在 0~0.9 之间")
    try:
        seed = int(body.get("seed", 42))
    except (TypeError, ValueError):
        raise ValueError("随机种子必须是整数") from None
    layout = str(body.get("layout") or "nested").lower()
    if layout not in ("nested", "flat"):
        raise ValueError("layout 只能是 nested / flat")
    if layout == "flat" and target != "yolo":
        raise ValueError("layout=flat 仅支持 target=yolo")
    label_dir = _resolve_label_dir(body)
    return {
        "source": source, "target": target, "task": task,
        "input_dir": str(input_dir), "output_dir": str(output_dir),
        "label_dir": str(label_dir) if label_dir else None,
        "classes": _parse_classes_text(body.get("classes")),
        "val_ratio": val_ratio, "seed": seed, "layout": layout,
        "include_unlabeled": bool(body.get("include_unlabeled", True)),
    }


def convert(cfg: dict, log, progress, should_stop) -> dict:
    input_dir = Path(cfg["input_dir"])
    output_dir = Path(cfg["output_dir"])
    source = cfg["source"]
    if source == "auto":
        source = detect_source(input_dir)
        log(f"自动识别源格式: {source}")
    else:
        log(f"源格式: {source}")
    task = cfg["task"]
    label_dir = Path(cfg["label_dir"]) if cfg.get("label_dir") else None
    warnings: list[str] = []
    log("正在扫描标注…")
    loaded = load_samples(input_dir, source, task,
                          class_names=cfg.get("classes") or None,
                          label_dir=label_dir)
    samples, src_classes = loaded["samples"], loaded["classes"]
    warnings.extend(loaded["warnings"])
    if not samples:
        raise ValueError("没有找到可转换的图片")
    skipped_unlabeled = 0
    if not cfg.get("include_unlabeled", True):
        kept = [s for s in samples if s.get("has_labels")]
        skipped_unlabeled = len(samples) - len(kept)
        samples = kept
        if not samples:
            raise ValueError("所有图片都没有标注文件，已按选择全部跳过")
        log(f"已跳过 {skipped_unlabeled} 张无标注图片")
    classes = build_classes(cfg.get("classes"), src_classes, samples, warnings)
    pairs = split_samples(samples, cfg["val_ratio"], cfg["seed"])
    n_train = sum(1 for _, sp in pairs if sp == "train")
    n_val = sum(1 for _, sp in pairs if sp == "val")
    log(f"共 {len(samples)} 张图片，类别 {len(classes)} 个，train {n_train} / val {n_val}")
    for w in warnings[:30]:
        log("警告: " + w)
    if len(warnings) > 30:
        log(f"…其余 {len(warnings) - 30} 条警告省略")

    output_dir.mkdir(parents=True, exist_ok=True)
    if cfg.get("layout") == "flat":
        # 平铺输出：输出目录本身就是 YOLO 数据集根（images/ labels/ data.yaml）
        yolo_root = output_dir
        lm_root = None
    else:
        targets = [cfg["target"]] if cfg["target"] != "both" else ["yolo", "labelme"]
        yolo_root = output_dir / "yolo" if "yolo" in targets else None
        lm_root = output_dir / "labelme" if "labelme" in targets else None
    used = {"yolo": defaultdict(set), "labelme": defaultdict(set)}
    if yolo_root:
        for split in ("train", "val"):
            (yolo_root / "images" / split).mkdir(parents=True, exist_ok=True)
            (yolo_root / "labels" / split).mkdir(parents=True, exist_ok=True)
    if lm_root:
        for split in ("train", "val"):
            (lm_root / split).mkdir(parents=True, exist_ok=True)

    total = len(pairs)
    progress(0, total)
    for i, (s, split) in enumerate(pairs, 1):
        if should_stop():
            raise Stopped()
        ext = s["image"].suffix.lower()
        if yolo_root:
            name = _dest_name(s["rel"], ext, used["yolo"][split])
            shutil.copy2(s["image"], yolo_root / "images" / split / name)
            lines = []
            for sh in s["shapes"]:
                line = shape_to_yolo(sh, s["width"], s["height"], task, classes)
                if line:
                    lines.append(line)
            (yolo_root / "labels" / split / Path(name).with_suffix(".txt")).write_text(
                "\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
        if lm_root:
            name = _dest_name(s["rel"], ext, used["labelme"][split])
            shutil.copy2(s["image"], lm_root / split / name)
            doc = {
                "version": "4.0.6",
                "flags": {},
                "shapes": [shape_to_labelme(sh) for sh in s["shapes"]],
                "imagePath": name,
                "imageHeight": s["height"],
                "imageWidth": s["width"],
                "imageData": None,
            }
            (lm_root / split / Path(name).with_suffix(".json")).write_text(
                json.dumps(doc, ensure_ascii=False, indent=2), encoding="utf-8")
        progress(i, total)
        if i % 100 == 0:
            log(f"已处理 {i}/{total}")

    result = {
        "source": source,
        "classes": classes,
        "train": n_train,
        "val": n_val,
        "skipped_unlabeled": skipped_unlabeled,
        "outputs": {},
        "warnings": warnings[:100],
    }
    if yolo_root:
        (yolo_root / "data.yaml").write_text(_data_yaml(classes, n_val > 0), encoding="utf-8")
        result["outputs"]["yolo"] = str(yolo_root)
        result["data_yaml"] = str(yolo_root / "data.yaml")
    if lm_root:
        result["outputs"]["labelme"] = str(lm_root)
    log(f"完成：train {n_train} 张，val {n_val} 张")
    for key, p in result["outputs"].items():
        log(f"{key} 输出: {p}")
    if result.get("data_yaml"):
        log(f"data.yaml: {result['data_yaml']}")
    return result


def _data_yaml(classes: list[str], has_val: bool) -> str:
    # 不写 path：Ultralytics 会以 yaml 所在目录为根，数据集可整体搬移
    lines = ["train: images/train"]
    if has_val:
        lines.append("val: images/val")
    lines.append("names:")
    for i, c in enumerate(classes):
        lines.append(f"  {i}: {json.dumps(c, ensure_ascii=False)}")
    return "\n".join(lines) + "\n"
