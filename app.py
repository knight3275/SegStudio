#!/usr/bin/env python3
"""标注-训练-实时测试 一体化 Web 服务（单文件后端，Python 标准库实现）。

功能：
  1. 标注查看    —— 按项目分页浏览图片，叠加 mask/polygon/框
  2. 标注编辑    —— 网页画布画/改 polygon，保存回原生格式（LabelMe JSON / YOLO txt）
  3. 训练        —— 后台拉起 Ultralytics 训练，实时刷日志，可停止
  4. 实时测试    —— RealSense / 摄像头 实时推理，MJPEG 流推送到浏览器
  5. 数据整理    —— LabelMe / YOLO / COCO / VOC 互转，自动划分 train/val（dataset_tools.py）
  6. 数据维护    —— 追加数据、标签总览、一键导出可直接训练的 YOLO 数据集
  7. AI 预标注   —— 用本地权重批量生成标注，写入项目原生格式后人工复核

兼容性：
  - 标注格式：LabelMe JSON（X-AnyLabeling 兼容）与 YOLO txt（seg/detect/obb）
  - 任务类型：语义分割 segment / 目标检测 detect / 旋转框 obb
  - 项目（数据集）通过 projects.json 声明，换机器只需改这一个文件。

运行：python3 app.py [--host 0.0.0.0] [--port 8000] [--projects projects.json]
"""
import argparse
import json
import mimetypes
import os
import re
import shutil
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlparse

import cv2
import numpy as np

import dataset_tools
from cache_store import CacheStore
from common import IMG_EXTS
from contracts import ResolvedProject
from jobs import AutoAnnotateManager, ConvertManager, TrainManager
from project_data import (image_path, label_base, label_path, label_rel,
                          list_images, project_stats, read_annotation,
                          write_annotation)
from app_config import AppConfig
from project_store import resolve_path as _resolve_path_impl

PKG = Path(__file__).resolve().parent


def _resolve_path(p: str | None) -> Path | None:
    return _resolve_path_impl(p, PKG)

TASKS = {"segment", "detect", "obb"}
FORMATS = {"labelme", "yolo"}


def _clean_path_text(v) -> str:
    """去掉路径输入的首尾空白与误粘贴的引号。"""
    s = "" if v is None else str(v)
    return s.strip().strip('"').strip("'").strip()


def _clean_classes(v) -> list[str]:
    if isinstance(v, str):
        v = v.replace("，", ",").split(",")
    classes = [str(x).strip() for x in (v or []) if str(x).strip()]
    if not classes:
        raise ValueError("类别列表不能为空")
    return classes


def _clean_weights(v) -> list[str]:
    if isinstance(v, str):
        v = v.splitlines()
    return [s for s in (_clean_path_text(x) for x in (v or [])) if s]


def normalize_project_fields(body: dict) -> dict:
    """校验并清理网页提交的项目字段（只保留已知字段）。"""
    out: dict = {}
    if "name" in body:
        out["name"] = str(body.get("name") or "").strip()
    if "task" in body:
        task = str(body.get("task") or "").strip()
        if task not in TASKS:
            raise ValueError(f"task 只能是 {'/'.join(sorted(TASKS))}")
        out["task"] = task
    if "format" in body:
        fmt = str(body.get("format") or "").strip()
        if fmt not in FORMATS:
            raise ValueError(f"format 只能是 {'/'.join(sorted(FORMATS))}")
        out["format"] = fmt
    if "classes" in body:
        out["classes"] = _clean_classes(body.get("classes"))
    for key in ("image_dir", "label_dir", "data_yaml"):
        if key in body:
            out[key] = _clean_path_text(body.get(key))
    if "weights_roots" in body:
        out["weights_roots"] = _clean_weights(body.get("weights_roots"))
    return out


def validate_project_paths(fields: dict) -> list[str]:
    """图片目录必须存在；其它路径不存在时只返回警告。"""
    image = fields.get("image_dir")
    if not image:
        raise ValueError("图片目录不能为空")
    ip = _resolve_path(image)
    if ip is None or not ip.exists() or not ip.is_dir():
        raise ValueError(f"图片目录不存在: {ip}")
    warnings = []
    for key, label in (("label_dir", "标注目录"), ("data_yaml", "data.yaml")):
        val = fields.get(key)
        p = _resolve_path(val)
        if val and p and not p.exists():
            warnings.append(f"{label}不存在: {p}")
    for r in fields.get("weights_roots", []) or []:
        p = _resolve_path(r)
        if p and not p.exists():
            warnings.append(f"权重目录不存在: {p}")
    return warnings


def project_view(proj: ResolvedProject) -> dict:
    """给前端的项目配置视图：优先返回配置文件里的原始写法。"""
    raw = proj.get("_raw", {})

    def shown(key):
        if raw.get(key) not in (None, ""):
            return str(raw[key])
        val = proj.get(key)
        return str(val) if isinstance(val, Path) else ""

    weights = raw.get("weights_roots") or proj.get("weights_roots") or []
    return {
        "id": proj["id"],
        "name": proj["name"],
        "task": proj["task"],
        "format": proj["format"],
        "classes": list(proj["classes"]),
        "image_dir": shown("image_dir"),
        "label_dir": shown("label_dir"),
        "data_yaml": shown("data_yaml"),
        "weights_roots": [str(r) for r in weights if r],
        "resolved": {
            "image_dir": str(proj["image_dir"]) if proj["image_dir"] else None,
            "label_dir": str(proj["label_dir"]) if proj["label_dir"] else None,
            "data_yaml": str(proj["data_yaml"]) if proj["data_yaml"] else None,
        },
    }


# --------------------------------------------------------------------------- #
#  追加数据 / 标签总览
# --------------------------------------------------------------------------- #
IMPORT_SOURCES = {"auto", "images", "labelme", "yolo", "coco", "voc"}


def build_label_index(proj: ResolvedProject) -> dict:
    """逐张读标注，生成标签总览数据（含每类数量统计）。"""
    classes = proj["classes"]
    class_counts = {c: 0 for c in classes}
    entries = []
    labeled = 0
    total_shapes = 0
    for im in list_images(proj):
        rel = im["rel"]
        lp = label_path(proj, rel)
        counts: dict[str, int] = {}
        n = 0
        if lp.exists():
            labeled += 1
            try:
                if proj["format"] == "labelme":
                    d = json.loads(lp.read_text(encoding="utf-8"))
                    for sh in d.get("shapes", []):
                        lab = str(sh.get("label") or (classes[0] if classes else "object"))
                        n += 1
                        counts[lab] = counts.get(lab, 0) + 1
                else:
                    for line in lp.read_text(encoding="utf-8").splitlines():
                        parts = line.split()
                        if not parts:
                            continue
                        try:
                            cls = int(float(parts[0]))
                        except ValueError:
                            continue
                        lab = classes[cls] if 0 <= cls < len(classes) else f"class{cls}"
                        n += 1
                        counts[lab] = counts.get(lab, 0) + 1
            except Exception:  # noqa: BLE001
                pass
        total_shapes += n
        for lab, c in counts.items():
            class_counts[lab] = class_counts.get(lab, 0) + c
        try:
            mtime = image_path(proj, rel).stat().st_mtime
        except OSError:
            mtime = 0
        entries.append({"rel": rel, "name": im["name"], "split": im["split"],
                        "has_label": im["has_label"], "shapes": n,
                        "classes": counts, "mtime": mtime})
    return {"images": entries,
            "overall": {"images": len(entries), "labeled": labeled,
                        "unlabeled": len(entries) - labeled,
                        "shapes": total_shapes, "class_counts": class_counts}}


def _import_name(rel: str, ext: str, used: set[str], on_conflict: str):
    """used 中保存的是不含扩展名的 stem，保证图片与标签不会互相覆盖。"""
    base = dataset_tools._safe_stem(rel)
    if on_conflict == "skip" and base.lower() in used:
        return None
    stem = base
    n = 1
    while stem.lower() in used:
        stem = f"{base}__{n}"
        n += 1
    used.add(stem.lower())
    return stem + ext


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
        label_base = proj["label_dir"] or proj["image_dir"]
        for split in ("train", "val"):
            stems: set[str] = set()
            for d in (proj["image_dir"] / split, label_base / split):
                if d.is_dir():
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
        name = _import_name(name_rel, ext, used[split], on_conflict)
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


def list_dirs(raw: str, exts: set[str] | None = None) -> dict:
    """目录浏览：path 为空时列出磁盘盘符（Windows）或 /，否则列出子目录。

    exts 非空时同时返回匹配扩展名的文件（用于选择 data.yaml 等文件）。
    """
    if not raw:
        if os.name == "nt":
            dirs = []
            for letter in "CDEFGHIJKLMNOPQRSTUVWXYZ":
                root = f"{letter}:\\"
                if Path(root).exists():
                    dirs.append({"name": root, "path": root})
            return {"path": "", "parent": None, "dirs": dirs, "is_root": True}
        base = Path("/")
        return {"path": "/", "parent": None, "is_root": True,
                "dirs": [{"name": d.name, "path": str(d)}
                         for d in sorted(base.iterdir()) if d.is_dir()]}
    p = _resolve_path(_clean_path_text(raw))
    if p is None or not p.exists() or not p.is_dir():
        raise ValueError(f"目录不存在: {p}")
    try:
        entries = sorted(p.iterdir(), key=lambda x: x.name.lower())
    except PermissionError:
        entries = []
    dirs = []
    files = []
    img_count = 0
    for d in entries:
        try:
            if d.is_dir() and not d.name.startswith("."):
                dirs.append({"name": d.name, "path": str(d)})
            elif d.is_file():
                if exts is not None:
                    if d.suffix.lower() in exts:
                        files.append({"name": d.name, "path": str(d)})
                elif d.suffix.lower() in IMG_EXTS:
                    img_count += 1
        except OSError:
            continue
    parent = str(p.parent) if p.parent != p else None
    return {"path": str(p), "parent": parent, "dirs": dirs, "files": files,
            "image_count": img_count, "is_root": False}


# --------------------------------------------------------------------------- #
#  标注 I/O：统一 shape 模型 <-> LabelMe JSON / YOLO txt
# --------------------------------------------------------------------------- #
# 统一 shape: {"type": "polygon"|"rect"|"obb", "label": str, "points": [[x,y],...]}
PALETTE = [(0, 200, 80), (255, 120, 0), (0, 120, 255), (255, 0, 200),
           (200, 200, 0), (120, 0, 255), (0, 200, 200), (255, 200, 0)]


def _safe_rel(base: Path | None, rel: str) -> Path | None:
    """把 rel 拼到 base 下并确保不越界；非法时返回 None。"""
    if base is None or not rel:
        return None
    try:
        base_r = base.resolve()
        p = (base_r / rel).resolve()
        p.relative_to(base_r)
        return p
    except (OSError, ValueError):
        return None


def _rel_ok(proj: ResolvedProject, rel: str) -> bool:
    """图片与标注路径都必须在项目目录内。"""
    if _safe_rel(proj["image_dir"], rel) is None:
        return False
    base = label_base(proj, rel)
    return _safe_rel(base, label_rel(proj, rel)) is not None


# --------------------------------------------------------------------------- #
#  预览渲染：把标注画到图片上，返回 JPEG
# --------------------------------------------------------------------------- #
def _color_for(label: str, classes: list[str]) -> tuple:
    if label in classes:
        return PALETTE[classes.index(label) % len(PALETTE)]
    return PALETTE[hash(label) % len(PALETTE)]


def _draw_shapes(img: np.ndarray, shapes: list[dict], classes: list[str], scale: float) -> np.ndarray:
    for s in shapes:
        color = _color_for(s["label"], classes)
        pts = np.array(s["points"], dtype=np.float32) * scale
        pts = pts.reshape(-1, 1, 2).astype(np.int32)
        label = s["label"]
        if s["type"] == "rect":
            x1, y1 = pts[0][0]
            x2, y2 = pts[1][0]
            cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
            cv2.putText(img, label, (x1, max(12, y1 - 6)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2, cv2.LINE_AA)
        else:
            if s["type"] == "polygon":
                overlay = img.copy()
                cv2.fillPoly(overlay, [pts], color)
                img[:] = cv2.addWeighted(overlay, 0.4, img, 0.6, 0)
            cv2.polylines(img, [pts], True, color, 2)
            cv2.putText(img, label, tuple(pts[0][0]),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2, cv2.LINE_AA)
    return img


def render_overlay(proj: ResolvedProject, rel: str, max_dim: int) -> bytes | None:
    """读图 -> 缩放 -> 画标注 -> JPEG。max_dim 控制最长边。"""
    img = cv2.imread(str(image_path(proj, rel)))
    if img is None:
        return None
    h, w = img.shape[:2]
    scale = max_dim / max(h, w) if max(h, w) > max_dim else 1.0
    if scale != 1.0:
        img = cv2.resize(img, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
    ann = read_annotation(proj, rel)
    img = _draw_shapes(img, ann["shapes"], ann["classes"], scale)
    return cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 85])[1].tobytes()


# --------------------------------------------------------------------------- #
#  模型发现
# --------------------------------------------------------------------------- #
def _infer_task(path: str) -> str:
    # 只看文件名，避免目录名（例如 seg_studio）造成误判
    s = Path(path).name.lower()
    if "obb" in s:
        return "obb"
    if "seg" in s:
        return "segment"
    return "detect"


def discover_models(cfg: AppConfig) -> list[dict]:
    models = []
    seen = set()

    def add(root: Path, project_id):
        if root is None or not root.is_dir():
            return
        for pt in root.rglob("*.pt"):
            rp = str(pt.resolve())
            if rp in seen:
                continue
            seen.add(rp)
            models.append({"path": rp, "name": str(pt.relative_to(root)),
                           "project": project_id, "task": _infer_task(rp),
                           "mtime": pt.stat().st_mtime})

    # 程序目录下的 weights/ 作为公共权重目录，所有项目可见
    add(PKG / "weights", None)
    for proj in cfg.projects:
        for root in proj["weights_roots"]:
            add(root, proj["id"])
    models.sort(key=lambda m: -m["mtime"])
    return models


# --------------------------------------------------------------------------- #
#  实时推理 Worker + MJPEG
# --------------------------------------------------------------------------- #
class LiveWorker:
    def __init__(self, model_path, source, camera, conf, imgsz, device, width, height, fps, model_loader):
        self.sig = (model_path, source, camera, conf, imgsz, device,
                    width, height, fps)
        self.model_path, self.source = model_path, source
        self.camera = camera          # realsense=serial / webcam=索引字符串，"" = 自动
        self.conf, self.imgsz, self.device = conf, imgsz, device
        self.width, self.height, self.fps = width, height, fps
        self.model_loader = model_loader  # 共享的模型加载器（缓存，避免换相机时重复加载）
        self.jpeg = None
        self.seq = 0                    # 每产生一帧 +1，供流端点去重
        self.stats = {}
        self.lock = threading.Lock()
        self._stop = threading.Event()
        self._thread = None

    def start(self):
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def stop(self):
        self._stop.set()

    def join(self, timeout=None):
        if self._thread:
            self._thread.join(timeout)

    def _open_webcam(self):
        # 指定了索引就直连该索引；否则自动探测第一个能打开并读到帧的摄像头。
        # RealSense 机器上 0/1 常是元数据/深度设备，彩色流可能在 2 或更高索引。
        if self.camera.isdigit():
            indices = [int(self.camera)]
        else:
            indices = range(10)
        for idx in indices:
            c = cv2.VideoCapture(idx)
            if not c.isOpened():
                c.release()
                continue
            c.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
            c.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
            ok, _ = c.read()
            if not ok:
                c.release()
                continue
            return c
        return None

    def _run(self):
        try:
            model = self.model_loader(self.model_path)
        except Exception as e:  # noqa: BLE001
            with self.lock:
                self.stats = {"error": f"模型加载失败: {e}"}
            return
        if self._stop.is_set():   # 加载期间已被切走，别再开相机
            return
        cap = None
        pipe = None
        if self.source == "realsense":
            try:
                import pyrealsense2 as rs
            except Exception as e:  # noqa: BLE001
                with self.lock:
                    self.stats = {"error": f"RealSense 启动失败: {e}"}
                return
            # 快速来回切相机时，上一路 pipe.stop() 可能尚未把设备完全释放，
            # 这里对 "busy/resource busy" 做退避重试，避免切回来时报设备占用。
            last_err = None
            for attempt in range(5):
                try:
                    pipe = rs.pipeline()
                    cfg = rs.config()
                    if self.camera:               # 按 serial 号选择具体相机
                        cfg.enable_device(self.camera)
                    cfg.enable_stream(rs.stream.color, self.width, self.height,
                                      rs.format.bgr8, self.fps)  # bgr8 直接匹配 OpenCV/Ultralytics 的 BGR 顺序，避免红蓝颠倒
                    pipe.start(cfg)
                    last_err = None
                    break
                except Exception as e:  # noqa: BLE001
                    last_err = e
                    if pipe is not None:
                        try:
                            pipe.stop()
                        except Exception:  # noqa: BLE001
                            pass
                    pipe = None
                    msg = str(e).lower()
                    if "busy" in msg or "resource" in msg:
                        time.sleep(0.4 * (attempt + 1))
                        continue
                    break
            if last_err is not None:
                with self.lock:
                    self.stats = {"error": f"RealSense 启动失败: {last_err}"}
                return
        else:
            cap = self._open_webcam()
            if cap is None:
                with self.lock:
                    self.stats = {"error": "未找到可用摄像头（cv2.VideoCapture 打开失败）"}
                return

        while not self._stop.is_set():
            try:
                if pipe is not None:
                    # 带超时，保证 _stop 能被及时检查，避免切相机时卡在 wait_for_frames
                    try:
                        frames = pipe.wait_for_frames(timeout_ms=1000)
                    except Exception:  # 超时/无帧 → 回到循环顶部检查 _stop
                        continue
                    color = frames.get_color_frame()
                    if color is None:
                        continue
                    frame = np.asanyarray(color.get_data())
                else:
                    ok, frame = cap.read()
                    if not ok:
                        continue
                if frame is None:
                    continue
                t0 = time.perf_counter()
                res = model(frame, conf=self.conf, imgsz=self.imgsz,
                            device=self.device, verbose=False)
                ann = res[0].plot()
                latency = (time.perf_counter() - t0) * 1000.0
                boxes = res[0].boxes
                n = len(boxes) if boxes is not None else 0
                confmax = float(boxes.conf.max()) if n else 0.0
                fps = 1.0 / (time.perf_counter() - t0 + 1e-6)
                cv2.putText(ann, f"fps {fps:5.1f}  lat {latency:5.0f}ms  n={n}  conf={confmax:.2f}",
                            (12, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2, cv2.LINE_AA)
                ok, buf = cv2.imencode(".jpg", ann, [cv2.IMWRITE_JPEG_QUALITY, 85])
                if not ok:
                    continue
                with self.lock:
                    self.jpeg = buf.tobytes()
                    self.seq += 1
                    self.stats = {"fps": round(fps, 1), "latency_ms": round(latency, 1),
                                  "n": n, "conf": round(confmax, 3)}
            except Exception as e:  # noqa: BLE001
                with self.lock:
                    self.stats = {"error": str(e)}
                time.sleep(0.5)
        if cap is not None:
            try:
                cap.release()
            except Exception:  # noqa: BLE001
                pass
        if pipe is not None:
            try:
                pipe.stop()
            except Exception:  # noqa: BLE001
                pass


class LiveManager:
    def __init__(self):
        self.worker: LiveWorker | None = None
        self.lock = threading.Lock()
        self.models: dict = {}        # model_path -> YOLO 实例（换相机复用，避免重复加载）
        self.models_lock = threading.Lock()

    def load_model(self, model_path: str):
        """按路径缓存 YOLO 模型；首次加载，之后复用。"""
        with self.models_lock:
            m = self.models.get(model_path)
            if m is None:
                from ultralytics import YOLO
                m = YOLO(model_path)
                self.models[model_path] = m
            return m

    def ensure(self, model_path, source, camera, conf, imgsz, device, width, height, fps) -> LiveWorker:
        with self.lock:
            if self.worker and self.worker.sig == (
                    model_path, source, camera, conf, imgsz, device, width, height, fps):
                return self.worker
            if self.worker:
                self.worker.stop()
                self.worker.join(timeout=3.0)  # 等旧线程释放相机后再开新的
            self.worker = LiveWorker(model_path, source, camera, conf, imgsz, device,
                                     width, height, fps, self.load_model)
            self.worker.start()
            return self.worker


# --------------------------------------------------------------------------- #
#  HTTP 服务
# --------------------------------------------------------------------------- #
def _json(self, obj, code=200):
    body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
    self.send_response(code)
    self.send_header("Content-Type", "application/json; charset=utf-8")
    self.send_header("Content-Length", str(len(body)))
    self.end_headers()
    self.wfile.write(body)


def _bytes(self, data: bytes, ctype: str, code=200):
    self.send_response(code)
    self.send_header("Content-Type", ctype)
    self.send_header("Content-Length", str(len(data)))
    self.end_headers()
    self.wfile.write(data)


class Handler(BaseHTTPRequestHandler):
    server_version = "SegStudio/1.0"
    cfg: AppConfig = None       # 由 main 注入
    train_mgr: TrainManager = None
    live_mgr: LiveManager = None
    convert_mgr: ConvertManager = None
    auto_mgr: AutoAnnotateManager = None
    cache: CacheStore = None

    def log_message(self, fmt, *args):  # 静音访问日志
        pass

    # -- 工具 --
    def _params(self):
        return parse_qs(urlparse(self.path).query)

    def _body_json(self):
        length = int(self.headers.get("Content-Length", 0))
        if length == 0:
            return {}
        return json.loads(self.rfile.read(length).decode("utf-8"))

    def _q(self, key, default=""):
        v = self._params().get(key, [default])
        return v[0]

    # -- 路由 --
    def do_GET(self):
        path = urlparse(self.path).path
        try:
            if path == "/" or path == "/index.html":
                return self._serve_file(PKG / "static" / "index.html", "text/html")
            if path.startswith("/static/"):
                rel = unquote(path[len("/static/"):])
                fp = _safe_rel(PKG / "static", rel)
                if fp is None:
                    return _json(self, {"error": "not found"}, 404)
                return self._serve_file(fp, None)
            if path == "/api/projects":
                return self._api_projects()
            if path.startswith("/api/projects/"):
                return self._api_project(path)
            if path == "/api/models":
                return _json(self, {"models": discover_models(self.cfg)})
            if path == "/api/fs/list":
                return self._api_fs_list()
            if path == "/api/dataset/inspect":
                return self._api_dataset_inspect()
            if path == "/api/train/status":
                return _json(self, self.train_mgr.status())
            if path == "/api/dataset/status":
                return _json(self, self.convert_mgr.status())
            if path == "/api/auto_annotate/status":
                return self._api_auto_status()
            if path == "/api/live/status":
                return self._api_live_status()
            if path == "/api/live/stream":
                return self._api_live_stream()
            if path == "/api/live/sources":
                return self._api_live_sources()
            return _json(self, {"error": "not found"}, 404)
        except BrokenPipeError:
            pass
        except Exception as e:  # noqa: BLE001
            try:
                _json(self, {"error": str(e)}, 500)
            except Exception:  # noqa: BLE001
                pass

    def do_DELETE(self):
        path = urlparse(self.path).path
        try:
            if path.startswith("/api/projects/"):
                rest = path[len("/api/projects/"):].strip("/")
                if rest and "/" not in rest:
                    return self._api_project_delete(rest)
            return _json(self, {"error": "not found"}, 404)
        except Exception as e:  # noqa: BLE001
            _json(self, {"error": str(e)}, 500)

    def do_POST(self):
        path = urlparse(self.path).path
        try:
            if path == "/api/train/start":
                cfg = self._body_json()
                self.train_mgr.start(cfg)
                return _json(self, {"ok": True})
            if path == "/api/train/stop":
                self.train_mgr.stop()
                return _json(self, {"ok": True})
            if path == "/api/dataset/scan":
                return self._api_dataset_scan()
            if path == "/api/dataset/convert":
                return self._api_dataset_convert()
            if path == "/api/dataset/stop":
                self.convert_mgr.stop()
                return _json(self, {"ok": True})
            if path == "/api/auto_annotate/stop":
                self.auto_mgr.stop()
                return _json(self, {"ok": True})
            if path == "/api/fs/mkdir":
                return self._api_fs_mkdir()
            if path == "/api/live/stop":
                with self.live_mgr.lock:
                    if self.live_mgr.worker:
                        self.live_mgr.worker.stop()
                        self.live_mgr.worker = None
                return _json(self, {"ok": True})
            if path == "/api/projects":
                return self._api_project_create()
            if path.startswith("/api/projects/"):
                return self._api_project_save(path)
            return _json(self, {"error": "not found"}, 404)
        except Exception as e:  # noqa: BLE001
            _json(self, {"error": str(e)}, 500)

    # -- 文件 --
    def _serve_file(self, fpath: Path, ctype: str | None):
        if not fpath.is_file():
            return _json(self, {"error": "not found"}, 404)
        data = fpath.read_bytes()
        self.send_response(200)
        self.send_header("Content-Type",
                         ctype or mimetypes.guess_type(str(fpath))[0] or "application/octet-stream")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-cache")   # 前端更新后刷新即可生效
        self.end_headers()
        self.wfile.write(data)

    # -- 项目 API --
    def _api_projects(self):
        out = []
        for p in self.cfg.projects:
            n = len(self._listing(p))
            out.append({"id": p["id"], "name": p["name"], "task": p["task"],
                        "format": p["format"], "classes": p["classes"],
                        "image_count": n, "data_yaml": str(p["data_yaml"]) if p["data_yaml"] else None})
        return _json(self, {"projects": out})

    def _revision_ok(self, pid: str, rev: int) -> bool:
        repo = self.cfg.repo
        with repo.lock:
            return repo.revision == rev and repo.get(pid) is not None

    def _listing(self, proj: ResolvedProject) -> list[dict]:
        pid = proj["id"]
        data = []
        repo = self.cfg.repo
        for _ in range(3):
            with repo.lock:
                cur = repo.get(pid)
                rev = repo.revision
            if cur is None:
                return []
            cached = self.cache.get_listing(pid, rev)
            if cached is not None:
                return cached
            ver = self.cache.version(pid)
            data = list_images(cur)
            if self.cache.put_listing(
                    pid, rev, ver, data, lambda: self._revision_ok(pid, rev)):
                return data
        return data

    def _api_project(self, path: str):
        # /api/projects/<id>/<action>?rel=...
        parts = path.split("/")
        if len(parts) < 4:
            return _json(self, {"error": "bad path"}, 404)
        pid, action = parts[3], parts[4] if len(parts) > 4 else ""
        proj = self.cfg.repo.get(pid)
        if proj is None:
            return _json(self, {"error": f"unknown project {pid}"}, 404)
        rel = self._q("rel")
        if action == "config":
            return self._api_project_config(proj)
        if action == "labels":
            return self._api_labels(proj)
        if action == "images":
            return self._api_images(proj)
        if action in ("image", "thumb", "preview", "annotation") and rel:
            if not _rel_ok(proj, rel):
                return _json(self, {"error": "非法的图片路径"}, 400)
        if action == "image" and rel:
            fp = image_path(proj, rel)
            if not fp.exists():
                return _json(self, {"error": "image not found"}, 404)
            ctype = mimetypes.guess_type(str(fp))[0] or "application/octet-stream"
            return _bytes(self, fp.read_bytes(), ctype)
        if action == "thumb" and rel:
            return self._api_thumb(proj, rel, 256)
        if action == "preview" and rel:
            return self._api_thumb(proj, rel, 900)
        if action == "annotation" and rel:
            ann = read_annotation(proj, rel)
            ann["pending_review"] = rel in self.cfg.review.pending_review(proj["id"])
            return _json(self, ann)
        return _json(self, {"error": "not found"}, 404)

    def _api_images(self, proj: ResolvedProject):
        q = self._params()
        if q.get("refresh", ["0"])[0] == "1":
            self._invalidate_project(proj["id"])
        listing = self._listing(proj)
        pending = self.cfg.review.pending_review(proj["id"])
        split = q.get("split", ["all"])[0]
        if split != "all":
            listing = [x for x in listing if x["split"] == split]
        if q.get("pending", ["0"])[0] == "1":
            listing = [x for x in listing if x["rel"] in pending]
        if q.get("all", ["0"])[0] == "1":
            return _json(self, {"total": len(listing),
                                "rels": [x["rel"] for x in listing]})
        offset = int(q.get("offset", ["0"])[0])
        limit = int(q.get("limit", ["100"])[0])
        limit = max(1, min(limit, 500))
        page = [{**x, "pending_review": x["rel"] in pending}
                for x in listing[offset:offset + limit]]
        return _json(self, {"total": len(listing), "images": page})

    def _api_thumb(self, proj: ResolvedProject, rel: str, max_dim: int):
        pid = proj["id"]
        data = None
        repo = self.cfg.repo
        for _ in range(3):
            with repo.lock:
                cur = repo.get(pid)
                rev = repo.revision
            if cur is None:
                return _json(self, {"error": "image not found"}, 404)
            cached = self.cache.get_thumb(pid, rel, max_dim, rev)
            if cached is not None:
                return _bytes(self, cached, "image/jpeg")
            ver = self.cache.version(pid)
            data = render_overlay(cur, rel, max_dim)
            if data is None:
                return _json(self, {"error": "image not found"}, 404)
            if self.cache.put_thumb(
                    pid, rel, max_dim, rev, ver, data,
                    lambda: self._revision_ok(pid, rev)):
                return _bytes(self, data, "image/jpeg")
        return _bytes(self, data, "image/jpeg")

    def _api_project_save(self, path: str):
        parts = path.split("/")
        if len(parts) < 5:
            return _json(self, {"error": "bad path"}, 404)
        pid, action = parts[3], parts[4]
        if action == "config":
            return self._api_project_config_save(pid)
        proj = self.cfg.repo.get(pid)
        if proj is None:
            return _json(self, {"error": f"unknown project {pid}"}, 404)
        if action == "import":
            try:
                result = import_into_project(self.cfg.repo, proj, self._body_json())
            except ValueError as e:
                return _json(self, {"error": str(e)}, 400)
            self._invalidate_project(pid)
            return _json(self, result)
        if action == "export_dataset":
            return self._api_project_export(proj)
        if action == "auto_annotate":
            return self._api_auto_start(proj)
        if action == "delete":
            return self._api_delete_items(proj)
        if action == "review":
            return self._api_review_items(proj)
        if action != "annotation":
            return _json(self, {"error": "bad path"}, 404)
        rel = self._q("rel")
        if not rel:
            return _json(self, {"error": "rel required"}, 400)
        if not _rel_ok(proj, rel):
            return _json(self, {"error": "非法的图片路径"}, 400)
        body = self._body_json()
        try:
            write_annotation(proj, rel, body.get("shapes", []),
                             int(body.get("width", 0)), int(body.get("height", 0)))
        except ValueError as e:
            return _json(self, {"error": str(e)}, 400)
        # 用户保存即视为已审阅
        self.cfg.review.remove_pending_review(pid, [rel])
        # 标注可能新增/删除，列表的「有标注」状态与总览都要失效
        self._invalidate(pid, rel)
        return _json(self, {"ok": True})

    # -- 项目配置（网页内修改数据集路径） --
    def _invalidate_project(self, pid: str):
        self.cache.invalidate(pid)

    def _invalidate(self, pid: str, rel: str | None = None):
        self.cache.invalidate(pid, rel)

    def _label_index(self, proj: ResolvedProject) -> dict:
        pid = proj["id"]
        idx = None
        repo = self.cfg.repo
        for _ in range(3):
            with repo.lock:
                cur = repo.get(pid)
                rev = repo.revision
            if cur is None:
                return {"images": [], "overall": {
                    "images": 0, "labeled": 0, "unlabeled": 0,
                    "shapes": 0, "class_counts": {}}}
            cached = self.cache.get_label_index(pid, rev)
            if cached is not None:
                return cached
            ver = self.cache.version(pid)
            idx = build_label_index(cur)
            if self.cache.put_label_index(
                    pid, rev, ver, idx, lambda: self._revision_ok(pid, rev)):
                return idx
        return idx

    def _api_labels(self, proj: ResolvedProject):
        q = self._params()
        if q.get("refresh", ["0"])[0] == "1":
            self._invalidate_project(proj["id"])
        idx = self._label_index(proj)
        state = q.get("state", ["all"])[0]
        klass = q.get("class", [""])[0]
        search = q.get("q", [""])[0].strip().lower()
        split = q.get("split", ["all"])[0]
        sort = q.get("sort", ["name"])[0]
        offset = int(q.get("offset", ["0"])[0])
        limit = max(1, min(int(q.get("limit", ["100"])[0]), 500))
        pending = self.cfg.review.pending_review(proj["id"])
        base_items = [{**x, "pending_review": x["rel"] in pending} for x in idx["images"]]
        items = base_items
        if state == "labeled":
            items = [x for x in items if x["has_label"]]
        elif state == "unlabeled":
            items = [x for x in items if not x["has_label"]]
        elif state == "pending":
            items = [x for x in items if x["pending_review"]]
        if klass:
            items = [x for x in items if x["classes"].get(klass, 0) > 0]
        if search:
            items = [x for x in items if search in x["name"].lower()]
        if split != "all":
            items = [x for x in items if x["split"] == split]
        if sort == "shapes":
            items = sorted(items, key=lambda x: (x["shapes"], x["name"].lower()))
        elif sort == "-shapes":
            items = sorted(items, key=lambda x: (-x["shapes"], x["name"].lower()))
        elif sort == "mtime":
            items = sorted(items, key=lambda x: -x["mtime"])
        else:
            items = sorted(items, key=lambda x: x["name"].lower())
        if q.get("all", ["0"])[0] == "1":
            return _json(self, {"total": len(items), "rels": [x["rel"] for x in items]})
        overall = dict(idx["overall"])
        overall["pending_review"] = sum(1 for x in base_items if x["pending_review"])
        return _json(self, {"total": len(items), "overall": overall,
                            "images": items[offset:offset + limit]})

    def _api_project_config(self, proj: ResolvedProject):
        out = project_view(proj)
        out["stats"] = project_stats(proj)
        out["warnings"] = self._task_mismatch(proj)
        return _json(self, out)

    def _api_project_config_save(self, pid: str):
        if self.cfg.repo.get(pid) is None:
            return _json(self, {"error": f"unknown project {pid}"}, 404)
        body = self._body_json()
        try:
            fields = normalize_project_fields(body)
            current = self.cfg.raw_of(pid) or {}
            merged = {k: current.get(k) for k in
                      ("image_dir", "label_dir", "data_yaml", "weights_roots")}
            merged.update({k: v for k, v in fields.items() if k in merged})
            warnings = validate_project_paths(merged)
            proj = self.cfg.repo.update(pid, fields)
        except ValueError as e:
            return _json(self, {"error": str(e)}, 400)
        self._invalidate_project(pid)
        stats = project_stats(proj)
        if stats.get("image_count", 0) == 0:
            warnings.append("图片目录中没有找到图片，请检查目录和标注格式")
        warnings.extend(self._format_mismatch(proj))
        warnings.extend(self._task_mismatch(proj))
        return _json(self, {"ok": True, "project": project_view(proj),
                            "stats": stats, "warnings": warnings})

    @staticmethod
    def _task_mismatch(proj: ResolvedProject) -> list[str]:
        """YOLO 标签形状与任务类型明显不符时给出提示。"""
        if proj["format"] != "yolo" or proj["image_dir"] is None:
            return []
        try:
            hinted = dataset_tools.infer_task(
                proj["image_dir"], "yolo", proj["label_dir"])
        except (ValueError, OSError):
            return []
        if not hinted or hinted == proj["task"]:
            return []
        if hinted == "detect":
            return [
                f"标签是 YOLO 检测框格式（class cx cy w h），当前任务为 "
                f"{proj['task']}；标注会显示成直线。请把任务类型改为 detect。"]
        if proj["task"] == "detect":
            return ["标签是多边形格式，当前任务为 detect；请把任务类型改为 segment。"]
        return []

    @staticmethod
    def _format_mismatch(proj: ResolvedProject) -> list[str]:
        """目录内容与所选格式明显不符时给出提示。"""
        try:
            detected = dataset_tools.detect_source(proj["image_dir"])
        except (ValueError, OSError):
            return []
        if detected == proj["format"]:
            return []
        if detected in ("labelme", "yolo"):
            return [f"检测到目录更像 {detected} 格式，当前选择 {proj['format']}，可能读不到标注"]
        return [f"检测到目录是 {detected} 格式，请先在「数据整理」页转换"]

    def _api_project_create(self):
        body = self._body_json()
        pid = str(body.get("id") or "").strip()
        if not re.fullmatch(r"[A-Za-z0-9_-]{1,40}", pid):
            return _json(self, {"error": "项目 ID 只能用字母/数字/下划线/短横线（1-40 位）"}, 400)
        try:
            fields = normalize_project_fields(body)
            if not fields.get("name"):
                fields["name"] = pid
            warnings = validate_project_paths(fields)
            entry = {"id": pid}
            entry.update({k: v for k, v in fields.items() if v not in (None, "", [])})
            proj = self.cfg.repo.add(entry)
        except ValueError as e:
            return _json(self, {"error": str(e)}, 400)
        self._invalidate_project(pid)
        stats = project_stats(proj)
        if stats.get("image_count", 0) == 0:
            warnings.append("图片目录中没有找到图片，请检查目录和标注格式")
        warnings.extend(self._format_mismatch(proj))
        warnings.extend(self._task_mismatch(proj))
        return _json(self, {"ok": True, "project": project_view(proj),
                            "stats": stats, "warnings": warnings})

    def _api_fs_list(self):
        raw_ext = self._q("ext")
        exts = None
        if raw_ext:
            exts = {(e.strip() if e.strip().startswith(".") else "." + e.strip()).lower()
                    for e in raw_ext.split(",") if e.strip()}
        try:
            return _json(self, list_dirs(self._q("path"), exts))
        except ValueError as e:
            return _json(self, {"error": str(e)}, 400)

    def _api_fs_mkdir(self):
        """在指定目录下新建一个文件夹（仅供浏览弹窗使用）。"""
        body = self._body_json()
        raw_parent = _clean_path_text(body.get("path"))
        name = str(body.get("name") or "").strip()
        if not name or name in (".", "..") or "/" in name or "\\" in name:
            return _json(self, {"error": "文件夹名不合法"}, 400)
        parent = _resolve_path(raw_parent)
        if parent is None or not parent.is_dir():
            return _json(self, {"error": f"目录不存在: {raw_parent or '(空)'}"}, 400)
        target = parent / name
        if target.exists():
            return _json(self, {"error": "同名文件或文件夹已存在"}, 400)
        try:
            target.mkdir()
        except OSError as e:
            return _json(self, {"error": str(e)}, 400)
        return _json(self, {"ok": True, "path": str(target)})

    def _api_dataset_inspect(self):
        """识别目录的数据格式与类别（供项目设置自动填充）。"""
        raw = self._q("path")
        p = _resolve_path(_clean_path_text(raw))
        if p is None or not p.exists() or not p.is_dir():
            return _json(self, {"error": f"目录不存在: {raw or '(空)'}"}, 400)
        try:
            source = dataset_tools.detect_source(p)
        except ValueError:
            source = None
        class_dirs = [p / "images", p / "labels", p.parent / "labels", p.parent]
        if p.parent.name.lower() in ("images", "imgs"):
            class_dirs += [p.parent.parent / "labels", p.parent.parent]
        classes = dataset_tools.read_classes(p, tuple(class_dirs))
        task = dataset_tools.infer_task(p, source)
        label_hint = yaml_hint = ""
        if source == "yolo":
            label_cands = [p / "labels"]
            yaml_cands = [p / "data.yaml"]
            if p.name.lower() == "images":
                label_cands.append(p.parent / "labels")
                yaml_cands.append(p.parent / "data.yaml")
            elif p.parent.name.lower() == "images":
                label_cands.append(p.parent.parent / "labels")
                yaml_cands.append(p.parent.parent / "data.yaml")
            else:
                label_cands.append(p.parent / "labels")
                yaml_cands.append(p.parent / "data.yaml")
            for cand in label_cands:
                if cand.is_dir():
                    label_hint = str(cand)
                    break
            for cand in yaml_cands:
                if cand.is_file():
                    yaml_hint = str(cand)
                    break
        return _json(self, {"path": str(p), "source": source, "task": task,
                            "label_dir": label_hint, "data_yaml": yaml_hint,
                            "classes": classes})

    def _api_project_delete(self, pid: str):
        if self.cfg.repo.get(pid) is None:
            return _json(self, {"error": f"unknown project {pid}"}, 404)
        try:
            self.cfg.repo.remove(pid)
        except KeyError:
            return _json(self, {"error": f"unknown project {pid}"}, 404)
        self._invalidate_project(pid)
        return _json(self, {"ok": True})

    def _api_project_export(self, proj: ResolvedProject):
        """把当前项目一键导出为可直接训练的 YOLO 数据集。"""
        body = self._body_json()
        if proj["image_dir"] is None or not proj["image_dir"].is_dir():
            return _json(self, {"error": "项目的图片目录不存在，请先在「项目设置」中配置"}, 400)
        cfg_body = {
            "source": proj["format"],       # labelme / yolo
            "target": "yolo",
            "layout": "flat",               # 输出目录直接作为数据集根
            "task": body.get("task") or proj["task"],
            "input_dir": str(proj["image_dir"]),
            "label_dir": str(proj["label_dir"]) if proj["label_dir"] else "",
            "output_dir": body.get("output_dir", ""),
            "classes": proj["classes"],     # 保持项目类别顺序
            "val_ratio": body.get("val_ratio", 0.2),
            "seed": body.get("seed", 42),
            "include_unlabeled": bool(body.get("include_unlabeled", True)),
        }
        try:
            cfg = dataset_tools.validate_config(cfg_body)
            self.convert_mgr.start(cfg)
        except ValueError as e:
            return _json(self, {"error": str(e)}, 400)
        except RuntimeError as e:
            return _json(self, {"error": str(e)}, 409)
        return _json(self, {"ok": True})

    def _api_review_items(self, proj: ResolvedProject):
        """批量把图片标记为已审阅（清除待审阅状态）。"""
        body = self._body_json()
        rels = body.get("rels") or []
        if not isinstance(rels, list) or not rels:
            return _json(self, {"error": "没有选中条目"}, 400)
        rels = [str(r) for r in rels[:20000]]
        before = self.cfg.review.pending_review(proj["id"])
        reviewed = len(before & set(rels))
        self.cfg.review.remove_pending_review(proj["id"], rels)
        self._invalidate_project(proj["id"])
        return _json(self, {"ok": True, "reviewed": reviewed})

    def _api_delete_items(self, proj: ResolvedProject):
        """批量删除图片 / 标签 / 两者。"""
        body = self._body_json()
        target = str(body.get("target") or "")
        rels = body.get("rels") or []
        if target not in ("images", "labels", "both"):
            return _json(self, {"error": "target 只能是 images / labels / both"}, 400)
        if not isinstance(rels, list) or not rels:
            return _json(self, {"error": "没有选中条目"}, 400)
        img_dir = proj["image_dir"]
        if img_dir is None:
            return _json(self, {"error": "项目图片目录不存在"}, 400)
        img_base = img_dir.resolve()
        label_base = (proj["label_dir"] or img_dir).resolve()
        di = dl = mi = ml = 0
        skipped: list[str] = []
        for rel in rels[:10000]:
            rel = str(rel)
            ip = (img_base / rel).resolve()
            lp = label_path(proj, rel).resolve()
            try:
                ip.relative_to(img_base)
                lp.relative_to(label_base)
            except ValueError:
                skipped.append(f"{rel}: 路径越界")
                continue
            if target in ("images", "both"):
                if ip.is_file():
                    try:
                        ip.unlink()
                        di += 1
                    except OSError as e:
                        skipped.append(f"{rel}: {e}")
                else:
                    mi += 1
            if target in ("labels", "both"):
                if lp.is_file():
                    try:
                        lp.unlink()
                        dl += 1
                    except OSError as e:
                        skipped.append(f"{rel}: {e}")
                else:
                    ml += 1
        self.cfg.review.remove_pending_review(proj["id"], [str(r) for r in rels])
        self._invalidate_project(proj["id"])
        return _json(self, {"ok": True, "deleted_images": di, "deleted_labels": dl,
                            "missing_images": mi, "missing_labels": ml,
                            "skipped": skipped[:20]})

    def _api_auto_start(self, proj: ResolvedProject):
        body = self._body_json()
        model = _clean_path_text(body.get("model"))
        if not model or not Path(model).is_file():
            return _json(self, {"error": f"模型文件不存在: {model or '(空)'}"}, 400)
        scope = str(body.get("scope") or "unlabeled")
        if scope not in ("unlabeled", "all"):
            return _json(self, {"error": "scope 只能是 unlabeled / all"}, 400)
        try:
            conf = float(body.get("conf", 0.25))
            iou = float(body.get("iou", 0.45))
            imgsz = int(body.get("imgsz", 640))
        except (TypeError, ValueError):
            return _json(self, {"error": "conf / iou / imgsz 格式错误"}, 400)
        if not 0 <= conf <= 1 or not 0 <= iou <= 1 or imgsz < 32:
            return _json(self, {"error": "conf/iou 需在 0~1，imgsz 需 ≥32"}, 400)
        opts = {"model": model, "scope": scope, "conf": conf, "iou": iou,
                "imgsz": imgsz, "device": str(body.get("device") or "")}
        try:
            self.auto_mgr.start(proj["id"], opts,
                                lambda pid: self._invalidate_project(pid))
        except RuntimeError as e:
            return _json(self, {"error": str(e)}, 409)
        return _json(self, {"ok": True})

    def _api_auto_status(self):
        return _json(self, self.auto_mgr.status())

    def _api_dataset_scan(self):
        body = self._body_json()
        try:
            cfg = dataset_tools.validate_scan(body)
            return _json(self, dataset_tools.scan(cfg))
        except ValueError as e:
            return _json(self, {"error": str(e)}, 400)

    def _api_dataset_convert(self):
        body = self._body_json()
        try:
            cfg = dataset_tools.validate_config(body)
            self.convert_mgr.start(cfg)
        except ValueError as e:
            return _json(self, {"error": str(e)}, 400)
        except RuntimeError as e:
            return _json(self, {"error": str(e)}, 409)
        return _json(self, {"ok": True})

    # -- 实时 --
    def _api_live_sources(self):
        cached = self.cache.get_live_sources()
        if cached is not None:
            return _json(self, cached)
        cameras = {"realsense": [], "webcam": []}
        try:
            import pyrealsense2 as rs
            ctx = rs.context()
            for d in ctx.query_devices():
                cameras["realsense"].append({
                    "id": d.get_info(rs.camera_info.serial_number),
                    "name": d.get_info(rs.camera_info.name),
                })
        except Exception:  # noqa: BLE001
            pass
        # 探测可打开的 webcam 索引（只列能读到帧的）。
        # 用 CAP_V4L2 绕过 obsensor 后端，避免与 pyrealsense2 争抢 RealSense 设备。
        try:
            for idx in range(10):
                c = cv2.VideoCapture(idx, cv2.CAP_V4L2)
                if c.isOpened():
                    ok, _ = c.read()
                    if ok:
                        cameras["webcam"].append({"id": str(idx), "name": f"摄像头 {idx}"})
                c.release()
        except Exception:  # noqa: BLE001
            pass
        sources = ["webcam"] if not cameras["realsense"] else ["realsense", "webcam"]
        data = {"sources": sources, "cameras": cameras, "live": self.cfg.live}
        self.cache.set_live_sources(data)
        return _json(self, data)

    def _api_live_status(self):
        with self.live_mgr.lock:
            w = self.live_mgr.worker
        if w is None:
            return _json(self, {"running": False, "stats": {}})
        with w.lock:
            stats = dict(w.stats)
        return _json(self, {"running": True, "stats": stats})

    def _api_live_stream(self):
        q = self._params()
        model = q.get("model", [""])[0]
        if not model:
            return _json(self, {"error": "model required"}, 400)
        source = q.get("source", ["realsense"])[0]
        camera = q.get("camera", [""])[0]      # realsense=serial / webcam=索引，"" = 自动
        conf = float(q.get("conf", [self.cfg.live.get("conf", 0.25)])[0])
        imgsz = int(q.get("imgsz", [self.cfg.live.get("imgsz", 640)])[0])
        device = q.get("device", [self.cfg.live.get("device", "")])[0]
        width = int(q.get("width", [self.cfg.live.get("width", 1280)])[0])
        height = int(q.get("height", [self.cfg.live.get("height", 720)])[0])
        fps = int(q.get("fps", [self.cfg.live.get("fps", 30)])[0])
        worker = self.live_mgr.ensure(model, source, camera, conf, imgsz, device, width, height, fps)

        self.send_response(200)
        self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()
        try:
            last_seq = -1
            while True:
                with worker.lock:
                    jpeg = worker.jpeg
                    seq = worker.seq
                    err = worker.stats.get("error")
                # 只有新帧才发送，避免把同一帧无限制地重复推给浏览器导致卡死/黑屏
                if jpeg is not None and seq != last_seq:
                    last_seq = seq
                    self.wfile.write(b"--frame\r\n")
                    self.wfile.write(b"Content-Type: image/jpeg\r\n")
                    self.wfile.write(f"Content-Length: {len(jpeg)}\r\n\r\n".encode())
                    self.wfile.write(jpeg)
                    self.wfile.write(b"\r\n")
                    self.wfile.flush()
                    continue
                # Worker 报错（模型/相机失败）→ 结束流，前端会通过 /api/live/status 显示错误
                if err:
                    break
                if worker._thread is not None and not worker._thread.is_alive():
                    break
                time.sleep(0.03)
        except (BrokenPipeError, ConnectionResetError):
            pass


def _lan_urls(port: int) -> list[str]:
    """尽力探测本机局域网 IP（不实际发包，只用于取默认路由的出口地址）。"""
    urls = []
    try:
        import socket
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        try:
            s.connect(("8.8.8.8", 80))
            ip = s.getsockname()[0]
        finally:
            s.close()
        if ip and not ip.startswith("127."):
            urls.append(f"http://{ip}:{port}")
    except OSError:
        pass
    return urls


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--host", default=None)
    ap.add_argument("--port", type=int, default=None)
    ap.add_argument("--projects", default=str(PKG / "projects.json"))
    ap.add_argument("--open", action="store_true", help="启动后自动用默认浏览器打开页面")
    args = ap.parse_args()

    cfg = AppConfig(Path(args.projects), PKG)
    host = args.host or cfg.host
    port = args.port or cfg.port

    Handler.cfg = cfg
    Handler.cache = CacheStore()
    Handler.train_mgr = TrainManager()
    Handler.live_mgr = LiveManager()
    Handler.convert_mgr = ConvertManager()
    Handler.auto_mgr = AutoAnnotateManager(cfg.repo, cfg.review)

    srv = ThreadingHTTPServer((host, port), Handler)
    srv.daemon_threads = True
    local_url = f"http://127.0.0.1:{port}"
    print(f"SegStudio 已启动（监听 {host}:{port}）", flush=True)
    print(f"  本机打开: {local_url}", flush=True)
    if host in ("0.0.0.0", "::", ""):
        for u in _lan_urls(port):
            print(f"  局域网:   {u}", flush=True)
    print(f"项目: {[p['name'] for p in cfg.projects]}", flush=True)
    print("Ctrl+C 停止", flush=True)
    if args.open:
        import webbrowser
        webbrowser.open(local_url)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\n正在退出...")
        Handler.live_mgr.worker.stop() if Handler.live_mgr.worker else None
        Handler.train_mgr.stop()


if __name__ == "__main__":
    main()
