#!/usr/bin/env python3
"""标注-训练-实时测试 一体化 Web 服务（Python 标准库实现）。

功能：
  1. 标注查看    —— 按项目分页浏览图片，叠加 mask/polygon/框
  2. 标注编辑    —— 网页画布画/改 polygon，保存回原生格式（LabelMe JSON / YOLO txt）
  3. 训练        —— 后台拉起 Ultralytics 训练，实时刷日志，可停止
  4. 实时测试    —— RealSense / 摄像头 实时推理，MJPEG 流推送到浏览器
  5. 数据整理    —— LabelMe / YOLO / COCO / VOC 互转，自动划分 train/val（segstudio/datasets/tools.py）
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
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, quote, unquote, urlparse

import cv2
import numpy as np

import segstudio.datasets.tools as dataset_tools
import segstudio.training.tuning as train_tuning
from segstudio.services import AppServices
from segstudio.common import IMG_EXTS, safe_rel
from segstudio.contracts import ResolvedProject
from segstudio.jobs import is_fastsam_model, is_sam_model
from segstudio.live import LiveBusyError, VIDEO_EXTS
from segstudio.projects.queries import CacheConsistencyError, filter_label_index
from segstudio.projects.writes import ProjectGoneError
from segstudio.projects.data import image_path, project_stats, read_annotation, rel_ok
from segstudio.training.examples import collect_examples
from segstudio.config import AppConfig
from segstudio.projects.store import resolve_path as _resolve_path_impl
ROOT = Path(__file__).resolve().parents[1]


def _resolve_path(p: str | None) -> Path | None:
    return _resolve_path_impl(p, ROOT)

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
    if is_sam_model(s) or is_fastsam_model(s) or "seg" in s:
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
    add(ROOT / "weights", None)
    for proj in cfg.projects:
        for root in proj["weights_roots"]:
            add(root, proj["id"])
    models.sort(key=lambda m: -m["mtime"])
    return models


def infer_classes_for_input(projects, input_dir) -> tuple[list[str], str | None]:
    """数据整理未填类别时，按输入目录匹配已配置项目，返回该项目的类别。

    只在输入目录等于/位于项目的 image_dir 或 label_dir 之下时推断，
    避免拿不相关的项目乱套类别；同时命中多个类别不同的项目时不猜。
    """
    if not input_dir:
        return [], None
    try:
        target = Path(input_dir).expanduser().resolve()
    except (OSError, RuntimeError):
        return [], None
    matches: list[tuple[int, dict]] = []
    for proj in projects:
        for key in ("image_dir", "label_dir"):
            root = proj.get(key)
            if not root:
                continue
            try:
                root = Path(root).expanduser().resolve()
            except (OSError, RuntimeError):
                continue
            if target == root or root in target.parents:
                matches.append((len(root.parts), proj))
                break
    if not matches:
        return [], None
    deepest = max(depth for depth, _ in matches)
    candidates = [proj for depth, proj in matches if depth == deepest]
    if len({tuple(proj["classes"] or []) for proj in candidates}) != 1:
        return [], None
    proj = candidates[0]
    classes = list(proj["classes"] or [])
    return (classes, proj["id"]) if classes else ([], None)



# --------------------------------------------------------------------------- #
#  HTTP 服务
# --------------------------------------------------------------------------- #
def _json(self, obj, code=200):
    body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
    self.send_response(code)
    self.send_header("Content-Type", "application/json; charset=utf-8")
    self.send_header("Content-Length", str(len(body)))
    # 列表/标注/任务状态都要求实时，禁止浏览器缓存 GET 结果
    self.send_header("Cache-Control", "no-store")
    self.end_headers()
    self.wfile.write(body)


def _bytes(self, data: bytes, ctype: str, code=200):
    self.send_response(code)
    self.send_header("Content-Type", ctype)
    self.send_header("Content-Length", str(len(data)))
    # 缩略图/预览带标注叠层，标注保存后必须让浏览器重新取图，否则会显示旧缩略图。
    self.send_header("Cache-Control", "no-store")
    self.end_headers()
    self.wfile.write(data)


class Handler(BaseHTTPRequestHandler):
    server_version = "SegStudio/1.0"

    # 服务依赖挂在 server.services（AppServices）上，避免多个服务实例/测试互相覆盖。
    @property
    def services(self) -> AppServices:
        return self.server.services

    @property
    def cfg(self):
        return self.services.cfg

    @property
    def cache(self):
        return self.services.cache

    @property
    def queries(self):
        return self.services.queries

    @property
    def writes(self):
        return self.services.writes

    @property
    def train_mgr(self):
        return self.services.train_mgr

    @property
    def live_mgr(self):
        return self.services.live_mgr

    @property
    def convert_mgr(self):
        return self.services.convert_mgr

    @property
    def auto_mgr(self):
        return self.services.auto_mgr

    @property
    def training_start_lock(self):
        return self.services.training_start_lock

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
                return self._serve_file(ROOT / "static" / "index.html", "text/html")
            if path.startswith("/static/"):
                rel = unquote(path[len("/static/"):])
                fp = safe_rel(ROOT / "static", rel)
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
            if path == "/api/live/image":
                return self._api_live_image()
            if path == "/api/live/sources":
                return self._api_live_sources()
            return _json(self, {"error": "not found"}, 404)
        except BrokenPipeError:
            pass
        except CacheConsistencyError as e:
            _json(self, {"error": str(e)}, 503)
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
                return self._api_train_start()
            if path == "/api/train/autotune":
                return self._api_train_autotune()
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
                return _json(self, {"ok": True, "stopped": self.live_mgr.stop()})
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
            n = len(self.queries.listing(p["id"]))
            out.append({"id": p["id"], "name": p["name"], "task": p["task"],
                        "format": p["format"], "classes": p["classes"],
                        "image_count": n, "data_yaml": str(p["data_yaml"]) if p["data_yaml"] else None})
        return _json(self, {"projects": out})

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
        if action == "auto_examples":
            return _json(self, collect_examples(
                proj, self.cfg.review.pending_review(self.writes.review_key(proj)))["summary"])
        if action == "config":
            return self._api_project_config(proj)
        if action == "labels":
            return self._api_labels(proj)
        if action == "images":
            return self._api_images(proj)
        if action in ("image", "thumb", "preview", "annotation") and rel:
            if not rel_ok(proj, rel):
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
            ann["pending_review"] = rel in self.cfg.review.pending_review(self.writes.review_key(proj))
            return _json(self, ann)
        return _json(self, {"error": "not found"}, 404)

    def _api_images(self, proj: ResolvedProject):
        q = self._params()
        if q.get("refresh", ["0"])[0] == "1":
            self._invalidate(proj["id"])
        listing = self.queries.listing(proj["id"])
        pending = self.cfg.review.pending_review(self.writes.review_key(proj))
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
        # 版本号随任何失效递增（保存/删除/导入等），前端把它拼进缩略图 URL，
        # 即使浏览器缓存行为异常也能强制拿到新缩略图。
        version = self.cache.version(proj["id"])
        return _json(self, {"total": len(listing), "images": page,
                            "version": version})

    def _api_thumb(self, proj: ResolvedProject, rel: str, max_dim: int):
        data = self.queries.thumbnail(proj["id"], rel, max_dim)
        if data is None:
            return _json(self, {"error": "image not found"}, 404)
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
                result = self.writes.import_data(pid, self._body_json())
            except ProjectGoneError:
                return _json(self, {"error": "项目已删除"}, 404)
            except ValueError as e:
                return _json(self, {"error": str(e)}, 400)
            return _json(self, result)
        if action == "export_dataset":
            return self._api_project_export(proj)
        if action == "auto_annotate":
            return self._api_auto_start(proj)
        if action == "delete":
            return self._api_delete_items(proj)
        if action == "review":
            return self._api_review_items(proj)
        if action == "review_migrate":
            try:
                migrated = self.writes.migrate_review(pid)
            except ProjectGoneError:
                return _json(self, {"error": "项目已删除"}, 404)
            return _json(self, {"ok": True, "migrated": migrated})
        if action != "annotation":
            return _json(self, {"error": "bad path"}, 404)
        rel = self._q("rel")
        if not rel:
            return _json(self, {"error": "rel required"}, 400)
        body = self._body_json()
        try:
            self.writes.save_annotation(
                pid, rel, body.get("shapes", []),
                int(body.get("width") or 0), int(body.get("height") or 0))
        except ProjectGoneError:
            return _json(self, {"error": "项目已删除"}, 404)
        except (TypeError, ValueError) as e:
            return _json(self, {"error": str(e)}, 400)
        return _json(self, {"ok": True})

    # -- 项目配置（网页内修改数据集路径） --
    def _invalidate(self, pid: str, rel: str | None = None):
        """让项目缓存失效；rel 为空时失效整个项目。"""
        self.cache.invalidate(pid, rel)

    def _api_labels(self, proj: ResolvedProject):
        q = self._params()
        if q.get("refresh", ["0"])[0] == "1":
            self._invalidate(proj["id"])
        idx = self.queries.label_index(proj["id"])
        state = q.get("state", ["all"])[0]
        klass = q.get("class", [""])[0]
        search = q.get("q", [""])[0].strip().lower()
        split = q.get("split", ["all"])[0]
        sort = q.get("sort", ["name"])[0]
        offset = int(q.get("offset", ["0"])[0])
        limit = max(1, min(int(q.get("limit", ["100"])[0]), 500))
        pending = self.cfg.review.pending_review(self.writes.review_key(proj))
        items, overall = filter_label_index(
            idx, pending, state=state, klass=klass, search=search,
            split=split, sort=sort)
        if q.get("all", ["0"])[0] == "1":
            return _json(self, {"total": len(items), "rels": [x["rel"] for x in items]})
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
            current = self.cfg.repo.raw_of(pid) or {}
            merged = {k: current.get(k) for k in
                      ("image_dir", "label_dir", "data_yaml", "weights_roots")}
            merged.update({k: v for k, v in fields.items() if k in merged})
            warnings = validate_project_paths(merged)
            proj = self.cfg.repo.update(pid, fields)
        except ValueError as e:
            return _json(self, {"error": str(e)}, 400)
        self._invalidate(pid)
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
        self._invalidate(pid)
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
        proj = self.cfg.repo.get(pid)
        if proj is None:
            return _json(self, {"error": f"unknown project {pid}"}, 404)
        key = self.writes.review_key(proj)
        try:
            self.cfg.repo.remove(pid)
        except KeyError:
            return _json(self, {"error": f"unknown project {pid}"}, 404)
        self.cfg.review.discard(key)
        self._invalidate(pid)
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
        key = self.writes.review_key(proj)
        before = self.cfg.review.pending_review(key)
        reviewed = len(before & set(rels))
        self.cfg.review.remove_pending_review(key, rels)
        self._invalidate(proj["id"])
        return _json(self, {"ok": True, "reviewed": reviewed})

    def _api_delete_items(self, proj: ResolvedProject):
        """批量删除图片 / 标签 / 两者。"""
        body = self._body_json()
        try:
            result = self.writes.delete_items(
                proj["id"], body.get("rels") or [], str(body.get("target") or ""))
        except ProjectGoneError:
            return _json(self, {"error": "项目已删除"}, 404)
        except ValueError as e:
            return _json(self, {"error": str(e)}, 400)
        return _json(self, result)

    def _api_auto_start(self, proj: ResolvedProject):
        body = self._body_json()
        mode = str(body.get("mode") or "model")
        if mode not in ("model", "examples"):
            return _json(self, {"error": "mode 只能是 model / examples"}, 400)
        model = _clean_path_text(body.get("model"))
        if mode == "examples" and not model:
            suffix = {"detect": "", "segment": "-seg", "obb": "-obb"}[proj["task"]]
            base = f"yolo26n{suffix}.pt"
            available = [m["path"] for m in discover_models(self.cfg)
                         if Path(m["path"]).name.lower() == base
                         and m["project"] in (None, proj["id"])]
            model = available[0] if available else str(ROOT / "weights" / base)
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
        try:
            epochs = int(body.get("epochs", 40))
        except (TypeError, ValueError):
            return _json(self, {"error": "学习轮数格式错误"}, 400)
        if mode == "examples":
            if scope != "unlabeled":
                return _json(self, {"error": "从示例学习只能处理无标注图片"}, 400)
            if not 1 <= epochs <= 200:
                return _json(self, {"error": "学习轮数需在 1～200"}, 400)
            device = str(body.get("device") or "").strip().lower()
            if device not in ("", "cpu") and not re.fullmatch(r"(?:cuda:)?[0-9]+", device):
                return _json(self, {"error": "示例学习请选择自动、CPU 或单张 GPU"}, 400)
            if is_sam_model(model) or is_fastsam_model(model):
                return _json(self, {"error": "从示例学习需要 YOLO 模型，SAM 不支持此训练流程"}, 400)
        sam_class = str(body.get("sam_class") or "").strip()
        if is_sam_model(model) or is_fastsam_model(model):
            if proj["task"] != "segment":
                return _json(self, {"error": "SAM / FastSAM 模型只支持 segment（分割）项目"}, 400)
            if not sam_class:
                sam_class = proj["classes"][0] if proj["classes"] else "object"
            if sam_class not in proj["classes"]:
                return _json(self, {"error": f"SAM 类别不在项目类别里: {sam_class}"}, 400)
        opts = {"mode": mode, "epochs": epochs,
                "model": model, "scope": scope, "conf": conf, "iou": iou,
                "imgsz": imgsz, "device": str(body.get("device") or ""),
                "sam_class": sam_class}
        try:
            with self.training_start_lock:
                if mode == "examples" and self.train_mgr.status()["running"]:
                    raise RuntimeError("已有训练任务，请完成或停止后再从示例学习")
                self.auto_mgr.start(proj["id"], opts, self.cache.invalidate)
        except RuntimeError as e:
            return _json(self, {"error": str(e)}, 409)
        return _json(self, {"ok": True})

    def _api_auto_status(self):
        return _json(self, self.auto_mgr.status())

    def _api_train_start(self):
        """启动训练前先校验：数据集路径为空/不存在时给出明确提示。"""
        cfg = self._body_json()
        train = cfg.get("train") or {}
        data = str(train.get("data") or "").strip()
        if not data:
            return _json(self, {"error": "请先填写「数据集 data.yaml」路径"}, 400)
        data_path = Path(data).expanduser().resolve()
        if data_path.suffix.lower() not in (".yaml", ".yml"):
            return _json(self, {"error": f"data 需要是 .yaml/.yml 文件: {data}"}, 400)
        if not data_path.is_file():
            return _json(self, {"error": f"data.yaml 不存在: {data_path}"}, 400)
        if not str(cfg.get("model") or "").strip():
            return _json(self, {"error": "请选择基础模型 model"}, 400)
        train["data"] = str(data_path)      # 统一成绝对路径，避免工作目录不同找不到
        try:
            with self.training_start_lock:
                auto = self.auto_mgr.status()
                if auto["running"] and auto["phase"] in ("preparing", "learning"):
                    raise RuntimeError("正在从示例学习，请完成或停止后再启动训练")
                self.train_mgr.start(cfg)
        except RuntimeError as e:
            return _json(self, {"error": str(e)}, 409)
        return _json(self, {"ok": True})

    def _api_train_autotune(self):
        """分析 data.yaml 指向的数据集，返回推荐训练参数。"""
        body = self._body_json()
        if not isinstance(body, dict):
            return _json(self, {"error": "请求必须是 JSON 对象"}, 400)
        for key in ("data", "task", "model", "device", "history_dir"):
            if key in body and not isinstance(body[key], str):
                return _json(self, {"error": f"{key} 必须是字符串"}, 400)
        if "resume" in body and not isinstance(body["resume"], bool):
            return _json(self, {"error": "resume 必须是布尔值"}, 400)
        data = (body.get("data") or "").strip()
        if not data:
            return _json(self, {"error": "请先填写「数据集 data.yaml」路径"}, 400)
        try:
            data_path = Path(data).expanduser().resolve()
            if not data_path.is_file():
                raise ValueError(f"data.yaml 不存在: {data_path}")
            result = train_tuning.analyze_dataset(
                data_path, task=body.get("task") or "detect",
                model=body.get("model", ""), device=body.get("device", ""),
                history_dir=body.get("history_dir", ""), resume=body.get("resume", False),
                extra=body.get("extra"))
        except (ValueError, OSError, UnicodeError) as e:
            return _json(self, {"error": str(e)}, 400)
        return _json(self, result)

    def _infer_dataset_classes(self, cfg: dict) -> str | None:
        """类别留空时，从输入目录所属项目自动读取；返回来源项目 id。

        只作为兜底：源目录自带的 data.yaml / classes.txt 仍然优先。
        """
        if cfg.get("classes"):
            return None
        classes, pid = infer_classes_for_input(self.cfg.projects, cfg.get("input_dir"))
        if classes:
            cfg["classes_fallback"] = classes
        return pid

    def _api_dataset_scan(self):
        body = self._body_json()
        try:
            cfg = dataset_tools.validate_scan(body)
            pid = self._infer_dataset_classes(cfg)
            result = dataset_tools.scan(cfg)
            if pid and result.get("classes") == cfg.get("classes_fallback"):
                result["classes_source"] = pid
            return _json(self, result)
        except ValueError as e:
            return _json(self, {"error": str(e)}, 400)

    def _api_dataset_convert(self):
        body = self._body_json()
        try:
            cfg = dataset_tools.validate_config(body)
            pid = self._infer_dataset_classes(cfg)
            if pid:
                cfg["classes_source"] = pid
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
        sources = (["webcam"] if not cameras["realsense"] else ["realsense", "webcam"]) + ["file"]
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
        alive = w._thread is not None and w._thread.is_alive()
        return _json(self, {"running": alive, "stats": stats})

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
        loop = q.get("loop", ["1"])[0] == "1"
        if source == "file":
            raw = _clean_path_text(q.get("path", [""])[0])
            path = Path(raw).expanduser()
            if not raw or not path.is_file():
                return _json(self, {"error": f"文件不存在: {raw or '(空)'}"}, 400)
            if path.suffix.lower() not in IMG_EXTS | VIDEO_EXTS:
                return _json(self, {"error": "仅支持图片或视频文件"}, 400)
            camera = str(path)
        try:
            worker = self.live_mgr.ensure(model, source, camera, conf, imgsz, device,
                                          width, height, fps, loop)
        except LiveBusyError as e:
            return _json(self, {"error": str(e)}, 409)

        self.send_response(200)
        self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()
        def send_frame(data: bytes) -> None:
            self.wfile.write(b"--frame\r\n")
            self.wfile.write(b"Content-Type: image/jpeg\r\n")
            self.wfile.write(f"Content-Length: {len(data)}\r\n\r\n".encode())
            self.wfile.write(data)
            self.wfile.write(b"\r\n")
            self.wfile.flush()

        try:
            last_seq = -1
            last_sent = 0.0
            dup_sent = False
            while True:
                with worker.lock:
                    jpeg = worker.jpeg
                    seq = worker.seq
                    err = worker.stats.get("error")
                # 只有新帧才发送，避免把同一帧无限制地重复推给浏览器导致卡死/黑屏
                if jpeg is not None and seq != last_seq:
                    send_frame(jpeg)
                    last_seq = seq
                    last_sent = time.time()
                    dup_sent = False
                    continue
                # 单张图片只产生一帧：部分浏览器要看到下一段 boundary 才提交第一帧，
                # 因此静置一会儿后再发一次同一帧；之后保持连接等待停止。
                if (worker.is_image and jpeg is not None and last_seq >= 0
                        and not dup_sent and time.time() - last_sent >= 0.3):
                    send_frame(jpeg)
                    dup_sent = True
                    continue
                # Worker 报错（模型/相机失败）→ 结束流，前端会通过 /api/live/status 显示错误
                if err:
                    break
                if worker._thread is not None and not worker._thread.is_alive():
                    break
                time.sleep(0.03)
        except (BrokenPipeError, ConnectionResetError):
            pass


    def _api_live_image(self):
        """单张图片检测：直接返回带标注的 JPEG。

        MJPEG 单帧在部分浏览器里要等到下一段 boundary 才提交，容易显示为黑屏；
        图片走这个一次性接口最稳。统计值放在 X-Live-Stats 响应头里。
        """
        q = self._params()
        model = q.get("model", [""])[0]
        if not model:
            return _json(self, {"error": "model required"}, 400)
        raw = _clean_path_text(q.get("path", [""])[0])
        path = Path(raw).expanduser()
        if not raw or not path.is_file():
            return _json(self, {"error": f"文件不存在: {raw or '(空)'}"}, 400)
        if path.suffix.lower() not in IMG_EXTS:
            return _json(self, {"error": "不是图片文件"}, 400)
        conf = float(q.get("conf", [self.cfg.live.get("conf", 0.25)])[0])
        imgsz = int(q.get("imgsz", [self.cfg.live.get("imgsz", 640)])[0])
        device = q.get("device", [self.cfg.live.get("device", "")])[0]
        img = cv2.imread(str(path))
        if img is None:
            return _json(self, {"error": f"图片读取失败: {path}"}, 400)
        try:
            res, latency = self.live_mgr.infer_image(
                model, img, conf, imgsz, device)
        except LiveBusyError as e:
            return _json(self, {"error": str(e)}, 409)
        except Exception as e:  # noqa: BLE001
            return _json(self, {"error": str(e)}, 500)
        try:
            ann = res.plot()
            boxes = res.boxes
            n = len(boxes) if boxes is not None else 0
            confmax = float(boxes.conf.max()) if n else 0.0
        except Exception as e:  # noqa: BLE001
            return _json(self, {"error": str(e)}, 500)
        ok, buf = cv2.imencode(".jpg", ann, [cv2.IMWRITE_JPEG_QUALITY, 90])
        if not ok:
            return _json(self, {"error": "图片编码失败"}, 500)
        stats = json.dumps({"latency_ms": round(latency, 1), "n": n,
                            "conf": round(confmax, 3)})
        self.send_response(200)
        self.send_header("Content-Type", "image/jpeg")
        self.send_header("Content-Length", str(len(buf)))
        self.send_header("X-Live-Stats", quote(stats))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(buf)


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
    ap.add_argument("--projects", default=str(ROOT / "projects.json"))
    ap.add_argument("--open", action="store_true", help="启动后自动用默认浏览器打开页面")
    args = ap.parse_args()

    cfg = AppConfig(Path(args.projects), ROOT)
    host = args.host or cfg.host
    port = args.port or cfg.port

    services = AppServices.create(cfg, render_overlay)
    srv = ThreadingHTTPServer((host, port), Handler)
    srv.services = services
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
    finally:
        timed_out = services.close()
        srv.server_close()
        if timed_out:
            print("以下后台任务未在超时内退出: " + "、".join(timed_out), flush=True)


if __name__ == "__main__":
    main()
