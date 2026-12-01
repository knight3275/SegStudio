"""后台任务：训练、数据整理、AI 预标注。

Convert / AutoAnnotate 共用 BaseJob 的日志、进度、停止与状态管理；
训练任务额外管理子进程和流式日志。
"""
import json
import os
import re
import subprocess
import sys
import tempfile
import threading
import time
from collections import deque
from pathlib import Path

import dataset_tools
from contracts import ResolvedProject, Shape
from project_data import image_path, list_images, write_annotation

PKG = Path(__file__).resolve().parent


class BaseJob:
    """单任务的通用状态机：running / logs / progress / stop / status。"""

    busy_message = "已有任务在运行，请等待完成或先停止"

    def __init__(self):
        self.lock = threading.Lock()
        self.running = False
        self.logs = deque(maxlen=4000)
        self.progress = {"done": 0, "total": 0}
        self.result: dict | None = None
        self.error: str | None = None
        self.stopped = False
        self.stop_event = threading.Event()
        self.thread: threading.Thread | None = None

    def _reset(self) -> None:
        with self.lock:
            if self.running:
                raise RuntimeError(self.busy_message)
            self.running = True
            self.logs.clear()
            self.progress = {"done": 0, "total": 0}
            self.result = None
            self.error = None
            self.stopped = False
            self.stop_event = threading.Event()

    def _log(self, msg) -> None:
        with self.lock:
            self.logs.append(str(msg))

    def _progress(self, done, total) -> None:
        with self.lock:
            self.progress = {"done": done, "total": total}

    def _finish(self) -> None:
        with self.lock:
            self.running = False

    def stop(self) -> None:
        self.stop_event.set()

    def status(self) -> dict:
        with self.lock:
            return {"running": self.running, "progress": dict(self.progress),
                    "logs": list(self.logs), "result": self.result,
                    "error": self.error, "stopped": self.stopped}


class ConvertManager(BaseJob):
    """后台执行数据集整理，单任务。"""

    busy_message = "已有整理任务在运行，请等待完成或先停止"

    def start(self, cfg: dict) -> None:
        self._reset()
        self.thread = threading.Thread(target=self._run, args=(cfg,), daemon=True)
        self.thread.start()

    def _run(self, cfg: dict) -> None:
        try:
            result = dataset_tools.convert(cfg, self._log, self._progress,
                                           self.stop_event.is_set)
            with self.lock:
                self.result = result
        except dataset_tools.Stopped:
            with self.lock:
                self.stopped = True
                self.logs.append("已停止（输出目录可能只包含部分数据）")
        except Exception as e:  # noqa: BLE001
            with self.lock:
                self.error = str(e)
                self.logs.append("失败: " + str(e))
        finally:
            self._finish()


def result_to_shapes(res, proj: ResolvedProject,
                     model) -> tuple[list[Shape], set[str]]:
    """把 Ultralytics 单张推理结果转成统一 shape（像素坐标）。"""
    names = model.names
    if isinstance(names, (list, tuple)):
        names = {i: n for i, n in enumerate(names)}
    classes = proj["classes"]
    shapes: list[dict] = []
    unknown: set[str] = set()

    def label_of(cid):
        return str(names.get(int(cid), f"class{int(cid)}"))

    def accept(label: str) -> bool:
        if label in classes:
            return True
        unknown.add(label)
        return False

    if proj["task"] == "obb":
        obb = getattr(res, "obb", None)
        if obb is not None and getattr(obb, "xyxyxyxy", None) is not None and len(obb):
            for pts, c in zip(obb.xyxyxyxy.cpu().numpy(),
                              obb.cls.cpu().numpy().astype(int)):
                lab = label_of(c)
                if not accept(lab):
                    continue
                shapes.append({"type": "obb", "label": lab,
                               "points": [[float(x), float(y)] for x, y in pts]})
            return shapes, unknown

    if proj["task"] == "segment":
        masks = getattr(res, "masks", None)
        boxes = getattr(res, "boxes", None)
        if masks is not None and getattr(masks, "xy", None) is not None and boxes is not None:
            for poly, c in zip(masks.xy, boxes.cls.cpu().numpy().astype(int)):
                lab = label_of(c)
                if not accept(lab):
                    continue
                pts = [[float(x), float(y)] for x, y in poly]
                if len(pts) >= 3:
                    shapes.append({"type": "polygon", "label": lab, "points": pts})
            return shapes, unknown

    boxes = getattr(res, "boxes", None)
    if boxes is not None and len(boxes):
        for (x1, y1, x2, y2), c in zip(boxes.xyxy.cpu().numpy(),
                                       boxes.cls.cpu().numpy().astype(int)):
            lab = label_of(c)
            if not accept(lab):
                continue
            shapes.append({"type": "rect", "label": lab,
                           "points": [[float(x1), float(y1)], [float(x2), float(y2)]]})
    return shapes, unknown


class AutoAnnotateManager(BaseJob):
    """后台批量 AI 预标注（单任务）。"""

    busy_message = "已有 AI 标注任务在运行，请等待完成或先停止"

    def __init__(self, repo, review):
        super().__init__()
        self.repo = repo
        self.review = review
        self.pid: str | None = None
        self.on_done = None

    def start(self, pid: str, opts: dict, on_done) -> None:
        self._reset()
        with self.lock:
            self.pid = pid
            self.on_done = on_done
        self.thread = threading.Thread(target=self._run, args=(pid, opts), daemon=True)
        self.thread.start()

    def _run(self, pid: str, opts: dict) -> None:
        pending: list[str] = []
        try:
            proj = self.repo.get(pid)
            if proj is None:
                raise ValueError(f"unknown project {pid}")
            from ultralytics import YOLO
            self._log(f"加载模型: {opts['model']}")
            model = YOLO(opts["model"])
            mtask = getattr(model, "task", None)
            if mtask and mtask != proj["task"]:
                raise ValueError(f"模型任务是 {mtask}，与项目任务 {proj['task']} 不一致")
            listing = list_images(proj)
            items = [im for im in listing
                     if opts["scope"] == "all" or not im["has_label"]]
            if not items:
                with self.lock:
                    self.result = {"total": 0, "written": 0, "no_detection": 0,
                                   "pending_review": 0, "unknown_classes": []}
                self._log("没有需要处理的图片")
                return
            scope_text = "全部" if opts["scope"] == "all" else "仅无标注"
            self._log(f"待处理 {len(items)} 张（范围: {scope_text}）")
            written = no_det = 0
            unknown: set[str] = set()
            for i, im in enumerate(items, 1):
                if self.stop_event.is_set():
                    raise dataset_tools.Stopped()
                res = model.predict(
                    str(image_path(proj, im["rel"])),
                    conf=opts["conf"], iou=opts["iou"], imgsz=opts["imgsz"],
                    device=opts["device"], verbose=False)[0]
                shapes, unk = result_to_shapes(res, proj, model)
                unknown |= unk
                if shapes:
                    h, w = res.orig_shape
                    write_annotation(proj, im["rel"], shapes, int(w), int(h))
                    pending.append(im["rel"])
                    written += 1
                else:
                    no_det += 1
                self._progress(i, len(items))
                if i % 10 == 0:
                    self._log(f"已处理 {i}/{len(items)}")
            with self.lock:
                self.result = {"total": len(items), "written": written,
                               "no_detection": no_det,
                               "pending_review": len(pending),
                               "unknown_classes": sorted(unknown)}
            self._log(f"完成：写入 {written} 张，无检测 {no_det} 张")
            if unknown:
                self._log("跳过未知类别: " + ", ".join(sorted(unknown)))
        except dataset_tools.Stopped:
            with self.lock:
                self.stopped = True
                self.logs.append("已停止（已写入的标注会保留）")
        except Exception as e:  # noqa: BLE001
            with self.lock:
                self.error = str(e)
                self.logs.append("失败: " + str(e))
        finally:
            if pending:
                try:
                    self.review.add_pending_review(pid, pending)
                    self._log(f"已标记 {len(pending)} 张为待审阅")
                except Exception:  # noqa: BLE001
                    pass
            self._finish()
            cb = self.on_done
            if cb:
                try:
                    cb(pid)
                except Exception:  # noqa: BLE001
                    pass

    def status(self) -> dict:
        s = super().status()
        with self.lock:
            s["pid"] = self.pid
        return s


class LogTail:
    """按 \\r / \\n 切分的滚动日志（保留 Ultralytics 进度条实时更新）。"""

    def __init__(self, maxlen=4000):
        self.lines = deque(maxlen=maxlen)
        self.current = ""
        self.lock = threading.Lock()

    def feed(self, text: str) -> None:
        with self.lock:
            for c in text:
                if c in "\r\n":
                    self._push(self.current)
                    self.current = ""
                else:
                    self.current += c

    _ANSI_RE = re.compile(r"\x1b\[[0-9;?]*[A-Za-z]")

    def _push(self, line: str) -> None:
        line = self._ANSI_RE.sub("", line)
        if line.strip():
            self.lines.append(line)

    def tail(self, n=300) -> list[str]:
        with self.lock:
            out = list(self.lines)
            if self.current.strip():
                out = out + [self.current]
        return out[-n:]


class TrainManager:
    """训练子进程管理：流式日志、停止、状态。"""

    def __init__(self):
        self.proc: subprocess.Popen | None = None
        self.log = LogTail()
        self.config: dict | None = None
        self.returncode = None
        self.started_at = None
        self.lock = threading.Lock()
        self.op_lock = threading.RLock()   # 串行化 start / stop

    @staticmethod
    def _reader(proc: subprocess.Popen, log: LogTail, cfg_path: Path,
                manager: "TrainManager"):
        """只使用本次运行的 proc / log，避免干扰后续新任务。"""
        try:
            for raw in proc.stdout:
                log.feed(raw)
        except Exception as e:  # noqa: BLE001
            log.feed(f"\n[日志读取错误] {e}\n")
        finally:
            try:
                proc.stdout.close()
            except Exception:  # noqa: BLE001
                pass
        proc.wait()
        with manager.lock:
            if manager.proc is proc:
                manager.returncode = proc.returncode
        try:
            cfg_path.unlink(missing_ok=True)
        except OSError:
            pass

    def start(self, cfg: dict) -> None:
        with self.op_lock:
            self._stop_locked()
            tmp_dir = Path(tempfile.gettempdir()) / "segstudio"
            tmp_dir.mkdir(parents=True, exist_ok=True)
            fd, tmp_name = tempfile.mkstemp(prefix="train_cfg_", suffix=".json",
                                            dir=str(tmp_dir))
            tmp = Path(tmp_name)
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                json.dump(cfg, f, ensure_ascii=False)
            worker = str(PKG / "train_worker.py")
            log = LogTail()
            proc = subprocess.Popen(
                [sys.executable, "-u", worker, "--config", str(tmp)],
                stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                text=True, encoding="utf-8", errors="replace", bufsize=1,
                env={**os.environ, "PYTHONUNBUFFERED": "1",
                     "PYTHONIOENCODING": "utf-8", "PYTHONUTF8": "1"},
            )
            with self.lock:
                self.proc = proc
                self.log = log
                self.config = cfg
                self.returncode = None
                self.started_at = time.time()
            log.feed(
                f"启动训练进程 pid={proc.pid} · model={cfg.get('model')} · "
                f"data={cfg.get('train', {}).get('data', '')}\n")
            threading.Thread(target=self._reader,
                             args=(proc, log, tmp, self), daemon=True).start()

    def _stop_locked(self) -> None:
        proc = self.proc
        if proc and proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()

    def stop(self) -> None:
        with self.op_lock:
            self._stop_locked()

    def status(self) -> dict:
        with self.lock:
            proc = self.proc
            rc = self.returncode
            log = self.log
            cfg = self.config
            started = self.started_at
            running = proc is not None and proc.poll() is None
        return {
            "running": running,
            "returncode": rc,
            "pid": proc.pid if proc else None,
            "started_at": started,
            "config": cfg,
            "logs": log.tail(),
        }
