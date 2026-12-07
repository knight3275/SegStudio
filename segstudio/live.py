"""实时推理 Worker 与模型/相机管理（从 app.py 拆出）。"""
import threading
import time
from pathlib import Path

import cv2
import numpy as np

from segstudio.common import IMG_EXTS
VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv", ".webm", ".m4v",
              ".wmv", ".flv", ".mpg", ".mpeg", ".ts"}


class LiveWorker:
    def __init__(self, model_path, source, camera, conf, imgsz, device,
                 width, height, fps, model_loader, loop=False):
        self.sig = (model_path, source, camera, conf, imgsz, device,
                    width, height, fps, loop)
        self.model_path, self.source = model_path, source
        self.camera = camera          # realsense=serial / webcam=索引 / file=文件路径，"" = 自动
        self.conf, self.imgsz, self.device = conf, imgsz, device
        self.width, self.height, self.fps = width, height, fps
        self.loop = loop              # 视频文件播放结束后是否循环
        self.is_image = False         # 单张图片：只产生一帧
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
        image_frame = None
        video_path = None
        frame_interval = None
        next_frame_at = time.perf_counter()
        if self.source == "file":
            file_path = Path(self.camera).expanduser()
            if not file_path.is_file():
                with self.lock:
                    self.stats = {"error": f"文件不存在: {file_path}"}
                return
            if file_path.suffix.lower() in IMG_EXTS:
                image_frame = cv2.imread(str(file_path))
                if image_frame is None:
                    with self.lock:
                        self.stats = {"error": f"图片读取失败: {file_path}"}
                    return
                self.is_image = True
            else:
                video_path = str(file_path)
                cap = cv2.VideoCapture(video_path)
                if not cap.isOpened():
                    with self.lock:
                        self.stats = {"error": f"视频打开失败: {file_path}"}
                    return
                source_fps = float(cap.get(cv2.CAP_PROP_FPS) or 0)
                if not 1 <= source_fps <= 240:
                    source_fps = float(self.fps or 30)
                frame_interval = 1.0 / source_fps
        elif self.source == "realsense":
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
                if image_frame is not None:
                    frame = image_frame
                elif pipe is not None:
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
                        if self.source == "file":
                            if self.loop and video_path:
                                cap.release()
                                cap = cv2.VideoCapture(video_path)
                                if not cap.isOpened():
                                    with self.lock:
                                        self.stats = {"error": "视频循环播放时重新打开失败"}
                                    break
                                next_frame_at = time.perf_counter()
                                continue
                            with self.lock:
                                self.stats = {"error": "视频播放结束"}
                            break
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
                if frame_interval is not None:
                    # 按视频源 FPS 控制播放节奏；推理慢于视频时自然降帧，
                    # 不再出现“图片读得比真实时间快”的加速播放。
                    next_frame_at += frame_interval
                    delay = next_frame_at - time.perf_counter()
                    if delay > 0:
                        self._stop.wait(delay)
                    else:
                        next_frame_at = time.perf_counter()
                if image_frame is not None:
                    # 单张图片只推理一次，随后保持最后一帧，直到停止或切换源
                    while not self._stop.is_set():
                        time.sleep(0.2)
                    break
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


class LiveBusyError(RuntimeError):
    """上一次推理线程尚未退出，拒绝启动新的 Worker。"""


class LiveManager:
    def __init__(self, model_factory=None, stop_timeout: float = 3.0):
        self.worker: LiveWorker | None = None
        self.lock = threading.Lock()
        # 单槽缓存：实时测试同一时刻只跑一个模型，切换模型时释放旧实例
        self.model = None
        self.model_path: str | None = None
        self.models_lock = threading.Lock()
        self._model_factory = model_factory
        self.stop_timeout = stop_timeout
        # 关闭信号/图片推理完成标记独立于 self.lock：推理长时间持锁时，
        # 停止通知仍能立即发出，wait() 则按剩余时间等待。
        self._state_lock = threading.Lock()
        self._shutdown = threading.Event()
        self._infer_count = 0
        self._infer_done = threading.Event()
        self._infer_done.set()

    def _begin_infer(self) -> bool:
        with self._state_lock:
            if self._shutdown.is_set():
                return False
            self._infer_count += 1
            self._infer_done.clear()
            return True

    def _end_infer(self) -> None:
        with self._state_lock:
            self._infer_count -= 1
            if self._infer_count == 0:
                self._infer_done.set()

    def load_model(self, model_path: str):
        """只保留当前模型；路径变化时丢弃旧实例，避免模型/显存累积。"""
        with self.models_lock:
            if self.model is not None and self.model_path == model_path:
                return self.model
            factory = self._model_factory
            if factory is None:
                from ultralytics import YOLO
                factory = YOLO
            self.model = None          # 先释放旧模型，再加载新模型
            self.model = factory(model_path)
            self.model_path = model_path
            return self.model

    def _stop_worker_locked(self) -> bool:
        """停止并等待旧 Worker；退出后才清空模型，防止线程局部引用继续占用显存。"""
        worker = self.worker
        if worker is None:
            return True
        worker.stop()
        worker.join(timeout=self.stop_timeout)
        if worker._thread is not None and worker._thread.is_alive():
            return False
        self.worker = None
        self.model = None
        self.model_path = None
        return True

    def request_stop(self) -> None:
        """只发停止信号，不等待；不获取 self.lock，避免被图片推理阻塞。"""
        with self._state_lock:
            self._shutdown.set()
        worker = self.worker
        if worker is not None:
            worker.stop()

    def wait(self, timeout: float | None = None) -> bool:
        deadline = None if timeout is None else time.monotonic() + timeout

        def remaining() -> float | None:
            return None if deadline is None else max(0.0, deadline - time.monotonic())

        if not self._infer_done.wait(remaining()):
            return False
        rem = remaining()
        acquired = self.lock.acquire() if rem is None else self.lock.acquire(timeout=rem)
        if not acquired:
            return False
        try:
            worker = self.worker
            if worker is None:
                return True
            worker.join(timeout=remaining())
            if worker._thread is not None and worker._thread.is_alive():
                return False
            self.worker = None
            self.model = None
            self.model_path = None
            return True
        finally:
            self.lock.release()

    def stop(self) -> bool:
        worker = self.worker
        if worker is not None:
            worker.stop()
        return self.wait(timeout=self.stop_timeout)

    def infer_image(self, model_path, image, conf, imgsz, device):
        """单张图片推理：与流共用模型生命周期，推理完立即释放模型。

        推理期间持有 LiveManager.lock，切换模型/启动流会等待本次推理结束。
        停止通知不受这把锁影响；wait() 通过 _infer_done 等待本次推理完成。
        """
        if not self._begin_infer():
            raise LiveBusyError("服务正在停止")
        try:
            with self.lock:
                if self._shutdown.is_set():
                    raise LiveBusyError("服务正在停止")
                if not self._stop_worker_locked():
                    raise LiveBusyError("上一次推理线程仍在退出，请稍后重试")
                try:
                    model = self.load_model(model_path)
                    t0 = time.perf_counter()
                    res = model(image, conf=conf, imgsz=imgsz,
                                device=device, verbose=False)[0]
                    latency = (time.perf_counter() - t0) * 1000.0
                    return res, latency
                finally:
                    self.model = None
                    self.model_path = None
        finally:
            self._end_infer()

    def ensure(self, model_path, source, camera, conf, imgsz, device,
               width, height, fps, loop=False) -> LiveWorker:
        if self._shutdown.is_set():
            raise LiveBusyError("服务正在停止")
        with self.lock:
            if self._shutdown.is_set():
                raise LiveBusyError("服务正在停止")
            if self.worker and self.worker.sig == (
                    model_path, source, camera, conf, imgsz, device,
                    width, height, fps, loop):
                alive = (self.worker._thread is not None
                         and self.worker._thread.is_alive()
                         and not self.worker._stop.is_set())
                if alive:
                    return self.worker
                # 已退出的 Worker 直接清理；正在停止的走下面的等待逻辑
            if self.worker and not self._stop_worker_locked():
                raise LiveBusyError("上一次推理线程仍在退出，请稍后重试")
            self.worker = LiveWorker(model_path, source, camera, conf, imgsz, device,
                                     width, height, fps, self.load_model, loop)
            self.worker.start()
            if self._shutdown.is_set():
                self.worker.stop()
            return self.worker
