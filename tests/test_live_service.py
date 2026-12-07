import gc
import threading
import time
import weakref

import cv2
import numpy as np
import pytest

from segstudio.live import LiveBusyError, LiveManager

class _Boxes:
    conf = np.array([0.9])

    def __len__(self):
        return 1


class _Result:
    boxes = _Boxes()

    def plot(self):
        return np.zeros((8, 8, 3), np.uint8)


class _BlockingModel:
    def __init__(self, path, started, release):
        self.path = path
        self.started = started
        self.release = release

    def __call__(self, frame, **kwargs):
        self.started.set()
        self.release.wait(5)
        return [_Result()]


def test_video_playback_respects_source_fps(tmp_path):
    path = tmp_path / "video.avi"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 10, (32, 32))
    assert writer.isOpened()
    for i in range(10):
        writer.write(np.full((32, 32, 3), i * 20, np.uint8))
    writer.release()

    class FastModel:
        def __call__(self, frame, **kwargs):
            return [_Result()]

    mgr = LiveManager(model_factory=lambda path: FastModel(), stop_timeout=1.0)
    started = time.monotonic()
    worker = mgr.ensure("A", "file", str(path), 0.25, 640, "", 1280, 720, 30)
    worker.join(timeout=5)
    elapsed = time.monotonic() - started
    assert not worker._thread.is_alive()
    # 10 帧 @ 10 FPS 约 1 秒；未节流时会接近 0 秒
    assert elapsed >= 0.6
    assert elapsed < 3.0


def test_refuses_switch_while_old_worker_alive(tmp_path):
    img = tmp_path / "x.png"
    cv2.imwrite(str(img), np.zeros((8, 8, 3), np.uint8))

    started = threading.Event()
    release = threading.Event()
    refs = {}

    def factory(path):
        model = _BlockingModel(path, started, release)
        refs[path] = weakref.ref(model)
        return model

    mgr = LiveManager(model_factory=factory, stop_timeout=0.1)
    worker_a = mgr.ensure("A", "file", str(img), 0.25, 640, "", 1280, 720, 30)
    assert started.wait(3)

    # 旧 Worker 阻塞在推理里：必须拒绝切换，不能同时加载 B
    with pytest.raises(LiveBusyError):
        mgr.ensure("B", "file", str(img), 0.25, 640, "", 1280, 720, 30)
    assert set(refs) == {"A"}
    assert mgr.worker is worker_a
    assert worker_a._thread.is_alive()

    # 放行旧推理，等线程退出后再切 B
    release.set()
    worker_a.join(timeout=5)
    assert not worker_a._thread.is_alive()

    worker_b = mgr.ensure("B", "file", str(img), 0.25, 640, "", 1280, 720, 30)
    deadline = time.time() + 3
    while mgr.model_path != "B" and time.time() < deadline:
        time.sleep(0.01)
    assert set(refs) == {"A", "B"}
    assert mgr.model_path == "B"
    assert worker_b is mgr.worker

    assert mgr.stop() is True
    worker_b.join(timeout=5)
    gc.collect()
    # 旧线程和旧模型引用都已释放
    assert refs["A"]() is None
    assert refs["B"]() is None


def test_image_inference_refused_while_stream_worker_alive(tmp_path):
    img_path = tmp_path / "x.png"
    cv2.imwrite(str(img_path), np.zeros((8, 8, 3), np.uint8))
    started, release = threading.Event(), threading.Event()
    refs = {}

    def factory(path):
        model = _BlockingModel(path, started, release)
        refs[path] = weakref.ref(model)
        return model

    mgr = LiveManager(model_factory=factory, stop_timeout=0.1)
    worker = mgr.ensure("A", "file", str(img_path), 0.25, 640, "", 1280, 720, 30)
    assert started.wait(3)
    image = cv2.imread(str(img_path))

    with pytest.raises(LiveBusyError):
        mgr.infer_image("B", image, 0.25, 640, "")
    assert set(refs) == {"A"}
    assert worker._thread.is_alive()

    release.set()
    worker.join(timeout=5)
    res, latency = mgr.infer_image("B", image, 0.25, 640, "")
    assert res is not None and latency >= 0
    assert set(refs) == {"A", "B"}
    assert mgr.model is None and mgr.model_path is None


def test_model_switch_waits_for_image_inference(tmp_path):
    img_path = tmp_path / "x.png"
    cv2.imwrite(str(img_path), np.zeros((8, 8, 3), np.uint8))
    started, release = threading.Event(), threading.Event()
    calls = []
    calls_lock = threading.Lock()

    def factory(path):
        with calls_lock:
            calls.append(path)
        return _BlockingModel(path, started, release)

    mgr = LiveManager(model_factory=factory, stop_timeout=2.0)
    image = cv2.imread(str(img_path))
    infer_result = []

    def run_infer():
        infer_result.append(mgr.infer_image("A", image, 0.25, 640, ""))

    t1 = threading.Thread(target=run_infer)
    t1.start()
    assert started.wait(3)
    ensure_result = []

    def run_ensure():
        ensure_result.append(mgr.ensure(
            "B", "file", str(img_path), 0.25, 640, "", 1280, 720, 30))

    t2 = threading.Thread(target=run_ensure)
    t2.start()
    time.sleep(0.2)
    with calls_lock:
        assert calls == ["A"]   # 图片推理未结束时不允许加载 B

    release.set()
    t1.join(timeout=5)
    t2.join(timeout=5)
    deadline = time.time() + 3
    with calls_lock:
        while calls != ["A", "B"] and time.time() < deadline:
            time.sleep(0.01)
        assert calls == ["A", "B"]
    assert infer_result and infer_result[0][0] is not None
    worker_b = ensure_result[0]
    assert worker_b is mgr.worker
    assert mgr.stop() is True
    worker_b.join(timeout=5)
