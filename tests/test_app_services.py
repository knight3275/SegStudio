import threading
import time
from types import SimpleNamespace

import numpy as np

from segstudio.jobs import BaseJob
from segstudio.live import LiveManager
from segstudio.services import AppServices


class FakeManager:
    def __init__(self):
        self.stopped = False

    def stop(self):
        self.stopped = True

    def wait(self, timeout=None):
        return True


class WaitJob(BaseJob):
    def __init__(self):
        super().__init__()
        self.released = threading.Event()

    def start(self):
        self._reset()
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def _run(self):
        self.stop_event.wait(5)
        self.released.set()


class StuckJob(BaseJob):
    def start(self):
        self._reset()
        self.thread = threading.Thread(target=lambda: time.sleep(0.2), daemon=True)
        self.thread.start()


class BlockingModel:
    def __init__(self, entered, release):
        self.entered = entered
        self.release = release

    def __call__(self, *args, **kwargs):
        self.entered.set()
        self.release.wait(5)
        return [SimpleNamespace(orig_shape=(8, 8))]


def make_services(convert_mgr, auto_mgr=None, live_mgr=None):
    return AppServices(cfg=None, cache=None, queries=None, writes=None,
                       train_mgr=FakeManager(), live_mgr=live_mgr or FakeManager(),
                       convert_mgr=convert_mgr, auto_mgr=auto_mgr or FakeManager())


def test_close_waits_for_background_thread():
    job = WaitJob()
    job.start()
    services = make_services(job)
    assert services.close(timeout=2) == []
    assert job.released.is_set()
    assert job.thread is not None and not job.thread.is_alive()


def test_close_reports_timeout():
    job = StuckJob()
    job.start()
    services = make_services(job)
    timed_out = services.close(timeout=0.01)
    assert timed_out == ["数据整理"]
    job.thread.join(timeout=1)


def test_close_timeout_covers_blocked_image_inference():
    entered, release = threading.Event(), threading.Event()
    manager = LiveManager(model_factory=lambda path: BlockingModel(entered, release))
    result = []
    worker = threading.Thread(target=lambda: result.append(manager.infer_image(
        "m.pt", np.zeros((8, 8, 3), np.uint8), 0.25, 32, "cpu")))
    worker.start()
    assert entered.wait(1)

    services = make_services(FakeManager(), live_mgr=manager)
    started = time.monotonic()
    timed_out = services.close(timeout=0.05)
    elapsed = time.monotonic() - started
    assert timed_out == ["实时推理"]
    assert elapsed < 0.5

    release.set()
    worker.join(timeout=2)
    assert not worker.is_alive()

