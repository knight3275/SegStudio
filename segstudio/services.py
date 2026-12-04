"""服务器服务容器：配置、缓存、查询/写入服务和后台任务集中在一处。"""
from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field

from segstudio.config import AppConfig
from segstudio.cache import CacheStore
from segstudio.jobs import AutoAnnotateManager, ConvertManager, TrainManager
from segstudio.live import LiveManager
from segstudio.projects.queries import ProjectQueries
from segstudio.projects.writes import ProjectWrites

@dataclass
class AppServices:
    cfg: AppConfig
    cache: CacheStore
    queries: ProjectQueries
    writes: ProjectWrites
    train_mgr: TrainManager
    live_mgr: LiveManager
    convert_mgr: ConvertManager
    auto_mgr: AutoAnnotateManager
    training_start_lock: threading.Lock = field(default_factory=threading.Lock)

    @classmethod
    def create(cls, cfg: AppConfig, render_thumb) -> "AppServices":
        cache = CacheStore()
        writes = ProjectWrites(cfg.repo, cfg.review, cache)
        return cls(
            cfg=cfg,
            cache=cache,
            queries=ProjectQueries(cfg.repo, cache, render_thumb),
            writes=writes,
            train_mgr=TrainManager(),
            live_mgr=LiveManager(),
            convert_mgr=ConvertManager(),
            auto_mgr=AutoAnnotateManager(cfg.repo, cfg.review, writes),
        )

    def close(self, timeout: float = 15.0) -> list[str]:
        """先通知所有任务停止，再等待线程/子进程结束。

        返回在超时内仍未退出的任务名；调用方可以记录/提示，但不应无限阻塞。
        """
        managers = (
            ("数据整理", self.convert_mgr),
            ("AI 标注", self.auto_mgr),
            ("训练", self.train_mgr),
            ("实时推理", self.live_mgr),
        )
        deadline = time.monotonic() + timeout
        for _, mgr in managers:
            try:
                request_stop = getattr(mgr, "request_stop", None)
                if callable(request_stop):
                    request_stop()
                else:
                    mgr.stop()
            except Exception:  # noqa: BLE001
                pass

        timed_out: list[str] = []
        for name, mgr in managers:
            wait = getattr(mgr, "wait", None)
            if not callable(wait):
                continue
            remaining = max(0.0, deadline - time.monotonic())
            try:
                if not wait(timeout=remaining):
                    timed_out.append(name)
            except Exception:  # noqa: BLE001
                timed_out.append(name)
        return timed_out
