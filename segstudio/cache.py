"""应用级缓存：图片列表、标签索引、缩略图、实时相机列表。

缓存条目记录项目级配置 revision；文件/标注变化时递增项目版本号。调用方在
写回时同时校验版本号和项目 revision，保证在途计算不会重新写入过期结果。
"""
import threading
from collections import OrderedDict


class CacheStore:
    def __init__(self, max_thumbs: int = 400):
        self.lock = threading.RLock()
        self._versions: dict[str, int] = {}
        self._listings: dict[str, tuple[int, list]] = {}
        self._labels: dict[str, tuple[int, dict]] = {}
        self._thumbs: OrderedDict[str, tuple[int, bytes]] = OrderedDict()
        self._max_thumbs = max_thumbs
        self._live_sources: dict | None = None

    # -- 失效与版本 -- #
    def invalidate(self, pid: str, rel: str | None = None) -> None:
        with self.lock:
            self._versions[pid] = self._versions.get(pid, 0) + 1
            self._listings.pop(pid, None)
            self._labels.pop(pid, None)
            prefix = f"{pid}:{rel}:" if rel is not None else f"{pid}:"
            for k in [k for k in self._thumbs if k.startswith(prefix)]:
                del self._thumbs[k]

    def version(self, pid: str) -> int:
        with self.lock:
            return self._versions.get(pid, 0)

    # -- 图片列表 -- #
    def get_listing(self, pid: str, rev: int) -> list | None:
        with self.lock:
            entry = self._listings.get(pid)
            return entry[1] if entry is not None and entry[0] == rev else None

    def put_listing(self, pid: str, rev: int, ver: int, data: list,
                    revision_ok) -> bool:
        with self.lock:
            if self._versions.get(pid, 0) != ver or not revision_ok():
                return False
            self._listings[pid] = (rev, data)
            return True

    # -- 标签索引 -- #
    def get_label_index(self, pid: str, rev: int) -> dict | None:
        with self.lock:
            entry = self._labels.get(pid)
            return entry[1] if entry is not None and entry[0] == rev else None

    def put_label_index(self, pid: str, rev: int, ver: int, data: dict,
                        revision_ok) -> bool:
        with self.lock:
            if self._versions.get(pid, 0) != ver or not revision_ok():
                return False
            self._labels[pid] = (rev, data)
            return True

    # -- 缩略图 -- #
    @staticmethod
    def _thumb_key(pid: str, rel: str, max_dim: int) -> str:
        return f"{pid}:{rel}:{max_dim}"

    def get_thumb(self, pid: str, rel: str, max_dim: int, rev: int) -> bytes | None:
        key = self._thumb_key(pid, rel, max_dim)
        with self.lock:
            entry = self._thumbs.get(key)
            return entry[1] if entry is not None and entry[0] == rev else None

    def put_thumb(self, pid: str, rel: str, max_dim: int, rev: int,
                  ver: int, data: bytes, revision_ok) -> bool:
        key = self._thumb_key(pid, rel, max_dim)
        with self.lock:
            if self._versions.get(pid, 0) != ver or not revision_ok():
                return False
            self._thumbs[key] = (rev, data)
            if len(self._thumbs) > self._max_thumbs:
                self._thumbs.popitem(last=False)
            return True

    # -- 实时相机列表 -- #
    def get_live_sources(self) -> dict | None:
        with self.lock:
            return self._live_sources

    def set_live_sources(self, value: dict) -> None:
        with self.lock:
            self._live_sources = value
