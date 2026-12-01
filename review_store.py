"""AI 预标注后的「待审阅」状态（存用户缓存，不写项目目录）。"""
import json
import os
import re
import tempfile
import threading
from pathlib import Path


class ReviewStore:
    def __init__(self, base_dir: Path | None = None):
        self.lock = threading.RLock()
        self._pending: dict[str, set[str]] = {}
        self.base_dir = base_dir

    def _path(self, pid: str) -> Path:
        if self.base_dir is not None:
            d = self.base_dir
        elif os.name == "nt":
            base = Path(os.environ.get("LOCALAPPDATA") or tempfile.gettempdir())
            d = base / "segstudio" / "review"
        else:
            base = Path(os.environ.get("XDG_CACHE_HOME") or (Path.home() / ".cache"))
            d = base / "segstudio" / "review"
        d.mkdir(parents=True, exist_ok=True)
        safe = re.sub(r"[^\w.-]", "_", pid)
        return d / f"{safe}.json"

    def pending_review(self, pid: str) -> set[str]:
        with self.lock:
            s = self._pending.get(pid)
            if s is None:
                try:
                    s = set(json.loads(self._path(pid).read_text(encoding="utf-8")))
                except Exception:  # noqa: BLE001
                    s = set()
                self._pending[pid] = s
            return set(s)

    def _save(self, pid: str, s: set[str]) -> None:
        try:
            self._path(pid).write_text(
                json.dumps(sorted(s), ensure_ascii=False), encoding="utf-8")
        except OSError:
            pass

    def add_pending_review(self, pid: str, rels) -> None:
        rels = {r for r in rels if r}
        if not rels:
            return
        with self.lock:
            s = self.pending_review(pid)
            if not rels <= s:
                s |= rels
                self._pending[pid] = s
                self._save(pid, s)

    def remove_pending_review(self, pid: str, rels) -> None:
        rels = set(rels)
        with self.lock:
            s = self.pending_review(pid)
            if rels & s:
                s -= rels
                self._pending[pid] = s
                self._save(pid, s)
