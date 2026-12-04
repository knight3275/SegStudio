"""AI 预标注后的「待审阅」状态（存用户缓存，不写项目目录）。

记录按“项目 ID + 数据集根目录指纹”存储：同一个 ID 切换数据目录后会使用
新的记录；删除项目时由调用方 discard() 清理当前数据集的记录。
"""
import hashlib
import json
import os
import re
import tempfile
import threading
from pathlib import Path


def review_key(pid: str, image_dir) -> str:
    """项目实例在审阅存储中的键：pid + 数据集根目录指纹。"""
    identity = str(Path(image_dir).resolve()) if image_dir else ""
    digest = hashlib.sha1(identity.encode("utf-8")).hexdigest()[:12]
    return f"{pid}@{digest}"


class ReviewStore:
    def __init__(self, base_dir: Path | None = None):
        self.lock = threading.RLock()
        self._pending: dict[str, set[str]] = {}
        self.base_dir = base_dir

    def _dir(self) -> Path:
        if self.base_dir is not None:
            d = self.base_dir
        elif os.name == "nt":
            base = Path(os.environ.get("LOCALAPPDATA") or tempfile.gettempdir())
            d = base / "segstudio" / "review"
        else:
            base = Path(os.environ.get("XDG_CACHE_HOME") or (Path.home() / ".cache"))
            d = base / "segstudio" / "review"
        d.mkdir(parents=True, exist_ok=True)
        return d

    @staticmethod
    def _safe_name(pid: str) -> str:
        return re.sub(r"[^\w.-]", "_", pid)

    def _path(self, pid: str) -> Path:
        return self._dir() / f"{self._safe_name(pid)}.json"

    def _legacy_path(self, pid: str) -> Path:
        """旧版只按项目 ID 保存的文件名（没有数据集指纹）。"""
        return self._dir() / f"{self._safe_name(pid)}.json"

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

    def _save(self, pid: str, s: set[str]) -> bool:
        try:
            self._path(pid).write_text(
                json.dumps(sorted(s), ensure_ascii=False), encoding="utf-8")
            return True
        except OSError:
            return False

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

    def migrate_legacy(self, pid: str, image_dir) -> int:
        """把旧版 {pid}.json 的记录绑定到指定数据集，成功后删除旧文件。

        旧文件不含数据集身份，只能由用户明确选择要绑定到哪个数据集；
        不做自动回退，避免把旧记录带到无关项目上。
        """
        legacy = self._legacy_path(pid)
        if not legacy.is_file():
            return 0
        with self.lock:
            try:
                raw = json.loads(legacy.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                return 0
            if not isinstance(raw, list):
                return 0
            old = {str(x) for x in raw if x}
            key = review_key(pid, image_dir)
            current = set(self.pending_review(key))
            added = old - current
            if added:
                merged = current | old
                if not self._save(key, merged):
                    return 0
                self._pending[key] = merged
            try:
                legacy.unlink()
            except OSError:
                pass
            return len(added)

    def discard(self, pid: str) -> None:
        """删除某个数据集范围的审阅记录（项目删除时调用）。"""
        with self.lock:
            self._pending.pop(pid, None)
            try:
                self._path(pid).unlink(missing_ok=True)
            except OSError:
                pass
