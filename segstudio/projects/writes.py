"""项目写操作：导入、批量删除、标注保存共用的数据操作层。"""
from __future__ import annotations

import threading

from segstudio.contracts import ResolvedProject, Shape
from segstudio.projects.data import (image_path, label_base, label_path,
                                     project_context, rel_ok, write_annotation)
from segstudio.projects.import_data import import_into_project
from segstudio.projects.review import review_key

class ProjectGoneError(RuntimeError):
    """操作过程中项目已被删除。"""


class ProjectWrites:
    def __init__(self, repo, review, cache):
        self.repo = repo
        self.review = review
        self.cache = cache
        self._locks: dict[str, threading.RLock] = {}
        self._locks_lock = threading.Lock()

    def _project_lock(self, pid: str) -> threading.RLock:
        with self._locks_lock:
            lock = self._locks.get(pid)
            if lock is None:
                lock = self._locks[pid] = threading.RLock()
            return lock

    @staticmethod
    def review_key(proj: ResolvedProject) -> str:
        return review_key(proj["id"], proj["image_dir"])

    def _project(self, pid: str) -> ResolvedProject:
        proj = self.repo.get(pid)
        if proj is None:
            raise ProjectGoneError("项目已删除")
        return proj

    def save_annotation(self, pid: str, rel: str, shapes: list[Shape],
                        w: int, h: int) -> None:
        with self._project_lock(pid):
            proj = self._project(pid)
            if not rel_ok(proj, rel):
                raise ValueError("非法的图片路径")
            with self.repo.lock:
                current = self.repo.get(pid)
                if current is None:
                    raise ProjectGoneError("项目已删除")
                write_annotation(current, rel, shapes, w, h)
                self.review.remove_pending_review(self.review_key(current), [rel])
            self.cache.invalidate(pid, rel)

    def commit_ai_annotation(self, pid: str, rel: str, shapes: list[Shape],
                             w: int, h: int, *, context=None,
                             skip_if_labeled: bool = False,
                             mark_pending: bool = True) -> bool:
        """AI 推理完成后的提交阶段：项目上下文、覆盖策略、写文件、审阅、缓存。

        推理本身在锁外；这里只锁提交。返回 False 表示按覆盖策略跳过。
        """
        with self._project_lock(pid):
            with self.repo.lock:
                current = self.repo.get(pid)
                if current is None:
                    raise ProjectGoneError("项目已删除")
                if context is not None and project_context(current) != context:
                    raise ValueError("项目配置已变化，任务已停止，请重新开始")
                if not rel_ok(current, rel):
                    raise ValueError("非法的图片路径")
                # 推理期间图片可能已被删除；晚到的结果不能生成孤立标签。
                if not image_path(current, rel).is_file():
                    return False
                if skip_if_labeled and label_path(current, rel).exists():
                    return False
                write_annotation(current, rel, shapes, w, h)
                if mark_pending:
                    self.review.add_pending_review(self.review_key(current), [rel])
            self.cache.invalidate(pid, rel)
            return True

    def delete_items(self, pid: str, rels, target: str) -> dict:
        if target not in ("images", "labels", "both"):
            raise ValueError("target 只能是 images / labels / both")
        if not isinstance(rels, list) or not rels:
            raise ValueError("没有选中条目")
        with self._project_lock(pid):
            return self._delete_items_locked(pid, rels, target)

    def _delete_items_locked(self, pid: str, rels, target: str) -> dict:
        proj = self._project(pid)
        img_dir = proj["image_dir"]
        if img_dir is None:
            raise ValueError("项目图片目录不存在")
        img_base = img_dir.resolve()
        di = dl = mi = ml = 0
        skipped: list[str] = []
        handled: list[str] = []
        for rel in rels[:10000]:
            rel = str(rel)
            ip = (img_base / rel).resolve()
            lp = label_path(proj, rel).resolve()
            lb = label_base(proj, rel)
            try:
                ip.relative_to(img_base)
                if lb is None:
                    raise ValueError("标注目录无效")
                lp.relative_to(lb.resolve())
            except ValueError:
                skipped.append(f"{rel}: 路径越界")
                continue
            removed = False
            if target in ("images", "both"):
                if ip.is_file():
                    try:
                        ip.unlink()
                        di += 1
                        removed = True
                    except OSError as e:
                        skipped.append(f"{rel}: {e}")
                else:
                    mi += 1
            if target in ("labels", "both"):
                if lp.is_file():
                    try:
                        lp.unlink()
                        dl += 1
                        removed = True
                    except OSError as e:
                        skipped.append(f"{rel}: {e}")
                else:
                    ml += 1
            if removed:
                handled.append(rel)
        if handled:
            self.review.remove_pending_review(self.review_key(proj), handled)
        self.cache.invalidate(pid)
        return {"ok": True, "deleted_images": di, "deleted_labels": dl,
                "missing_images": mi, "missing_labels": ml,
                "skipped": skipped[:20]}

    def import_data(self, pid: str, opts: dict) -> dict:
        try:
            # 源解析、判重、复制、写标签必须作为一个整体串行化；
            # 否则两个请求可能同时选中同一个目标文件名。
            with self._project_lock(pid):
                proj = self._project(pid)
                result = import_into_project(self.repo, proj, opts)
        finally:
            # 导入可能已经写入部分文件后失败，异常路径也要让列表/统计失效。
            self.cache.invalidate(pid)
        return result

    def migrate_review(self, pid: str) -> int:
        """把旧版按项目 ID 保存的待审阅记录迁移到当前数据集。"""
        proj = self._project(pid)
        migrated = self.review.migrate_legacy(pid, proj["image_dir"])
        if migrated:
            self.cache.invalidate(pid)
        return migrated
