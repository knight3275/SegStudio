"""项目级缓存查询：统一列表、标签索引、缩略图的一致性读取与重试。"""
from __future__ import annotations

import json

from segstudio.annotations.parse import label_of, labelme_to_shape, parse_yolo_line
from segstudio.contracts import ResolvedProject
from segstudio.projects.data import image_path, label_path, list_images

def _empty_label_index() -> dict:
    return {"images": [], "overall": {
        "images": 0, "labeled": 0, "unlabeled": 0,
        "shapes": 0, "class_counts": {}}}


def build_label_index(proj: ResolvedProject) -> dict:
    """逐张读标注，生成标签总览数据（含每类数量统计）。"""
    classes = proj["classes"]
    class_counts = {c: 0 for c in classes}
    entries = []
    labeled = 0
    total_shapes = 0
    for im in list_images(proj):
        rel = im["rel"]
        lp = label_path(proj, rel)
        counts: dict[str, int] = {}
        n = 0
        if lp.exists():
            labeled += 1
            try:
                if proj["format"] == "labelme":
                    d = json.loads(lp.read_text(encoding="utf-8"))
                    if not isinstance(d, dict):
                        raise ValueError("LabelMe 顶层不是对象")
                    raw_shapes = d.get("shapes", [])
                    if not isinstance(raw_shapes, list):
                        raise ValueError("shapes 不是数组")
                    for sh in raw_shapes:
                        try:
                            lab = labelme_to_shape(sh, classes)["label"]
                        except (ValueError, TypeError, AttributeError):
                            continue
                        n += 1
                        counts[lab] = counts.get(lab, 0) + 1
                else:
                    for line in lp.read_text(encoding="utf-8").splitlines():
                        if not line.strip():
                            continue
                        try:
                            cls, _ = parse_yolo_line(line)
                        except ValueError:
                            continue
                        lab = label_of(classes, cls)
                        n += 1
                        counts[lab] = counts.get(lab, 0) + 1
            except Exception:  # noqa: BLE001
                pass
        total_shapes += n
        for lab, c in counts.items():
            class_counts[lab] = class_counts.get(lab, 0) + c
        try:
            mtime = image_path(proj, rel).stat().st_mtime
        except OSError:
            mtime = 0
        entries.append({"rel": rel, "name": im["name"], "split": im["split"],
                        "has_label": im["has_label"], "shapes": n,
                        "classes": counts, "mtime": mtime})
    return {"images": entries,
            "overall": {"images": len(entries), "labeled": labeled,
                        "unlabeled": len(entries) - labeled,
                        "shapes": total_shapes, "class_counts": class_counts}}


def filter_label_index(index: dict, pending: set[str], *, state: str = "all",
                       klass: str = "", search: str = "", split: str = "all",
                       sort: str = "name") -> tuple[list[dict], dict]:
    """给标签总览做过滤/排序；分页由调用方完成。"""
    base_items = [{**x, "pending_review": x["rel"] in pending}
                  for x in index["images"]]
    items = base_items
    if state == "labeled":
        items = [x for x in items if x["has_label"]]
    elif state == "unlabeled":
        items = [x for x in items if not x["has_label"]]
    elif state == "pending":
        items = [x for x in items if x["pending_review"]]
    if klass:
        items = [x for x in items if x["classes"].get(klass, 0) > 0]
    if search:
        items = [x for x in items if search in x["name"].lower()]
    if split != "all":
        items = [x for x in items if x["split"] == split]
    if sort == "shapes":
        items = sorted(items, key=lambda x: (x["shapes"], x["name"].lower()))
    elif sort == "-shapes":
        items = sorted(items, key=lambda x: (-x["shapes"], x["name"].lower()))
    elif sort == "mtime":
        items = sorted(items, key=lambda x: -x["mtime"])
    else:
        items = sorted(items, key=lambda x: x["name"].lower())
    overall = dict(index["overall"])
    overall["pending_review"] = sum(1 for x in base_items if x["pending_review"])
    return items, overall


class CacheConsistencyError(RuntimeError):
    """项目或缓存版本持续变化，无法得到一致结果。"""


class ProjectQueries:
    """把“读项目+revision → 查缓存 → 计算 → 校验 → 写回”的协议收拢到一处。"""

    def __init__(self, repo, cache, render_thumb=None):
        self.repo = repo
        self.cache = cache
        self.render_thumb = render_thumb

    def _revision_ok(self, pid: str, rev: int) -> bool:
        proj, current = self.repo.project_and_revision(pid)
        return proj is not None and current == rev

    def _cached(self, pid, read, compute, write, empty):
        for _ in range(3):
            proj, rev = self.repo.project_and_revision(pid)
            if proj is None:
                return empty
            cached = read(pid, rev)
            if cached is not None:
                return cached
            ver = self.cache.version(pid)
            data = compute(proj)
            if data is None:
                # None 也是一次计算结果：只有项目和缓存版本都没变化才能接受
                if self._revision_ok(pid, rev) and self.cache.version(pid) == ver:
                    return None
                continue
            if write(pid, rev, ver, data,
                     lambda: self._revision_ok(pid, rev)):
                return data
        proj, _ = self.repo.project_and_revision(pid)
        if proj is None:
            return empty
        raise CacheConsistencyError("项目状态持续变化，请重试")

    def listing(self, pid: str) -> list[dict]:
        return self._cached(pid, self.cache.get_listing, list_images,
                            self.cache.put_listing, [])

    def label_index(self, pid: str) -> dict:
        return self._cached(pid, self.cache.get_label_index, build_label_index,
                            self.cache.put_label_index, _empty_label_index())

    def thumbnail(self, pid: str, rel: str, max_dim: int):
        if self.render_thumb is None:
            return None

        def read(p, rev):
            return self.cache.get_thumb(p, rel, max_dim, rev)

        def write(p, rev, ver, data, ok):
            return self.cache.put_thumb(p, rel, max_dim, rev, ver, data, ok)

        return self._cached(
            pid, read, lambda proj: self.render_thumb(proj, rel, max_dim),
            write, None)
