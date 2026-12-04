"""projects.json 持久化与项目对象解析。"""
import json
import os
import threading
from pathlib import Path

from segstudio.contracts import RawProject, ResolvedProject

def resolve_path(p: str | None, pkg: Path) -> Path | None:
    """把配置里的路径转成绝对路径，支持 ~ 与相对本包的路径。"""
    if not p:
        return None
    p = os.path.expanduser(str(p))
    path = Path(p)
    if not path.is_absolute():
        path = pkg / path
    return path


class ProjectRepository:
    """读写 projects.json。

    内存里保存解析后的项目（Path 对象），同时保留原始 JSON 条目（字符串路径）。
    网页修改路径时只改原始条目再重新解析，保证 ~ / 相对路径写法不被绝对路径覆盖。
    """

    UPDATABLE = ("name", "task", "format", "classes",
                 "image_dir", "label_dir", "data_yaml", "weights_roots")

    def __init__(self, path: Path, pkg: Path):
        self.path = path
        self.pkg = pkg
        self.lock = threading.RLock()
        self.revisions: dict[str, int] = {}   # 项目级配置修订号，缓存按项目失效
        self.raw = json.loads(path.read_text(encoding="utf-8"))
        self.host = self.raw.get("host", "0.0.0.0")
        self.port = int(self.raw.get("port", 8000))
        self.live = self.raw.get("live", {})
        self.projects: list[ResolvedProject] = [
            self._build(p) for p in self.raw.get("projects", [])]

    def revision_of(self, pid: str) -> int:
        """项目自身配置的修订号；只有该项目被修改时才递增。"""
        with self.lock:
            return self.revisions.get(pid, 0)

    def project_and_revision(self, pid: str) -> tuple[ResolvedProject | None, int]:
        """原子读取当前项目与其配置 revision，供缓存一致性校验使用。"""
        with self.lock:
            return self.get(pid), self.revision_of(pid)

    def _bump_revision(self, pid: str) -> None:
        self.revisions[pid] = self.revisions.get(pid, 0) + 1

    def _build(self, p: RawProject) -> ResolvedProject:
        return {
            "id": p["id"],
            "name": p.get("name", p["id"]),
            "task": p.get("task", "detect"),          # segment / detect / obb
            "format": p.get("format", "yolo"),        # labelme / yolo
            "classes": p.get("classes", ["object"]),
            "image_dir": resolve_path(p.get("image_dir"), self.pkg),
            "label_dir": resolve_path(p.get("label_dir"), self.pkg),
            "data_yaml": resolve_path(p.get("data_yaml"), self.pkg),
            "weights_roots": [resolve_path(r, self.pkg)
                              for r in p.get("weights_roots", [])],
            "_raw": p,
        }

    def get(self, pid: str) -> ResolvedProject | None:
        for p in self.projects:
            if p["id"] == pid:
                return p
        return None

    def raw_of(self, pid: str) -> RawProject | None:
        entry = self._raw_entry(pid)
        return dict(entry) if entry is not None else None

    def _raw_entry(self, pid: str) -> RawProject | None:
        for p in self.raw.get("projects", []):
            if p.get("id") == pid:
                return p
        return None

    def add(self, entry: RawProject) -> ResolvedProject:
        with self.lock:
            if self._raw_entry(entry["id"]) is not None:
                raise ValueError(
                    f"项目 id 已存在: {entry['id']}（可能已经创建成功，请刷新列表；"
                    "如需修改请用「项目设置」）")
            self.raw.setdefault("projects", []).append(entry)
            proj = self._build(entry)
            self.projects.append(proj)
            self._bump_revision(entry["id"])
            self.save()
            return proj

    def remove(self, pid: str) -> None:
        """从配置中删除项目（不删除任何数据集文件）。"""
        with self.lock:
            if self._raw_entry(pid) is None:
                raise KeyError(pid)
            self.raw["projects"] = [p for p in self.raw.get("projects", [])
                                    if p.get("id") != pid]
            self.projects = [p for p in self.projects if p["id"] != pid]
            self._bump_revision(pid)
            self.save()

    def update(self, pid: str, fields: dict) -> ResolvedProject:
        with self.lock:
            entry = self._raw_entry(pid)
            if entry is None:
                raise KeyError(pid)
            for key in self.UPDATABLE:
                if key not in fields:
                    continue
                val = fields[key]
                if val in (None, "", []):
                    entry.pop(key, None)
                else:
                    entry[key] = val
            proj = self._build(entry)
            for i, p in enumerate(self.projects):
                if p["id"] == pid:
                    self.projects[i] = proj
                    break
            self._bump_revision(pid)
            self.save()
            return proj

    def save(self) -> None:
        """原子写回 projects.json，并保留一份 .bak。"""
        with self.lock:
            text = json.dumps(self.raw, ensure_ascii=False, indent=2) + "\n"
            tmp = self.path.with_name(self.path.name + ".tmp")
            tmp.write_text(text, encoding="utf-8")
            if self.path.exists():
                self.path.with_name(self.path.name + ".bak").write_bytes(
                    self.path.read_bytes())
            os.replace(tmp, self.path)
