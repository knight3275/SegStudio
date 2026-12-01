"""应用配置 facade：组合项目仓库与待审阅存储，保持原有访问接口。"""
from pathlib import Path

from project_store import ProjectRepository
from review_store import ReviewStore


class AppConfig:
    def __init__(self, path: Path, pkg: Path, review: ReviewStore | None = None):
        self.repo = ProjectRepository(path, pkg)
        self.review = review if review is not None else ReviewStore()

    # -- 项目仓库代理 -- #
    @property
    def lock(self):
        return self.repo.lock

    @property
    def revision(self) -> int:
        return self.repo.revision

    @property
    def projects(self):
        return self.repo.projects

    @property
    def host(self):
        return self.repo.host

    @property
    def port(self) -> int:
        return self.repo.port

    @property
    def live(self):
        return self.repo.live

    def get(self, pid: str):
        return self.repo.get(pid)

    def raw_of(self, pid: str):
        return self.repo.raw_of(pid)

    def add(self, entry: dict) -> dict:
        return self.repo.add(entry)

    def remove(self, pid: str) -> None:
        return self.repo.remove(pid)

    def update(self, pid: str, fields: dict) -> dict:
        return self.repo.update(pid, fields)

    def save(self) -> None:
        return self.repo.save()

    # -- 待审阅状态代理 -- #
    def pending_review(self, pid: str) -> set[str]:
        return self.review.pending_review(pid)

    def add_pending_review(self, pid: str, rels) -> None:
        return self.review.add_pending_review(pid, rels)

    def remove_pending_review(self, pid: str, rels) -> None:
        return self.review.remove_pending_review(pid, rels)
