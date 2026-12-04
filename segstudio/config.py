"""应用配置 facade：组合项目仓库与待审阅存储，保持原有访问接口。"""
from pathlib import Path

from segstudio.projects.store import ProjectRepository
from segstudio.projects.review import ReviewStore

class AppConfig:
    def __init__(self, path: Path, pkg: Path, review: ReviewStore | None = None):
        self.repo = ProjectRepository(path, pkg)
        self.review = review if review is not None else ReviewStore()

    # -- 只保留配置读取入口；写操作直接使用 cfg.repo / cfg.review -- #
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
