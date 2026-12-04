import json
import threading

import pytest
from pathlib import Path

from segstudio.config import AppConfig
from segstudio.cache import CacheStore
from segstudio.projects.queries import CacheConsistencyError, ProjectQueries
from segstudio.projects.review import ReviewStore, review_key

def _make_config(tmp_path: Path) -> AppConfig:
    old = tmp_path / "old"
    old.mkdir()
    (tmp_path / "projects.json").write_text(json.dumps({
        "host": "127.0.0.1", "port": 8123, "live": {"fps": 15},
        "projects": [{"id": "p", "name": "P", "task": "detect",
                      "format": "yolo", "classes": ["a"],
                      "image_dir": "relative/images"}],
    }), encoding="utf-8")
    return AppConfig(tmp_path / "projects.json", tmp_path)


def test_repository_resolve_and_revision(tmp_path):
    cfg = _make_config(tmp_path)
    assert cfg.host == "127.0.0.1"
    assert cfg.port == 8123
    assert cfg.live == {"fps": 15}
    assert cfg.repo.get("p")["image_dir"] == tmp_path / "relative/images"
    r0 = cfg.repo.revision_of("p")
    cfg.repo.update("p", {"image_dir": str(tmp_path / "new")})
    assert cfg.repo.revision_of("p") == r0 + 1
    assert cfg.repo.get("p")["image_dir"] == (tmp_path / "new").resolve()


def test_review_store_persistence(tmp_path):
    store = ReviewStore(base_dir=tmp_path / "review")
    store.add_pending_review("p", ["a.png", "b.png"])
    assert store.pending_review("p") == {"a.png", "b.png"}
    store.remove_pending_review("p", ["a.png"])
    again = ReviewStore(base_dir=tmp_path / "review")
    assert again.pending_review("p") == {"b.png"}


def test_project_revision_is_isolated(tmp_path):
    (tmp_path / "projects.json").write_text(json.dumps({
        "host": "127.0.0.1", "port": 8123,
        "projects": [
            {"id": "a", "name": "A", "task": "detect", "format": "yolo",
             "classes": ["a"], "image_dir": "a/images"},
            {"id": "b", "name": "B", "task": "detect", "format": "yolo",
             "classes": ["b"], "image_dir": "b/images"},
        ],
    }), encoding="utf-8")
    cfg = AppConfig(tmp_path / "projects.json", tmp_path)
    repo, cache = cfg.repo, CacheStore()
    rev_a, rev_b = repo.revision_of("a"), repo.revision_of("b")
    cache.put_listing("b", rev_b, 0, [{"rel": "b.png"}], lambda: True)

    repo.update("a", {"name": "A2"})

    assert repo.revision_of("a") == rev_a + 1
    assert repo.revision_of("b") == rev_b
    # 修改 A 不应让 B 的缓存失效
    assert cache.get_listing("b", repo.revision_of("b")) == [{"rel": "b.png"}]


def test_cache_store_revision_and_version():
    cache = CacheStore()
    ok = cache.put_listing("p", 0, 0, [{"rel": "a"}], lambda: True)
    assert ok and cache.get_listing("p", 0) == [{"rel": "a"}]
    assert cache.get_listing("p", 1) is None
    cache.invalidate("p")
    assert cache.version("p") == 1
    assert cache.get_listing("p", 0) is None


def test_listing_retry_uses_current_project(tmp_path, monkeypatch):
    cfg = _make_config(tmp_path)
    old = tmp_path / "old"
    new = tmp_path / "new"
    new.mkdir()
    cfg.repo.update("p", {"image_dir": str(old)})
    cache = CacheStore()
    queries = ProjectQueries(cfg.repo, cache)

    calls = []
    started, release = threading.Event(), threading.Event()

    def fake(proj):
        calls.append(proj["image_dir"].name)
        if len(calls) == 1:
            started.set()
            release.wait(timeout=5)
        return [{"rel": proj["image_dir"].name + ".png"}]

    monkeypatch.setattr("segstudio.projects.queries.list_images", fake)
    result = []
    t = threading.Thread(target=lambda: result.append(queries.listing("p")))
    t.start()
    assert started.wait(timeout=5)
    cfg.repo.update("p", {"image_dir": str(new)})
    cache.invalidate("p")
    release.set()
    t.join(timeout=5)
    assert calls == ["old", "new"]
    assert result[0][0]["rel"] == "new.png"


def test_thumbnail_retries_after_none_and_config_change(tmp_path):
    cfg = _make_config(tmp_path)
    old, new = tmp_path / "old", tmp_path / "new"
    new.mkdir()
    cfg.repo.update("p", {"image_dir": str(old)})
    cache = CacheStore()
    calls, started, release = [], threading.Event(), threading.Event()

    def render(proj, rel, max_dim):
        calls.append(proj["image_dir"].name)
        if len(calls) == 1:
            started.set()
            release.wait(timeout=5)
            return None
        return b"jpeg"

    queries = ProjectQueries(cfg.repo, cache, render)
    result = []
    t = threading.Thread(target=lambda: result.append(
        queries.thumbnail("p", "a.png", 256)))
    t.start()
    assert started.wait(timeout=5)
    cfg.repo.update("p", {"image_dir": str(new)})
    cache.invalidate("p")
    release.set()
    t.join(timeout=5)
    assert calls == ["old", "new"]
    assert result[0] == b"jpeg"


def test_cache_query_raises_when_versions_keep_changing(tmp_path, monkeypatch):
    cfg = _make_config(tmp_path)
    cache = CacheStore()
    calls = []

    def fake(proj):
        calls.append(proj)
        cache.invalidate("p")
        return [{"rel": str(len(calls))}]

    monkeypatch.setattr("segstudio.projects.queries.list_images", fake)
    queries = ProjectQueries(cfg.repo, cache)
    with pytest.raises(CacheConsistencyError):
        queries.listing("p")
    assert len(calls) == 3


def test_cache_query_returns_empty_after_project_deleted(tmp_path, monkeypatch):
    cfg = _make_config(tmp_path)
    cache = CacheStore()

    def fake(proj):
        cfg.repo.remove("p")
        return [{"rel": "x"}]

    monkeypatch.setattr("segstudio.projects.queries.list_images", fake)
    queries = ProjectQueries(cfg.repo, cache)
    assert queries.listing("p") == []


def test_review_scope_separates_datasets(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    a.mkdir()
    b.mkdir()
    store = ReviewStore(base_dir=tmp_path / "review")
    ka, kb = review_key("p", a), review_key("p", b)
    store.add_pending_review(ka, ["x.png"])
    assert store.pending_review(ka) == {"x.png"}
    assert store.pending_review(kb) == set()
    store.discard(ka)
    assert store.pending_review(ka) == set()


def test_migrate_legacy_review_binds_to_dataset(tmp_path):
    base = tmp_path / "review"
    base.mkdir()
    (base / "p.json").write_text('["a.png"]', encoding="utf-8")
    store = ReviewStore(base_dir=base)
    key = review_key("p", tmp_path / "ds")
    store.add_pending_review(key, ["b.png"])
    assert store.migrate_legacy("p", tmp_path / "ds") == 1
    assert store.pending_review(key) == {"a.png", "b.png"}
    assert not (base / "p.json").exists()
    assert store.migrate_legacy("p", tmp_path / "ds") == 0
