import json
import threading
import types
from pathlib import Path

import app
from app_config import AppConfig
from cache_store import CacheStore
from review_store import ReviewStore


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
    r0 = cfg.repo.revision
    cfg.repo.update("p", {"image_dir": str(tmp_path / "new")})
    assert cfg.repo.revision == r0 + 1
    assert cfg.repo.get("p")["image_dir"] == (tmp_path / "new").resolve()


def test_review_store_persistence(tmp_path):
    store = ReviewStore(base_dir=tmp_path / "review")
    store.add_pending_review("p", ["a.png", "b.png"])
    assert store.pending_review("p") == {"a.png", "b.png"}
    store.remove_pending_review("p", ["a.png"])
    again = ReviewStore(base_dir=tmp_path / "review")
    assert again.pending_review("p") == {"b.png"}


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
    dummy = types.SimpleNamespace(cfg=cfg, cache=CacheStore())
    dummy._revision_ok = types.MethodType(app.Handler._revision_ok, dummy)
    dummy._listing = types.MethodType(app.Handler._listing, dummy)
    dummy._invalidate_project = types.MethodType(app.Handler._invalidate_project, dummy)

    calls = []
    started, release = threading.Event(), threading.Event()

    def fake(proj):
        calls.append(proj["image_dir"].name)
        if len(calls) == 1:
            started.set()
            release.wait(timeout=5)
        return [{"rel": proj["image_dir"].name + ".png"}]

    monkeypatch.setattr(app, "list_images", fake)
    stale = cfg.repo.get("p")
    result = []
    t = threading.Thread(target=lambda: result.append(dummy._listing(stale)))
    t.start()
    assert started.wait(timeout=5)
    cfg.repo.update("p", {"image_dir": str(new)})
    dummy._invalidate_project("p")
    release.set()
    t.join(timeout=5)
    assert calls == ["old", "new"]
    assert result[0][0]["rel"] == "new.png"
