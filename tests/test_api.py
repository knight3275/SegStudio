import http.client
import json
import threading
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path

import cv2
import numpy as np
import pytest

import app
from app_config import AppConfig
from cache_store import CacheStore
from jobs import AutoAnnotateManager, ConvertManager, TrainManager
from review_store import ReviewStore


@pytest.fixture
def server(tmp_path: Path):
    images = tmp_path / "images"
    labels = tmp_path / "labels"
    images.mkdir()
    labels.mkdir()
    cv2.imwrite(str(images / "a.png"), np.zeros((20, 20, 3), np.uint8))
    (labels / "a.txt").write_text("0 0.500000 0.500000 0.200000 0.200000\n",
                                  encoding="utf-8")
    projects = tmp_path / "projects.json"
    projects.write_text(json.dumps({
        "host": "127.0.0.1", "port": 0,
        "projects": [{"id": "p", "name": "P", "task": "detect",
                      "format": "yolo", "classes": ["a"],
                      "image_dir": str(images), "label_dir": str(labels)}],
    }), encoding="utf-8")
    # 注入临时 ReviewStore，避免读写当前用户的待审阅状态
    review = ReviewStore(base_dir=tmp_path / "review")
    cfg = AppConfig(projects, tmp_path, review=review)
    app.Handler.cfg = cfg
    app.Handler.cache = CacheStore()
    app.Handler.train_mgr = TrainManager()
    app.Handler.live_mgr = app.LiveManager()
    app.Handler.convert_mgr = ConvertManager()
    app.Handler.auto_mgr = AutoAnnotateManager(cfg.repo, cfg.review)

    srv = ThreadingHTTPServer(("127.0.0.1", 0), app.Handler)
    srv.daemon_threads = True
    thread = threading.Thread(target=srv.serve_forever, daemon=True)
    thread.start()
    port = srv.server_address[1]
    try:
        yield f"http://127.0.0.1:{port}", tmp_path, port
    finally:
        srv.shutdown()
        srv.server_close()
        thread.join(timeout=5)


def _get_json(url):
    with urllib.request.urlopen(url, timeout=5) as resp:
        return json.loads(resp.read().decode("utf-8"))


def test_page_and_projects(server):
    base, _, _ = server
    with urllib.request.urlopen(base + "/", timeout=5) as resp:
        assert resp.status == 200
        assert b"SegStudio" in resp.read()
    data = _get_json(base + "/api/projects")
    assert data["projects"][0]["id"] == "p"
    assert data["projects"][0]["image_count"] == 1


def test_images_and_labels(server):
    base, _, _ = server
    images = _get_json(base + "/api/projects/p/images")
    assert images["total"] == 1
    labels = _get_json(base + "/api/projects/p/labels")
    assert labels["overall"]["images"] == 1
    assert labels["overall"]["class_counts"]["a"] == 1


def test_invalid_annotation_keeps_file(server):
    base, tmp_path, _ = server
    label = tmp_path / "labels" / "a.txt"
    before = label.read_text(encoding="utf-8")
    body = json.dumps({"width": 20, "height": 20, "shapes": [
        {"type": "rect", "label": "a", "points": [[10, 10], [30, 10]]}]}).encode()
    req = urllib.request.Request(base + "/api/projects/p/annotation?rel=a.png",
                                 data=body, method="POST",
                                 headers={"Content-Type": "application/json"})
    with pytest.raises(urllib.error.HTTPError) as exc:
        urllib.request.urlopen(req, timeout=5)
    assert exc.value.code == 400
    assert label.read_text(encoding="utf-8") == before


def test_valid_annotation_saves(server):
    base, tmp_path, _ = server
    body = json.dumps({"width": 20, "height": 20, "shapes": [
        {"type": "rect", "label": "a", "points": [[1, 1], [10, 10]]}]}).encode()
    req = urllib.request.Request(base + "/api/projects/p/annotation?rel=a.png",
                                 data=body, method="POST",
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=5) as resp:
        assert resp.status == 200
    text = (tmp_path / "labels" / "a.txt").read_text(encoding="utf-8")
    assert len(text.strip().splitlines()) == 1


def test_review_store_is_isolated(server):
    _, tmp_path, _ = server
    assert app.Handler.cfg.review.base_dir == tmp_path / "review"


def test_static_traversal_blocked(server):
    _, _, port = server
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
    try:
        conn.request("GET", "/static/../projects.json")
        resp = conn.getresponse()
        resp.read()
        assert resp.status == 404
    finally:
        conn.close()


def test_project_create_warns_task_mismatch(server):
    base, tmp_path, _ = server
    body = json.dumps({
        "id": "p2", "name": "P2", "task": "segment", "format": "yolo",
        "classes": ["a"], "image_dir": str(tmp_path / "images"),
        "label_dir": str(tmp_path / "labels"),
    }).encode()
    req = urllib.request.Request(base + "/api/projects", data=body, method="POST",
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=5) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    assert any("检测框" in w and "detect" in w for w in data["warnings"])

    cfg = _get_json(base + "/api/projects/p2/config")
    assert any("检测框" in w for w in cfg["warnings"])
