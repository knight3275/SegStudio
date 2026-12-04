import http.client
import json
import threading
import time
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path
from urllib.parse import quote, unquote

import cv2
import numpy as np
import pytest

import segstudio.app as app
from segstudio.config import AppConfig
from segstudio.services import AppServices
from segstudio.jobs import BaseJob, is_fastsam_model, is_sam_model, mask_result_to_shapes
from segstudio.live import LiveManager, LiveWorker
from segstudio.projects.queries import CacheConsistencyError, build_label_index
from segstudio.projects.review import ReviewStore, review_key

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
    srv = ThreadingHTTPServer(("127.0.0.1", 0), app.Handler)
    srv.services = AppServices.create(cfg, app.render_overlay)
    global SERVICES
    SERVICES = srv.services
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


def _post_json(url, payload):
    req = urllib.request.Request(
        url, data=json.dumps(payload).encode(), method="POST",
        headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=10) as resp:
        return json.loads(resp.read().decode("utf-8"))


def test_dataset_scan_infers_classes_from_project(server):
    base, tmp_path, _ = server
    body = {"source": "yolo", "task": "detect",
            "input_dir": str(tmp_path / "images"),
            "label_dir": str(tmp_path / "labels"), "classes": ""}
    data = _post_json(base + "/api/dataset/scan", body)
    # 输入目录就是项目 p 的 image_dir，类别应从项目配置读取成 "a"
    assert data["classes"] == ["a"]
    assert data["classes_source"] == "p"
    assert data["classes_generic"] is False


def _post_expect_error(url, payload):
    req = urllib.request.Request(
        url, data=json.dumps(payload).encode(), method="POST",
        headers={"Content-Type": "application/json"})
    with pytest.raises(urllib.error.HTTPError) as exc:
        urllib.request.urlopen(req, timeout=5)
    return exc.value.code, json.loads(exc.value.read().decode("utf-8"))


def test_train_start_requires_data_yaml(server):
    base, tmp_path, _ = server
    for data in ("", str(tmp_path / "missing.yaml")):
        code, err = _post_expect_error(
            base + "/api/train/start",
            {"model": "yolo26s.pt", "train": {"data": data}})
        assert code == 400
        assert "data.yaml" in err["error"]


def test_train_start_requires_model(server):
    base, tmp_path, _ = server
    data_yaml = tmp_path / "data.yaml"
    data_yaml.write_text("names:\n  0: a\n", encoding="utf-8")
    code, err = _post_expect_error(
        base + "/api/train/start",
        {"model": "", "train": {"data": str(data_yaml)}})
    assert code == 400
    assert "模型" in err["error"]


def test_train_autotune_endpoint(server):
    base, tmp_path, _ = server
    root = tmp_path / "ds"
    for split, n in (("train", 12), ("val", 3)):
        (root / "images" / split).mkdir(parents=True)
        (root / "labels" / split).mkdir(parents=True)
        for i in range(n):
            cv2.imwrite(str(root / "images" / split / f"{i}.png"),
                        np.full((80, 160, 3), i + (100 if split == 'val' else 0), np.uint8))
            (root / "labels" / split / f"{i}.txt").write_text(
                "0 0.500000 0.500000 0.200000 0.300000\n", encoding="utf-8")
    yaml_path = root / "data.yaml"
    yaml_path.write_text(
        "train: images/train\nval: images/val\nnames:\n  0: a\n",
        encoding="utf-8")
    data = _post_json(base + "/api/train/autotune",
                      {"data": str(yaml_path), "task": "detect", "device": "cpu"})
    assert data["stats"]["train_images"] == 12
    assert data["applicable"]
    assert data["params"]["epochs"] == 100
    assert data["params"]["batch"] == 4
    assert data["params"]["optimizer"] == "AdamW"
    assert data["notes"]


@pytest.mark.parametrize("body", [[], {"data": []}, {"data": "x", "resume": "false"},
                                 {"data": "x", "model": {}}])
def test_train_autotune_rejects_invalid_request(server, body):
    base, _, _ = server
    code, err = _post_expect_error(base + "/api/train/autotune", body)
    assert code == 400 and err["error"]


def test_job_status_returns_latest_log_window():
    job = BaseJob()
    for i in range(450):
        job._log(f"line {i}")
    status = job.status()
    logs = status["logs"]
    assert len(logs) == BaseJob.STATUS_LOG_LINES
    assert status["log_start"] == 50
    assert logs[0] == "line 50"
    assert logs[-1] == "line 449"


def test_failed_job_log_start_not_negative(server):
    SERVICES.auto_mgr.start(
        "missing-project",
        {"model": "x", "scope": "unlabeled", "conf": 0.25,
         "iou": 0.45, "imgsz": 640, "device": ""},
        None,
    )
    deadline = time.time() + 3
    status = SERVICES.auto_mgr.status()
    while status["running"] and time.time() < deadline:
        time.sleep(0.01)
        status = SERVICES.auto_mgr.status()
    assert status["error"]
    assert status["log_start"] >= 0
    assert len(status["logs"]) >= 1


def test_log_tail_snapshot_keeps_absolute_start():
    from segstudio.jobs import LogTail
    log = LogTail(maxlen=10)
    for i in range(4):
        log.feed(f"line {i}\n")
    log.feed("partial")
    lines, start = log.snapshot(3)
    assert lines == ["line 2", "line 3", "partial"]
    assert start == 2

    evicted = LogTail(maxlen=3)
    for i in range(5):
        evicted.feed(f"line {i}\n")
    lines, start = evicted.snapshot(5)
    assert lines == ["line 2", "line 3", "line 4"]
    assert start == 2


def test_live_manager_keeps_only_current_model():
    class Dummy:
        def __init__(self, path):
            self.path = path

    mgr = LiveManager(model_factory=lambda path: Dummy(path))
    for i in range(20):
        model = mgr.load_model(f"m{i}.pt")
        assert model.path == f"m{i}.pt"
    assert mgr.model_path == "m19.pt"
    assert mgr.model.path == "m19.pt"
    assert not hasattr(mgr, "models")


def test_sam_model_detection_and_shapes():
    assert is_sam_model("D:/weights/sam2.1_t.pt")
    assert is_sam_model("sam_b.pt")
    assert is_sam_model("mobile_sam.pt")
    assert is_sam_model("sam3.1_multiplex.pt")
    assert not is_sam_model("yolo26s-seg.pt")
    assert not is_sam_model("FastSAM-s.pt")   # FastSAM 不是 SAM
    assert is_fastsam_model("FastSAM-s.pt")
    assert is_fastsam_model("FastSAM-x.pt")
    assert not is_fastsam_model("sam2.1_t.pt")
    assert app._infer_task("sam2.1_t.pt") == "segment"
    assert app._infer_task("FastSAM-s.pt") == "segment"

    class Masks:
        xy = [np.array([[0, 0], [10, 0], [10, 10], [0, 10]], dtype=float),
              np.array([[1, 1], [2, 2]], dtype=float)]

    class Result:
        masks = Masks()

    shapes = mask_result_to_shapes(Result(), "cloth0")
    assert len(shapes) == 1
    assert shapes[0]["type"] == "polygon"
    assert shapes[0]["label"] == "cloth0"
    assert len(shapes[0]["points"]) == 4


def test_auto_annotate_rejects_sam_for_detect_project(server):
    base, tmp_path, _ = server
    model = tmp_path / "sam2.1_t.pt"
    model.write_bytes(b"dummy")
    code, err = _post_expect_error(
        base + "/api/projects/p/auto_annotate",
        {"model": str(model), "scope": "unlabeled", "sam_class": "a"})
    assert code == 400
    assert "SAM" in err["error"]


def test_auto_annotate_rejects_fastsam_for_detect_project(server):
    base, tmp_path, _ = server
    model = tmp_path / "FastSAM-s.pt"
    model.write_bytes(b"dummy")
    code, err = _post_expect_error(
        base + "/api/projects/p/auto_annotate",
        {"model": str(model), "scope": "unlabeled", "sam_class": "a"})
    assert code == 400
    assert "FastSAM" in err["error"]


def test_cache_consistency_error_returns_503(server):
    base, _, _ = server

    class BrokenQueries:
        def listing(self, pid):
            raise CacheConsistencyError("项目状态持续变化，请重试")

    original = SERVICES.queries
    SERVICES.queries = BrokenQueries()
    try:
        with pytest.raises(urllib.error.HTTPError) as exc:
            urllib.request.urlopen(base + "/api/projects/p/images", timeout=5)
        assert exc.value.code == 503
        error = json.loads(exc.value.read().decode("utf-8"))["error"]
        assert "持续变化" in error
    finally:
        SERVICES.queries = original


def test_project_import_adds_dataset(server):
    base, tmp_path, _ = server
    src = tmp_path / "src"
    (src / "images" / "train").mkdir(parents=True)
    (src / "labels" / "train").mkdir(parents=True)
    cv2.imwrite(str(src / "images" / "train" / "b.png"),
                np.zeros((24, 32, 3), np.uint8))
    (src / "labels" / "train" / "b.txt").write_text(
        "0 0.500000 0.500000 0.200000 0.200000\n", encoding="utf-8")
    data = _post_json(base + "/api/projects/p/import", {
        "source_dir": str(src), "source": "yolo", "split": "train",
        "on_conflict": "rename", "add_classes": True,
    })
    assert data["imported"] == 1
    assert (tmp_path / "images" / "train" / "b.png").is_file()
    assert (tmp_path / "labels" / "train" / "b.txt").is_file()


def test_label_index_skips_bad_labelme_shape(tmp_path):
    img = tmp_path / "a.png"
    cv2.imwrite(str(img), np.zeros((24, 32, 3), np.uint8))
    (tmp_path / "a.json").write_text(json.dumps({
        "imageWidth": 32, "imageHeight": 24,
        "shapes": [None, {"shape_type": "rectangle", "label": "a",
                          "points": [[1, 1], [5, 5]]}],
    }), encoding="utf-8")
    proj = {"format": "labelme", "task": "segment", "classes": ["a"],
            "image_dir": tmp_path, "label_dir": tmp_path}
    idx = build_label_index(proj)
    assert idx["overall"]["shapes"] == 1
    assert idx["images"][0]["shapes"] == 1


def test_label_index_rejects_incomplete_yolo_line(tmp_path):
    img = tmp_path / "b.png"
    cv2.imwrite(str(img), np.zeros((24, 32, 3), np.uint8))
    (tmp_path / "b.txt").write_text(
        "0 0.5 0.5 0.2 0.2 0.1\n0 0.5 0.5 0.2 0.2\n", encoding="utf-8")
    proj = {"format": "yolo", "task": "detect", "classes": ["a"],
            "image_dir": tmp_path, "label_dir": tmp_path}
    idx = build_label_index(proj)
    assert idx["overall"]["shapes"] == 1
    assert idx["images"][0]["shapes"] == 1


def test_label_delete_bumps_thumb_version(server):
    base, _, _ = server
    with urllib.request.urlopen(base + "/api/projects/p/thumb?rel=a.png", timeout=5) as r:
        before = r.read()
    first = _get_json(base + "/api/projects/p/images")
    data = _post_json(base + "/api/projects/p/delete",
                      {"rels": ["a.png"], "target": "labels"})
    assert data["deleted_labels"] == 1
    second = _get_json(base + "/api/projects/p/images")
    assert second["version"] > first["version"]
    assert second["images"][0]["has_label"] is False
    with urllib.request.urlopen(base + "/api/projects/p/thumb?rel=a.png", timeout=5) as r:
        after = r.read()
    assert before != after


def test_dynamic_responses_not_cached(server):
    base, _, _ = server
    for path in ("/api/projects/p/images", "/api/projects/p/thumb?rel=a.png"):
        with urllib.request.urlopen(base + path, timeout=5) as resp:
            assert resp.headers.get("Cache-Control") == "no-store"


def test_dataset_scan_flags_generic_classes(server):
    base, tmp_path, _ = server
    raw = tmp_path / "raw"
    (raw / "images").mkdir(parents=True)
    (raw / "labels").mkdir()
    cv2.imwrite(str(raw / "images" / "b.png"), np.zeros((20, 20, 3), np.uint8))
    (raw / "labels" / "b.txt").write_text(
        "0 0.500000 0.500000 0.200000 0.200000\n", encoding="utf-8")
    body = {"source": "yolo", "task": "detect",
            "input_dir": str(raw), "classes": ""}
    data = _post_json(base + "/api/dataset/scan", body)
    # 没有任何类别来源时，应识别为占位名并给出提示
    assert data["classes"] == ["class0"]
    assert data["classes_generic"] is True
    assert any("没有读取到类别名" in w for w in data["warnings"])


def test_dataset_scan_source_yaml_wins_over_project(server):
    base, tmp_path, _ = server
    (tmp_path / "data.yaml").write_text("names:\n  0: fromyaml\n", encoding="utf-8")
    body = {"source": "yolo", "task": "detect",
            "input_dir": str(tmp_path / "images"),
            "label_dir": str(tmp_path / "labels"), "classes": ""}
    data = _post_json(base + "/api/dataset/scan", body)
    assert data["classes"] == ["fromyaml"]
    assert "classes_source" not in data


def test_dataset_scan_keeps_user_classes(server):
    base, tmp_path, _ = server
    body = {"source": "yolo", "task": "detect",
            "input_dir": str(tmp_path / "images"),
            "label_dir": str(tmp_path / "labels"), "classes": "custom"}
    data = _post_json(base + "/api/dataset/scan", body)
    assert data["classes"] == ["custom"]
    assert "classes_source" not in data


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
    assert SERVICES.cfg.review.base_dir == tmp_path / "review"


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


def test_live_stream_rejects_bad_file(server):
    base, tmp_path, _ = server
    txt = tmp_path / "note.txt"
    txt.write_text("not media", encoding="utf-8")
    cases = [
        "source=file",
        "source=file&path=" + quote(str(tmp_path / "missing.mp4")),
        "source=file&path=" + quote(str(txt)),
    ]
    for query in cases:
        with pytest.raises(urllib.error.HTTPError) as exc:
            urllib.request.urlopen(
                base + "/api/live/stream?model=yolo26s.pt&" + query, timeout=5)
        assert exc.value.code == 400


def test_live_stream_duplicates_single_image_frame(server):
    base, tmp_path, _ = server
    img = tmp_path / "x.png"
    cv2.imwrite(str(img), np.zeros((8, 8, 3), np.uint8))
    jpeg = b"\xff\xd8fakejpeg\xff\xd9"

    class FakeWorker:
        def __init__(self):
            self.lock = threading.Lock()
            self.jpeg = jpeg
            self.seq = 1
            self.stats = {}
            self.is_image = True
            self._thread = None

    class FakeManager:
        def ensure(self, *args, **kwargs):
            return FakeWorker()

    original = SERVICES.live_mgr
    SERVICES.live_mgr = FakeManager()
    conn = http.client.HTTPConnection("127.0.0.1", server[2], timeout=3)
    try:
        conn.request("GET", "/api/live/stream?model=m.pt&source=file&path="
                     + quote(str(img)))
        resp = conn.getresponse()
        assert resp.status == 200
        data = b""
        try:
            while data.count(b"--frame") < 2 and len(data) < 65536:
                chunk = resp.read1(4096)
                if not chunk:
                    break
                data += chunk
        except OSError:
            pass
        assert data.count(b"--frame") >= 2
    finally:
        conn.close()
        SERVICES.live_mgr = original


def test_live_image_endpoint_returns_annotated_jpeg(server):
    base, tmp_path, _ = server
    img = tmp_path / "x.png"
    cv2.imwrite(str(img), np.zeros((8, 8, 3), np.uint8))

    class Boxes:
        conf = np.array([0.8])

        def __len__(self):
            return 1

    class Result:
        boxes = Boxes()

        def plot(self):
            return np.zeros((8, 8, 3), np.uint8)

    class Model:
        def __call__(self, frame, **kw):
            return [Result()]

    class FakeManager:
        def infer_image(self, path, image, conf, imgsz, device):
            return Model()(image)[0], 1.0

    original = SERVICES.live_mgr
    SERVICES.live_mgr = FakeManager()
    try:
        with urllib.request.urlopen(
                base + "/api/live/image?model=m.pt&path=" + quote(str(img)),
                timeout=5) as resp:
            assert resp.status == 200
            assert resp.headers["Content-Type"] == "image/jpeg"
            data = resp.read()
            stats = json.loads(unquote(resp.headers["X-Live-Stats"]))
            assert stats["n"] == 1
            assert stats["conf"] == 0.8
            assert data[:2] == b"\xff\xd8"
    finally:
        SERVICES.live_mgr = original


def test_live_worker_image_file(tmp_path):
    img_path = tmp_path / "x.png"
    cv2.imwrite(str(img_path), np.zeros((32, 48, 3), np.uint8))

    class Boxes:
        conf = np.array([0.91])

        def __len__(self):
            return 1

    class Result:
        boxes = Boxes()

        def plot(self):
            return np.zeros((32, 48, 3), np.uint8)

    class Model:
        def __call__(self, frame, **kw):
            return [Result()]

    worker = LiveWorker("fake.pt", "file", str(img_path), 0.25, 640, "",
                            1280, 720, 30, lambda _: Model())
    worker.start()
    try:
        deadline = time.time() + 5
        while time.time() < deadline and worker.jpeg is None:
            time.sleep(0.02)
        assert worker.jpeg
        with worker.lock:
            stats = dict(worker.stats)
        assert stats["n"] == 1
        assert stats["conf"] == 0.91
    finally:
        worker.stop()
        worker.join(timeout=5)


def test_auto_examples_summary(server):
    base, _, _ = server
    summary = _get_json(base + "/api/projects/p/auto_examples")
    assert summary["examples"] == 1
    assert summary["targets"] == 0
    assert summary["ready"] is False
    assert summary["class_images"] == {"a": 1}


def test_auto_examples_auto_model_and_options(server, monkeypatch):
    base, tmp_path, _ = server
    model = tmp_path / "yolo26n.pt"
    model.write_bytes(b"dummy")
    monkeypatch.setattr(app, "discover_models", lambda cfg: [
        {"path": str(model), "project": None}])
    sent = []
    monkeypatch.setattr(SERVICES.auto_mgr, "start", lambda pid, opts, cb: sent.append((pid, opts)))
    result = _post_json(base + "/api/projects/p/auto_annotate", {"mode": "examples"})
    assert result["ok"]
    assert sent[0][0] == "p"
    assert sent[0][1]["model"] == str(model)
    assert sent[0][1]["epochs"] == 40
    assert sent[0][1]["scope"] == "unlabeled"


@pytest.mark.parametrize("body, message", [
    ({"mode": "unknown"}, "mode"),
    ({"mode": "examples", "scope": "all"}, "无标注"),
    ({"mode": "examples", "epochs": 0}, "轮数"),
    ({"mode": "examples", "epochs": 201}, "轮数"),
    ({"mode": "examples", "device": "0,1"}, "单张 GPU"),
])
def test_auto_examples_invalid_options(server, body, message):
    base, tmp_path, _ = server
    model = tmp_path / "base.pt"
    model.write_bytes(b"dummy")
    code, err = _post_expect_error(base + "/api/projects/p/auto_annotate", dict(body, model=str(model)))
    assert code == 400 and message in err["error"]


def test_auto_examples_rejects_parallel_training(server, monkeypatch):
    base, tmp_path, _ = server
    model = tmp_path / "base.pt"
    model.write_bytes(b"dummy")
    monkeypatch.setattr(SERVICES.train_mgr, "status", lambda: {"running": True})
    code, err = _post_expect_error(base + "/api/projects/p/auto_annotate",
                                  {"mode": "examples", "model": str(model)})
    assert code == 409 and "训练" in err["error"]


def test_train_rejects_parallel_example_learning(server, monkeypatch):
    base, tmp_path, _ = server
    data = tmp_path / "data.yaml"
    data.write_text("names: [a]", encoding="utf-8")
    monkeypatch.setattr(SERVICES.auto_mgr, "status", lambda: {"running": True, "phase": "learning"})
    code, err = _post_expect_error(base + "/api/train/start",
                                  {"model": "base.pt", "train": {"data": str(data)}})
    assert code == 409 and "示例学习" in err["error"]


def test_delete_labels_uses_sibling_labels_dir(server):
    base, tmp_path, _ = server
    root = tmp_path / "ds"
    (root / "images" / "train").mkdir(parents=True)
    (root / "labels" / "train").mkdir(parents=True)
    cv2.imwrite(str(root / "images" / "train" / "a.png"),
                np.zeros((24, 32, 3), np.uint8))
    (root / "labels" / "train" / "a.txt").write_text(
        "0 0.500000 0.500000 0.200000 0.200000\n", encoding="utf-8")
    cfg = SERVICES.cfg
    cfg.repo.add({"id": "sib", "name": "Sib", "task": "detect",
                  "format": "yolo", "classes": ["a"],
                  "image_dir": str(root / "images")})
    key = review_key("sib", root / "images")
    cfg.review.add_pending_review(key, ["train/a.png", "train/missing.png"])
    data = _post_json(base + "/api/projects/sib/delete", {
        "rels": ["train/a.png", "train/missing.png"], "target": "labels"})
    assert data["deleted_labels"] == 1
    assert data["missing_labels"] == 1
    assert data["skipped"] == []
    assert not (root / "labels" / "train" / "a.txt").exists()
    assert cfg.review.pending_review(key) == {"train/missing.png"}


def test_project_import_dedup_uses_sibling_labels(server):
    base, tmp_path, _ = server
    root = tmp_path / "ds2"
    (root / "images" / "train").mkdir(parents=True)
    (root / "labels" / "train").mkdir(parents=True)
    # 只有标签、没有同名图片：只扫图片目录会漏掉这个 stem
    (root / "labels" / "train" / "a.txt").write_text(
        "0 0.500000 0.500000 0.200000 0.200000\n", encoding="utf-8")
    src = tmp_path / "src2"
    (src / "images" / "train").mkdir(parents=True)
    (src / "labels" / "train").mkdir(parents=True)
    cv2.imwrite(str(src / "images" / "train" / "a.png"),
                np.zeros((24, 32, 3), np.uint8))
    (src / "labels" / "train" / "a.txt").write_text(
        "0 0.500000 0.500000 0.200000 0.200000\n", encoding="utf-8")
    cfg = SERVICES.cfg
    cfg.repo.add({"id": "dedup", "name": "Dedup", "task": "detect",
                  "format": "yolo", "classes": ["a"],
                  "image_dir": str(root / "images")})
    data = _post_json(base + "/api/projects/dedup/import", {
        "source_dir": str(src), "source": "yolo", "split": "train",
        "on_conflict": "rename", "add_classes": True})
    assert data["imported"] == 1
    assert (root / "images" / "train" / "a__1.png").is_file()
    assert not (root / "images" / "train" / "a.png").exists()
    assert (root / "labels" / "train" / "a__1.txt").is_file()


def test_project_delete_discards_review_scope(server):
    base, _, _ = server
    cfg = SERVICES.cfg
    proj = cfg.repo.get("p")
    key = review_key("p", proj["image_dir"])
    cfg.review.add_pending_review(key, ["a.png"])
    req = urllib.request.Request(base + "/api/projects/p", method="DELETE")
    with urllib.request.urlopen(req, timeout=5) as resp:
        assert resp.status == 200
    assert cfg.review.pending_review(key) == set()


def test_review_legacy_migration_endpoint(server):
    base, tmp_path, _ = server
    legacy = tmp_path / "review" / "p.json"
    legacy.parent.mkdir(parents=True, exist_ok=True)
    legacy.write_text('["a.png"]', encoding="utf-8")
    data = _post_json(base + "/api/projects/p/review_migrate", {})
    assert data["migrated"] == 1
    proj = SERVICES.cfg.repo.get("p")
    key = review_key("p", proj["image_dir"])
    assert SERVICES.cfg.review.pending_review(key) == {"a.png"}
    assert not legacy.exists()
