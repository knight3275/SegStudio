import threading
import time

import pytest

import segstudio.projects.writes as writes_mod
from segstudio.projects.data import project_context
from segstudio.projects.review import ReviewStore, review_key
from segstudio.projects.writes import ProjectWrites


class Repo:
    def __init__(self):
        self.lock = threading.RLock()

    def get(self, pid):
        return {"id": pid, "image_dir": None}


class Cache:
    def __init__(self):
        self.calls = []

    def invalidate(self, pid, rel=None):
        self.calls.append((pid, rel))


def test_import_serializes_per_project(monkeypatch):
    cache = Cache()
    writes = ProjectWrites(Repo(), None, cache)
    active = peak = 0
    guard = threading.Lock()
    barrier = threading.Barrier(2)

    def fake_import(repo, proj, opts):
        nonlocal active, peak
        with guard:
            active += 1
            peak = max(peak, active)
        time.sleep(0.05)
        with guard:
            active -= 1
        return {"ok": True}

    monkeypatch.setattr(writes_mod, "import_into_project", fake_import)

    def run():
        barrier.wait()
        writes.import_data("p", {})

    threads = [threading.Thread(target=run) for _ in range(2)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=5)

    assert peak == 1
    assert len(cache.calls) == 2


def test_import_invalidates_on_failure(monkeypatch):
    cache = Cache()
    writes = ProjectWrites(Repo(), None, cache)

    def broken_import(repo, proj, opts):
        raise OSError("disk full")

    monkeypatch.setattr(writes_mod, "import_into_project", broken_import)
    with pytest.raises(OSError):
        writes.import_data("p", {})
    assert cache.calls == [("p", None)]


def make_project(tmp_path):
    images, labels = tmp_path / "images", tmp_path / "labels"
    images.mkdir()
    labels.mkdir()
    (images / "a.png").write_bytes(b"image")
    project = {"id": "p", "name": "P", "image_dir": images,
               "label_dir": labels, "format": "yolo", "task": "detect",
               "classes": ["a"], "data_yaml": None, "weights_roots": []}
    class ProjectRepo:
        def __init__(self):
            self.lock = threading.RLock()
        def get(self, pid):
            return project if pid == "p" else None
    review = ReviewStore(tmp_path / "review")
    cache = Cache()
    return ProjectRepo(), review, cache, project, images, labels


def test_commit_ai_annotation_marks_pending_and_invalidates(tmp_path):
    repo, review, cache, project, images, labels = make_project(tmp_path)
    writes = ProjectWrites(repo, review, cache)
    shapes = [{"type": "rect", "label": "a", "points": [[2, 2], [10, 10]]}]
    assert writes.commit_ai_annotation(
        "p", "a.png", shapes, 32, 32, context=project_context(project))
    assert (labels / "a.txt").is_file()
    assert review.pending_review(review_key("p", images)) == {"a.png"}
    assert cache.calls[-1] == ("p", "a.png")


def test_commit_ai_annotation_skips_existing_label(tmp_path):
    repo, review, cache, project, _, labels = make_project(tmp_path)
    (labels / "a.txt").write_text("0 0.5 0.5 0.2 0.2\n", encoding="utf-8")
    writes = ProjectWrites(repo, review, cache)
    assert writes.commit_ai_annotation(
        "p", "a.png", [], 32, 32, context=project_context(project),
        skip_if_labeled=True) is False
    assert not review.pending_review(review_key("p", project["image_dir"]))


def test_commit_ai_annotation_rejects_changed_context(tmp_path):
    repo, review, cache, _, _, _ = make_project(tmp_path)
    writes = ProjectWrites(repo, review, cache)
    with pytest.raises(ValueError, match="配置已变化"):
        writes.commit_ai_annotation("p", "a.png", [], 32, 32, context=("changed",))


def test_ai_commit_waits_for_delete_and_skips_stale_result(tmp_path, monkeypatch):
    repo, review, cache, project, images, labels = make_project(tmp_path)
    writes = ProjectWrites(repo, review, cache)
    key = review_key("p", images)
    review.add_pending_review(key, ["a.png"])

    delete_started = threading.Event()
    allow_delete = threading.Event()
    original = writes._delete_items_locked

    def slow_delete(pid, rels, target):
        delete_started.set()
        assert allow_delete.wait(2)
        return original(pid, rels, target)

    monkeypatch.setattr(writes, "_delete_items_locked", slow_delete)
    result = []
    commit_started = threading.Event()

    def do_commit():
        commit_started.set()
        result.append(writes.commit_ai_annotation(
            "p", "a.png", [{"type": "rect", "label": "a", "points": [[2, 2], [10, 10]]}],
            32, 32, context=project_context(project)))

    deleter = threading.Thread(target=lambda: writes.delete_items("p", ["a.png"], "both"))
    deleter.start()
    assert delete_started.wait(1)
    committer = threading.Thread(target=do_commit)
    committer.start()
    assert commit_started.wait(1)
    time.sleep(0.05)
    assert committer.is_alive(), "commit should wait for the project write lock"

    allow_delete.set()
    deleter.join(timeout=5)
    committer.join(timeout=5)

    assert result == [False]
    assert not (images / "a.png").exists()
    assert not (labels / "a.txt").exists()
    assert review.pending_review(key) == set()


def test_ai_commit_serializes_with_manual_save(tmp_path, monkeypatch):
    repo, review, cache, project, _, _ = make_project(tmp_path)
    writes = ProjectWrites(repo, review, cache)
    active = peak = 0
    guard = threading.Lock()
    barrier = threading.Barrier(2)

    def slow_write(current, rel, shapes, w, h):
        nonlocal active, peak
        with guard:
            active += 1
            peak = max(peak, active)
        time.sleep(0.05)
        with guard:
            active -= 1

    monkeypatch.setattr(writes_mod, "write_annotation", slow_write)
    context = project_context(project)

    def ai():
        barrier.wait()
        writes.commit_ai_annotation("p", "a.png", [], 32, 32, context=context)

    def manual():
        barrier.wait()
        writes.save_annotation("p", "a.png", [], 32, 32)

    threads = [threading.Thread(target=ai), threading.Thread(target=manual)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=5)
    assert peak == 1
