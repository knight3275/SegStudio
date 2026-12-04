import json
import sys
import threading
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

import segstudio.datasets.tools as dataset_tools
import segstudio.jobs as jobs
from segstudio.training.examples import collect_examples, learn_examples, prepare_dataset
from segstudio.training.example_worker import train_examples
from segstudio.cache import CacheStore
from segstudio.projects.data import label_path, write_annotation
from segstudio.projects.writes import ProjectWrites
from segstudio.projects.review import ReviewStore, review_key

@pytest.fixture
def project(tmp_path):
    images, labels = tmp_path / "images", tmp_path / "custom_labels"
    images.mkdir()
    labels.mkdir()
    proj = {"id": "p", "task": "detect", "format": "yolo", "classes": ["cloth"],
            "image_dir": images, "label_dir": labels}
    for i in range(4):
        cv2.imwrite(str(images / f"{i}.png"), np.full((32, 48, 3), i * 40, np.uint8))
        if i < 3:
            (labels / f"{i}.txt").write_text("0 0.5 0.5 0.4 0.4\n", encoding="utf-8")
    return proj


def test_plan_custom_labels_and_holdout(project):
    plan = collect_examples(project, set())
    assert plan["summary"]["ready"]
    assert plan["summary"]["examples"] == 3
    assert plan["summary"]["targets"] == 1
    assert len(plan["validation"]) == 1
    assert plan["summary"]["class_images"] == {"cloth": 3}


def test_pending_excluded(project):
    plan = collect_examples(project, {"0.png"})
    assert not plan["summary"]["ready"]
    assert [s["rel"] for s in plan["samples"]] == ["1.png", "2.png"]


def test_duplicates_do_not_inflate_count(project):
    (project["image_dir"] / "1.png").write_bytes((project["image_dir"] / "0.png").read_bytes())
    plan = collect_examples(project, set())
    assert plan["summary"]["examples"] == 2
    assert not plan["summary"]["ready"]


def test_duplicate_conflict_rejected(project):
    (project["image_dir"] / "1.png").write_bytes((project["image_dir"] / "0.png").read_bytes())
    label_path(project, "1.png").write_text("0 0.3 0.3 0.2 0.2\n", encoding="utf-8")
    assert any("不一致" in s for s in collect_examples(project, set())["summary"]["issues"])


@pytest.mark.parametrize("text", ["0 nan 0.5 0.2 0.2", "0.5 0.5 0.5 0.2 0.2",
                                  "1 0.5 0.5 0.2 0.2", "0 0.5 0.5 -0.2 0.2", "0 0.5 0.5"])
def test_invalid_yolo_blocks_learning(project, text):
    label_path(project, "0.png").write_text(text, encoding="utf-8")
    plan = collect_examples(project, set())
    assert not plan["summary"]["ready"]
    assert any("0.png" in s for s in plan["summary"]["issues"])


def test_missing_class_blocks_learning(project):
    project["classes"].append("other")
    summary = collect_examples(project, set())["summary"]
    assert not summary["ready"] and summary["missing_classes"] == ["other"]


def test_original_validation_excluded(project):
    (project["image_dir"] / "val").mkdir()
    (project["label_dir"] / "val").mkdir()
    (project["image_dir"] / "val/sample.png").write_bytes((project["image_dir"] / "0.png").read_bytes())
    (project["label_dir"] / "val/sample.txt").write_text("0 0.5 0.5 0.4 0.4\n")
    assert not collect_examples(project, set())["samples"]


@pytest.mark.parametrize("task,shape", [
    ("detect", {"type": "rect", "label": "cloth", "points": [[5, 5], [20, 20]]}),
    ("segment", {"type": "polygon", "label": "cloth", "points": [[5, 5], [20, 5], [20, 20]]}),
    ("obb", {"type": "obb", "label": "cloth", "points": [[5, 5], [20, 5], [20, 20], [5, 20]]}),
])
def test_labelme_snapshot_conversion(project, tmp_path, task, shape):
    project.update(format="labelme", task=task)
    for i in range(3):
        write_annotation(project, f"{i}.png", [shape], 48, 32)
    plan = collect_examples(project, set())
    assert plan["summary"]["ready"]
    run = tmp_path / "run"
    run.mkdir()
    assert prepare_dataset(project, plan, run).is_file()
    train = list((run / "dataset/images/train").glob("*.png"))
    val = list((run / "dataset/images/val").glob("*.png"))
    assert len(train) == 2 and len(val) == 1
    assert {p.name for p in train}.isdisjoint(p.name for p in val)
    assert len(list((run / "dataset/labels").rglob("*.txt"))) == 3
    assert json.loads((run / "examples.json").read_text())["classes"] == ["cloth"]


def test_changed_image_aborts_snapshot(project, tmp_path):
    plan = collect_examples(project, set())
    (project["image_dir"] / "0.png").write_bytes(b"changed")
    with pytest.raises(ValueError, match="已变化"):
        prepare_dataset(project, plan, tmp_path / "run")


def test_selection_cancellable(project):
    with pytest.raises(dataset_tools.Stopped):
        collect_examples(project, set(), lambda: True)


def test_worker_output_and_parameters(tmp_path):
    seen = {}
    class Model:
        task = "detect"
        def add_callback(self, name, callback):
            seen[name] = callback
        def train(self, **kwargs):
            seen.update(kwargs)
    train_examples({"model": "base.pt", "task": "detect", "data": "data.yaml",
                    "run_dir": str(tmp_path), "epochs": 40, "imgsz": 640,
                    "batch": 2, "device": "cpu"}, lambda p: Model())
    assert seen["data"] == "data.yaml"
    assert seen["project"] == str(tmp_path.resolve()) and seen["name"] == "fit"
    assert seen["workers"] == 0 and seen["optimizer"] == "AdamW" and seen["mosaic"] == 0
    assert seen["nbs"] == seen["batch"]  # tiny datasets must update weights every batch


def test_child_terminated_on_stop(project, tmp_path):
    pkg = tmp_path / "pkg"
    pkg.mkdir()
    (pkg / "segstudio" / "training").mkdir(parents=True)
    (pkg / "segstudio" / "training" / "example_worker.py").write_text(
        "import time\nprint('child-ready', flush=True)\nwhile True: time.sleep(.1)\n")
    event = threading.Event()
    logs = []
    def log(line):
        logs.append(line)
        if "child-ready" in line:
            event.set()
    with pytest.raises(dataset_tools.Stopped):
        learn_examples(project, collect_examples(project, set()),
                       {"model": "base.pt", "epochs": 2, "imgsz": 64, "device": "cpu"},
                       pkg, log, lambda *args: None, event.is_set)
    assert "child-ready" in logs


def run_manager(project, tmp_path, monkeypatch, predict=None, examples=False):
    repo = SimpleNamespace(lock=threading.RLock(), get=lambda pid: project)
    review = ReviewStore(tmp_path / "review")
    manager = jobs.AutoAnnotateManager(repo, review,
                                       ProjectWrites(repo, review, CacheStore()))
    shape = {"type": "rect", "label": "cloth", "points": [[5, 5], [20, 20]]}
    class Model:
        task = "detect"
        def __init__(self, path):
            self.path = path
        def predict(self, *args, **kwargs):
            if predict:
                predict()
            return [SimpleNamespace(orig_shape=(32, 48))]
    monkeypatch.setitem(sys.modules, "ultralytics", SimpleNamespace(YOLO=Model))
    monkeypatch.setattr(jobs, "result_to_shapes", lambda *args: ([shape], set()))
    manager.start("p", {"mode": "examples" if examples else "model", "model": "base.pt",
                        "scope": "unlabeled", "conf": .25, "iou": .45,
                        "imgsz": 64, "device": "cpu"}, lambda pid: None)
    manager.thread.join(timeout=5)
    assert not manager.status()["running"]
    return manager


def test_learning_precedes_prediction_and_marks_pending(project, tmp_path, monkeypatch):
    calls = []
    def learn(*args):
        calls.append("learn")
        return "trained.pt"
    monkeypatch.setattr(jobs, "learn_examples", learn)
    original = label_path(project, "0.png").read_bytes()
    manager = run_manager(project, tmp_path, monkeypatch, lambda: calls.append("predict"), True)
    assert manager.status()["error"] is None and calls == ["learn", "predict"]
    assert manager.status()["result"]["model"] == "trained.pt"
    assert manager.review.pending_review(review_key("p", project["image_dir"])) == {"3.png"}
    assert label_path(project, "0.png").read_bytes() == original


def test_manual_save_during_inference_preserved(project, tmp_path, monkeypatch):
    def manual_save():
        label_path(project, "3.png").write_text("manual", encoding="utf-8")
    manager = run_manager(project, tmp_path, monkeypatch, manual_save)
    assert manager.status()["error"] is None
    assert manager.status()["result"]["skipped"] == 1
    assert label_path(project, "3.png").read_text() == "manual"
    assert not manager.review.pending_review(review_key("p", project["image_dir"]))


def test_project_change_aborts_write(project, tmp_path, monkeypatch):
    manager = run_manager(project, tmp_path, monkeypatch, lambda: project.update(classes=["changed"]))
    assert "配置已变化" in manager.status()["error"]
    assert not label_path(project, "3.png").exists()
