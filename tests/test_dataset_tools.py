import json
from pathlib import Path

import cv2
import numpy as np

import segstudio.datasets.tools as dt


def _img(path: Path, w=32, h=24):
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), np.zeros((h, w, 3), np.uint8))


def _labelme(root: Path, rel: str, label="a"):
    img = root / rel
    _img(img)
    doc = {
        "version": "4.0.6", "imageWidth": 32, "imageHeight": 24,
        "imagePath": img.name,
        "shapes": [{"label": label, "points": [[4, 4], [20, 4], [20, 20]],
                    "shape_type": "polygon", "flags": {}}],
    }
    img.with_suffix(".json").write_text(json.dumps(doc), encoding="utf-8")


def test_stem_collision_naming():
    used = set()
    n1 = dt.dest_name("nested/a.jpg", ".jpg", used)
    n2 = dt.dest_name("nested__a.png", ".png", used)
    assert Path(n1).stem != Path(n2).stem


def test_dest_name_skip_conflict():
    used = set()
    assert dt.dest_name("a.jpg", ".jpg", used, "skip") == "a.jpg"
    assert dt.dest_name("a.png", ".png", used, "skip") is None
    assert dt.dest_name("a.png", ".png", used, "rename") == "a__1.png"


def test_yolo_class_id_mapping_without_names(tmp_path):
    root = tmp_path / "yolo"
    root.mkdir()
    _img(root / "a.png")
    _img(root / "b.png")
    (root / "a.txt").write_text("5 0.5 0.5 0.2 0.2\n", encoding="utf-8")
    (root / "b.txt").write_text("0 0.5 0.5 0.2 0.2\n", encoding="utf-8")
    loaded = dt.load_samples(root, "yolo", "detect")
    labels = {s["rel"]: s["shapes"][0]["label"] for s in loaded["samples"]}
    assert labels["a.png"] == "class5"
    assert labels["b.png"] == "class0"
    assert labels["a.png"] != labels["b.png"]


def test_label_dir_override(tmp_path):
    images = tmp_path / "images"
    labels = tmp_path / "custom_labels"
    images.mkdir()
    labels.mkdir()
    _img(images / "a.png")
    (labels / "a.txt").write_text("0 0.5 0.5 0.2 0.2\n", encoding="utf-8")
    loaded = dt.load_samples(images, "yolo", "detect",
                             class_names=["a"], label_dir=labels)
    assert len(loaded["samples"]) == 1
    assert loaded["samples"][0]["has_labels"] is True
    assert loaded["samples"][0]["shapes"][0]["label"] == "a"


def test_load_samples_returns_uniform_result(tmp_path):
    root = tmp_path / "labelme"
    _labelme(root, "a.png")
    loaded = dt.load_samples(root, "labelme", "segment")
    assert set(loaded) == {"samples", "classes", "warnings"}
    assert loaded["classes"] == ["a"]


def test_convert_naming_collision_outputs_two_labels(tmp_path):
    src = tmp_path / "src"
    _labelme(src, "nested/a.jpg")
    _labelme(src, "nested__a.png")
    out = tmp_path / "out"
    cfg = dt.validate_config({
        "source": "labelme", "target": "yolo", "layout": "flat",
        "task": "segment", "input_dir": str(src), "output_dir": str(out),
        "classes": "a", "val_ratio": 0,
    })
    dt.convert(cfg, lambda m: None, lambda d, t: None, lambda: False)
    labels = list((out / "labels").rglob("*.txt"))
    images = list((out / "images").rglob("*.jpg")) + list((out / "images").rglob("*.png"))
    assert len(labels) == 2
    assert len(images) == 2
    assert {p.stem for p in labels} == {p.stem for p in images}


def test_infer_task_from_yolo_labels(tmp_path):
    (tmp_path / "images").mkdir()
    labels = tmp_path / "labels"
    labels.mkdir()
    (labels / "a.txt").write_text("0 0.5 0.5 0.2 0.2\n", encoding="utf-8")
    assert dt.infer_task(tmp_path, "yolo") == "detect"

    (labels / "a.txt").write_text("0 0.1 0.1 0.9 0.1 0.9 0.9\n", encoding="utf-8")
    assert dt.infer_task(tmp_path, "yolo") == "segment"

    # 8 个坐标可能是 OBB，也可能是 4 点多边形，无法可靠判断
    (labels / "a.txt").write_text("0 0 0 1 0 1 1 0 1\n", encoding="utf-8")
    assert dt.infer_task(tmp_path, "yolo") is None


def test_infer_task_from_split_images_dir(tmp_path):
    root = tmp_path / "ds"
    (root / "images" / "train").mkdir(parents=True)
    (root / "labels" / "train").mkdir(parents=True)
    (root / "labels" / "train" / "a.txt").write_text(
        "0 0.5 0.5 0.2 0.2\n", encoding="utf-8")
    assert dt._yolo_layout(root / "images" / "train") == (
        root / "images" / "train", root / "labels" / "train")
    assert dt.infer_task(root / "images" / "train") == "detect"


def test_load_yolo_labels_when_images_split_dir_is_root(tmp_path):
    root = tmp_path / "ds"
    img_dir = root / "images" / "train"
    img_dir.mkdir(parents=True)
    (root / "labels" / "train").mkdir(parents=True)
    _img(img_dir / "a.png")
    (root / "labels" / "train" / "a.txt").write_text(
        "0 0.5 0.5 0.2 0.2\n", encoding="utf-8")
    loaded = dt.load_yolo(img_dir, "detect", label_dir=root / "labels")
    assert loaded["samples"][0]["has_labels"] is True
    assert len(loaded["samples"][0]["shapes"]) == 1
    loaded2 = dt.load_yolo(img_dir, "detect")
    assert loaded2["samples"][0]["has_labels"] is True


def test_load_yolo_skips_bad_class_and_continues(tmp_path):
    root = tmp_path / "yolo"
    _img(root / "images" / "train" / "a.png")
    labels = root / "labels" / "train"
    labels.mkdir(parents=True)
    (labels / "a.txt").write_text(
        "inf 0.5 0.5 0.2 0.2\n0 0.5 0.5 0.2 0.2\n", encoding="utf-8")
    loaded = dt.load_yolo(root / "images", "detect", label_dir=root / "labels")
    assert len(loaded["samples"][0]["shapes"]) == 1
    assert any("跳过无效标签" in w for w in loaded["warnings"])


def test_load_labelme_skips_null_shape_and_continues(tmp_path):
    root = tmp_path / "lm"
    _img(root / "a.png")
    doc = {
        "version": "4.0.6", "imageWidth": 32, "imageHeight": 24,
        "shapes": [None, {"shape_type": "rectangle", "label": "a",
                          "points": [[1, 1], [5, 5]]}],
    }
    (root / "a.json").write_text(json.dumps(doc), encoding="utf-8")
    loaded = dt.load_labelme(root)
    assert len(loaded["samples"][0]["shapes"]) == 1
    assert any("无效 shape" in w for w in loaded["warnings"])
