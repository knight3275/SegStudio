import json

import cv2
import numpy as np
import pytest

import segstudio.annotations.io as aio


def _img(path, w=32, h=24):
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), np.zeros((h, w, 3), np.uint8))


def test_shape_converters():
    rect = {"type": "rect", "label": "a", "points": [[4, 4], [20, 20]]}
    poly = {"type": "polygon", "label": "a", "points": [[4, 4], [20, 4], [20, 20]]}
    assert len(aio.shape_to_yolo_line(rect, 32, 24, "detect", ["a"]).split()) == 5
    assert len(aio.shape_to_yolo_line(poly, 32, 24, "detect", ["a"]).split()) == 5
    assert len(aio.shape_to_yolo_line(rect, 32, 24, "segment", ["a"]).split()) == 9
    assert len(aio.shape_to_yolo_line(rect, 32, 24, "obb", ["a"]).split()) == 9
    assert aio.shape_to_yolo_line(rect, 32, 24, "detect", ["b"]) is None


def test_roundtrip_yolo(tmp_path):
    img_dir = tmp_path / "images"
    lbl_dir = tmp_path / "labels"
    _img(img_dir / "a.png")
    shapes = [{"type": "rect", "label": "a", "points": [[4, 4], [20, 20]]}]
    aio.write_annotation(img_dir, lbl_dir, "yolo", "detect", ["a"], "a.png", shapes, 32, 24)
    doc = aio.read_annotation(img_dir, lbl_dir, "yolo", "detect", ["a"], "a.png")
    assert doc["width"] == 32 and doc["height"] == 24
    assert len(doc["shapes"]) == 1 and doc["shapes"][0]["type"] == "rect"


def test_roundtrip_labelme(tmp_path):
    img_dir = tmp_path / "images"
    _img(img_dir / "a.png")
    shapes = [
        {"type": "rect", "label": "a", "points": [[4, 4], [20, 20]]},
        {"type": "polygon", "label": "a", "points": [[4, 4], [20, 4], [20, 20]]},
    ]
    aio.write_annotation(img_dir, None, "labelme", "segment", ["a"], "a.png", shapes, 32, 24)
    doc = json.loads((img_dir / "a.json").read_text(encoding="utf-8"))
    assert [s["shape_type"] for s in doc["shapes"]] == ["rectangle", "polygon"]
    back = aio.read_annotation(img_dir, None, "labelme", "segment", ["a"], "a.png")
    assert [s["type"] for s in back["shapes"]] == ["rect", "polygon"]


@pytest.mark.parametrize("shapes", [
    [{"type": "rect", "label": "a", "points": [[10, 10], [30, 10]]}],
    [{"type": "rect", "label": "a", "points": [[10, 10]]}],
    [{"type": "polygon", "label": "a", "points": [[1, 1], [5, 1]]}],
    [{"type": "polygon", "label": "a", "points": [[1, 1], [2, 2], [3, 3]]}],
])
def test_invalid_shapes_do_not_overwrite(tmp_path, shapes):
    img_dir = tmp_path / "images"
    lbl_dir = tmp_path / "labels"
    _img(img_dir / "a.png")
    good = [{"type": "rect", "label": "a", "points": [[1, 1], [10, 10]]}]
    aio.write_annotation(img_dir, lbl_dir, "yolo", "detect", ["a"], "a.png", good, 32, 24)
    before = (lbl_dir / "a.txt").read_text(encoding="utf-8")
    with pytest.raises(ValueError):
        aio.write_annotation(img_dir, lbl_dir, "yolo", "detect", ["a"], "a.png",
                             shapes, 32, 24)
    assert (lbl_dir / "a.txt").read_text(encoding="utf-8") == before


def test_empty_shapes_allows_clear(tmp_path):
    img_dir = tmp_path / "images"
    lbl_dir = tmp_path / "labels"
    _img(img_dir / "a.png")
    aio.write_annotation(img_dir, lbl_dir, "yolo", "detect", ["a"], "a.png",
                         [{"type": "rect", "label": "a", "points": [[1, 1], [10, 10]]}],
                         32, 24)
    aio.write_annotation(img_dir, lbl_dir, "yolo", "detect", ["a"], "a.png", [], 32, 24)
    assert (lbl_dir / "a.txt").read_text(encoding="utf-8") == ""


def test_unknown_label_and_zero_size_rejected(tmp_path):
    img_dir = tmp_path / "images"
    lbl_dir = tmp_path / "labels"
    _img(img_dir / "a.png")
    with pytest.raises(ValueError):
        aio.write_annotation(img_dir, lbl_dir, "yolo", "detect", ["a"], "a.png",
                             [{"type": "rect", "label": "b", "points": [[1, 1], [5, 5]]}],
                             32, 24)
    with pytest.raises(ValueError):
        aio.write_annotation(img_dir, lbl_dir, "yolo", "detect", ["a"], "a.png",
                             [{"type": "rect", "label": "a", "points": [[1, 1], [5, 5]]}],
                             0, 24)


def test_yolo_label_path_layouts(tmp_path):
    from segstudio.annotations.io import label_path
    root = tmp_path / "ds"
    (root / "images" / "train").mkdir(parents=True)
    (root / "labels" / "train").mkdir(parents=True)
    expected = root / "labels" / "train" / "a.txt"
    assert label_path(root, root / "labels", "yolo",
                      "images/train/a.png") == expected
    assert label_path(root, None, "yolo", "images/train/a.png") == expected
    assert label_path(root / "images", None, "yolo", "train/a.png") == expected
    assert label_path(root / "images" / "train", None, "yolo", "a.png") == expected


def test_read_annotation_reports_bad_labelme_shape(tmp_path):
    img_dir = tmp_path / "images"
    lbl_dir = tmp_path / "labels"
    _img(img_dir / "a.png")
    lbl_dir.mkdir(parents=True, exist_ok=True)
    (lbl_dir / "a.json").write_text(json.dumps({
        "version": "4.0.6", "imageWidth": 32, "imageHeight": 24,
        "shapes": [None],
    }), encoding="utf-8")
    with pytest.raises(ValueError, match="第 1 个 shape 无效"):
        aio.read_annotation(img_dir, lbl_dir, "labelme", "segment", ["a"], "a.png")


def test_read_annotation_reports_bad_yolo_class(tmp_path):
    img_dir = tmp_path / "images"
    lbl_dir = tmp_path / "labels"
    _img(img_dir / "a.png")
    lbl_dir.mkdir(parents=True, exist_ok=True)
    (lbl_dir / "a.txt").write_text("inf 0.5 0.5 0.2 0.2\n", encoding="utf-8")
    with pytest.raises(ValueError, match="第 1 行无效"):
        aio.read_annotation(img_dir, lbl_dir, "yolo", "detect", ["a"], "a.png")


def test_encode_yolo_annotation_strict_and_skip():
    shapes = [
        {"type": "rect", "label": "a", "points": [[0, 0], [10, 10]]},
        {"type": "rect", "label": "unknown", "points": [[0, 0], [10, 10]]},
    ]
    with pytest.raises(ValueError):
        aio.encode_yolo_annotation(shapes, 32, 24, "detect", ["a"])
    text = aio.encode_yolo_annotation(shapes, 32, 24, "detect", ["a"], strict=False)
    assert len(text.strip().splitlines()) == 1
    assert text.endswith("\n")


def test_encode_labelme_annotation_reviewed_flag():
    shapes = [{"type": "rect", "label": "a", "points": [[0, 0], [10, 10]]}]
    doc = json.loads(aio.encode_labelme_annotation(shapes, "x.png", 32, 24, reviewed=False))
    assert doc["imagePath"] == "x.png"
    assert (doc["imageWidth"], doc["imageHeight"]) == (32, 24)
    assert doc["flags"] == {}
    reviewed = json.loads(aio.encode_labelme_annotation(shapes, "x.png", 32, 24))
    assert reviewed["flags"] == {"reviewed": True}
