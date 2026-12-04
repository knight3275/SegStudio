import pytest

from segstudio.annotations.parse import (label_of, labelme_to_shape, parse_yolo_line,                              yolo_to_shape, yolo_values_ok)


def test_label_of_falls_back_to_class_id():
    assert label_of(["a", "b"], 1) == "b"
    assert label_of(["a"], 3) == "class3"


def test_parse_yolo_line_valid_and_invalid():
    cls, vals = parse_yolo_line("0 0.5 0.5 0.2 0.3")
    assert cls == 0 and vals == [0.5, 0.5, 0.2, 0.3]
    for line in ("0 0.5 0.5", "x 0.5 0.5 0.2 0.3", "0 0.5 nan 0.2 0.3",
                 "0.9 0.5 0.5 0.2 0.3", "-0.5 0.5 0.5 0.2 0.3",
                 "inf 0.5 0.5 0.2 0.3", "1e309 0.5 0.5 0.2 0.3",
                 "0 0.5 0.5 0.2 0.2 0.1"):
        with pytest.raises(ValueError):
            parse_yolo_line(line)
    assert yolo_values_ok([0, 0, 0, 0])
    assert yolo_values_ok([0] * 6)
    assert not yolo_values_ok([0] * 5)
    assert not yolo_values_ok([0] * 8 + [0])


def test_yolo_to_shape_rect_polygon_obb():
    rect = yolo_to_shape(0, [0.5, 0.5, 0.2, 0.4], "detect", ["a"], 100, 50)
    assert rect["type"] == "rect" and rect["label"] == "a"
    assert rect["points"] == [[40.0, 15.0], [60.0, 35.0]]

    poly = yolo_to_shape(0, [0.1, 0.1, 0.9, 0.1, 0.9, 0.9], "segment", ["a"], 100, 100)
    assert poly["type"] == "polygon" and len(poly["points"]) == 3

    obb = yolo_to_shape(0, [0.1, 0.1, 0.9, 0.1, 0.9, 0.9, 0.1, 0.9], "obb", ["a"], 100, 100)
    assert obb["type"] == "obb"

    with pytest.raises(ValueError):
        yolo_to_shape(0, [0.5, 0.5, 0.2, 0.3, 0.1], "detect", ["a"], 100, 100)
    with pytest.raises(ValueError):
        yolo_to_shape(0, [0.5, 0.5, 0.2, 0.3], "detect", ["a"], 0, 100)


def test_labelme_to_shape():
    rect = labelme_to_shape({"shape_type": "rectangle", "label": "a",
                             "points": [[1, 2], [3, 4]]}, [])
    assert rect["type"] == "rect" and rect["label"] == "a"
    poly = labelme_to_shape({"shape_type": "polygon", "points": [[1, 2], [3, 4], [5, 6]]}, ["c"])
    assert poly["type"] == "polygon" and poly["label"] == "c"
    fallback = labelme_to_shape({"shape_type": "circle", "points": [[1, 2], [3, 4]]}, [])
    assert fallback["type"] == "polygon" and fallback["label"] == "object"
    for bad in (None, {"points": [[1, 2]]}, {"points": 1},
                {"points": [[1, 2], "bad"]}, {"points": [[1, 2], [float("nan"), 4]]}):
        with pytest.raises(ValueError):
            labelme_to_shape(bad, [])
