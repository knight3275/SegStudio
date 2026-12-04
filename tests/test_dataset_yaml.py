import cv2
import numpy as np
import pytest

import segstudio.datasets.tools as dt
from segstudio.annotations.parse import label_of
from segstudio.datasets.yaml import parse_names, read_names

def test_inline_dict_names_shared():
    data = {"names": {0: "cat", 1: "dog"}}
    assert parse_names(data, strict=True) == ["cat", "dog"]
    assert parse_names(data, strict=False) == ["cat", "dog"]


def test_tolerant_keeps_class_id_positions():
    # 缺失编号用占位名补齐，不能把后面的类名往前压
    assert parse_names({"names": {1: "dog"}}, strict=False) == ["class0", "dog"]
    assert parse_names({"names": {0: "cat", 2: "dog"}}, strict=False) == \
        ["cat", "class1", "dog"]
    assert parse_names({"names": ["cat", "", "dog"]}, strict=False) == \
        ["cat", "class1", "dog"]
    # 解析后的编号仍对应正确名称
    classes = parse_names({"names": {1: "dog"}}, strict=False)
    assert label_of(classes, 0) == "class0"
    assert label_of(classes, 1) == "dog"


def test_empty_names_mapping():
    assert parse_names({"names": {}}, strict=False) == []
    with pytest.raises(ValueError):
        parse_names({"names": {}}, strict=True)


def test_strict_rejects_non_contiguous_maps():
    for names in ({1: "dog"}, {0: "cat", 2: "dog"}, ["cat", "", "dog"], []):
        with pytest.raises(ValueError):
            parse_names({"names": names}, strict=True)


def test_invalid_nc_is_tolerated(tmp_path):
    for nc in (float("inf"), float("-inf"), float("nan"), "1e309", None):
        assert parse_names({"nc": nc}, strict=False) == []
        with pytest.raises(ValueError):
            parse_names({"nc": nc}, strict=True)

    path = tmp_path / "data.yaml"
    for text in ("nc: .inf\n", "nc: 1e309\n"):
        path.write_text(text, encoding="utf-8")
        assert read_names(path) == []
        with pytest.raises(ValueError):
            read_names(path, strict=True)


def test_load_yolo_preserves_gapped_class_ids(tmp_path):
    root = tmp_path / "ds"
    (root / "images" / "train").mkdir(parents=True)
    (root / "labels" / "train").mkdir(parents=True)
    cv2.imwrite(str(root / "images" / "train" / "a.png"),
                np.zeros((24, 32, 3), np.uint8))
    (root / "data.yaml").write_text("names: {1: dog}\n", encoding="utf-8")
    (root / "labels" / "train" / "a.txt").write_text(
        "1 0.500000 0.500000 0.200000 0.200000\n", encoding="utf-8")
    loaded = dt.load_yolo(root / "images", "detect", label_dir=root / "labels")
    assert loaded["samples"][0]["shapes"][0]["label"] == "dog"


def test_read_names_and_dataset_tools(tmp_path):
    root = tmp_path / "ds"
    root.mkdir()
    path = root / "data.yaml"
    path.write_text("names: {0: cat, 2: dog}\n", encoding="utf-8")
    assert read_names(path) == ["cat", "class1", "dog"]
    assert dt.read_classes(root) == ["cat", "class1", "dog"]
    with pytest.raises(ValueError):
        read_names(path, strict=True)
