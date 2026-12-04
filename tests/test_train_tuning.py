from pathlib import Path
from types import SimpleNamespace
import json
import shutil

import cv2
import numpy as np
import pytest
from ultralytics.utils import YAML

import segstudio.training.tuning as tuning
from segstudio.training.history import make_context_recorder, model_stamp, refine_recommendation

def make_dataset(tmp_path: Path, n_train=20, n_val=4, w=160, h=80,
                 labels=("0 0.5 0.5 0.2 0.3\n",)) -> Path:
    root = tmp_path / "ds"
    for split, n in (("train", n_train), ("val", n_val)):
        for folder in ("images", "labels"):
            (root / folder / split).mkdir(parents=True, exist_ok=True)
        for i in range(n):
            image = np.full((h, w, 3), i % 256, np.uint8)
            image[0, 0] = [i // 256, split == "val", i % 256]
            cv2.imwrite(str(root / "images" / split / f"{i}.png"), image)
            (root / "labels" / split / f"{i}.txt").write_text("".join(labels), encoding="utf-8")
    path = root / "data.yaml"
    path.write_text("train: images/train\nval: images/val\nnames: [cloth]\n", encoding="utf-8")
    return path


@pytest.fixture(autouse=True)
def cpu_hardware(monkeypatch):
    monkeypatch.setattr(tuning, "_hardware", lambda device: {"mode": "cpu", "batch": 4, "note": "CPU"})


def test_train_only_statistics_and_small_data(tmp_path):
    result = tuning.analyze_dataset(make_dataset(tmp_path, w=163, h=81))
    stats, params = result["stats"], result["params"]
    assert result["applicable"]
    assert (stats["train_images"], stats["val_images"], stats["instances_est"]) == (20, 4, 20)
    assert stats["image_aspect"] == pytest.approx(163 / 81)
    assert (params["epochs"], params["batch"], params["lr0"], params["scale"]) == (100, 4, .0002, .15)
    assert params["warmup_bias_lr"] == 0
    assert params["rect"] and params["cos_lr"]
    assert params["mosaic"] == params["mixup"] == params["cutmix"] == 0
    assert not result["early_stop"]["enabled"]


def test_validation_does_not_change_class_balance(tmp_path):
    path = make_dataset(tmp_path, n_train=1, n_val=1)
    path.write_text("train: images/train\nval: images/val\nnames: [cloth, tag]\n", encoding="utf-8")
    (path.parent / "labels/val/0.txt").write_text("1 0.5 0.5 0.2 0.2\n" * 25, encoding="utf-8")
    result = tuning.analyze_dataset(path)
    assert result["stats"]["instances_est"] == 1
    assert result["stats"]["classes"][1] == {"id": 1, "name": "tag", "train": 0, "val": 25}
    assert result["stats"]["missing_classes"] == ["tag"]
    assert result["params"]["cls_pw"] == 0


@pytest.mark.parametrize("label", [
    "0 0.5 0.5 0 0.2", "0 0.5 nan 0.2 0.2", "0.5 0.5 0.5 0.2 0.2",
    "1 0.5 0.5 0.2 0.2", "0 1.1 0.5 0.2 0.2", "0 0 0 0.5 0.5 1 1",
    "0 0.5 inf 0.2 0.2", "0 0.5", "not a label",
])
def test_invalid_labels_block_application(tmp_path, label):
    result = tuning.analyze_dataset(make_dataset(tmp_path, n_train=1, labels=(label,)))
    assert not result["applicable"] and not result["params"] and result["issues"]


@pytest.mark.parametrize("task,label", [
    ("segment", "0 0.1 0.1 0.8 0.1 0.8 0.8"),
    ("obb", "0 0.1 0.1 0.8 0.1 0.8 0.8 0.1 0.8"),
])
def test_polygon_tasks(tmp_path, task, label):
    assert tuning.analyze_dataset(make_dataset(tmp_path, labels=(label,)), task)["applicable"]


def test_segment_rejects_detection_boxes(tmp_path):
    assert not tuning.analyze_dataset(make_dataset(tmp_path), "segment")["applicable"]


@pytest.mark.parametrize("change", ["leakage", "unreadable", "no_labels", "no_val"])
def test_dataset_quality_blocks(tmp_path, change):
    path = make_dataset(tmp_path)
    if change == "leakage":
        shutil.copyfile(path.parent / "images/train/0.png", path.parent / "images/val/0.png")
    elif change == "unreadable":
        (path.parent / "images/train/0.png").write_bytes(b"broken")
    elif change == "no_labels":
        for label in (path.parent / "labels/train").glob("*.txt"):
            label.unlink()
    else:
        for image in (path.parent / "images/val").glob("*.png"):
            image.unlink()
    assert not tuning.analyze_dataset(path)["applicable"]


def test_missing_and_empty_background_labels(tmp_path):
    path = make_dataset(tmp_path)
    (path.parent / "labels/train/0.txt").unlink()
    (path.parent / "labels/train/1.txt").write_text("", encoding="utf-8")
    result = tuning.analyze_dataset(path)
    assert result["applicable"]
    assert result["stats"]["quality"]["missing"] == result["stats"]["quality"]["empty"] == 1


def test_relative_yaml_path_follows_training_cwd(tmp_path, monkeypatch):
    path = make_dataset(tmp_path)
    data = YAML.load(path)
    data["path"] = "."
    YAML.save(path, data)
    monkeypatch.chdir(tmp_path)
    with pytest.raises(ValueError, match="train 路径不存在"):
        tuning.analyze_dataset(path)
    monkeypatch.chdir(path.parent)
    assert tuning.analyze_dataset(path)["applicable"]


def test_manifest_and_no_sidecar_fallback(tmp_path):
    path = make_dataset(tmp_path)
    (path.parent / "train.txt").write_text("./images/train/0.png\n" + str(path.parent / "images/train/1.png"))
    data = YAML.load(path)
    data["train"] = "train.txt"
    YAML.save(path, data)
    assert tuning.analyze_dataset(path)["stats"]["train_images"] == 2
    for i in range(2):
        shutil.move(str(path.parent / f"labels/train/{i}.txt"), str(path.parent / f"images/train/{i}.txt"))
    assert not tuning.analyze_dataset(path)["applicable"]


@pytest.mark.parametrize("names", [{1: "bad"}, {0.5: "bad"}, {"x": "bad"}, []])
def test_invalid_class_map(tmp_path, names):
    path = make_dataset(tmp_path)
    data = YAML.load(path)
    data["names"] = names
    YAML.save(path, data)
    with pytest.raises(ValueError):
        tuning.analyze_dataset(path)


@pytest.mark.parametrize("extra", [[], {"fraction": .5}, {"classes": [0]}, {"data": "other"}, {"resume": True}])
def test_extra_overrides_rejected(tmp_path, extra):
    with pytest.raises(ValueError, match="高级参数"):
        tuning.analyze_dataset(make_dataset(tmp_path), extra=extra)


def test_resume_rejected(tmp_path):
    with pytest.raises(ValueError, match="断点续训"):
        tuning.analyze_dataset(make_dataset(tmp_path), resume=True)


def test_tiny_targets_use_source_pixels(tmp_path):
    path = make_dataset(tmp_path, n_train=1, n_val=1, w=1920, h=1080, labels=("0 0.5 0.5 0.01 0.01",))
    result = tuning.analyze_dataset(path)
    assert result["params"]["imgsz"] == 1280
    assert result["stats"]["object_short_p10_at640"] == pytest.approx(3.6)


def test_dataset_changes_during_scan_rejected(tmp_path, monkeypatch):
    path = make_dataset(tmp_path)
    original = tuning._scan_split
    def changing(*args):
        result = original(*args)
        (path.parent / "labels/train/0.txt").write_text("0 0.5 0.5 0.3 0.3", encoding="utf-8")
        return result
    monkeypatch.setattr(tuning, "_scan_split", changing)
    with pytest.raises(ValueError, match="数据集发生变化"):
        tuning.analyze_dataset(path)


def write_run(root, path, signature=None, task="detect", model="yolo26s.pt", scores=None, complete=True):
    root.mkdir(parents=True, exist_ok=True)
    args = {"data": str(path), "task": task, "model": model, "optimizer": "AdamW",
            "lr0": .0001, "scale": .12, "translate": .04}
    YAML.save(root / "args.yaml", args)
    scores = scores or [.5 + i * .03 for i in range(12)]
    metric = "metrics/mAP50-95(M)" if task == "segment" else "metrics/mAP50-95(B)"
    (root / "results.csv").write_text("epoch," + metric + "\n" + "\n".join(
        f"{i + 1},{score}" for i, score in enumerate(scores)), encoding="utf-8")
    if signature is not None:
        (root / "tuning_context.json").write_text(json.dumps({
            "signature": signature, "complete": complete, "model": model, "model_stamp": model_stamp(model)}), encoding="utf-8")
    return root


def test_history_unverified_diagnoses_without_reuse(tmp_path):
    path = make_dataset(tmp_path)
    root = tmp_path / "runs"
    write_run(root / "legacy", path, scores=[.8] * 3 + [.2] * 12)
    result = tuning.analyze_dataset(path, model="yolo26s.pt", history_dir=str(root))
    assert result["history"]["runs"][0]["early_drop"]
    assert result["params"]["lr0"] == .0002
    assert "reused_run" not in result["history"]


def test_verified_good_history_reused_and_incompatible_ignored(tmp_path):
    path = make_dataset(tmp_path)
    signature = tuning.analyze_dataset(path)["signature"]
    root = tmp_path / "runs"
    write_run(root / "good", path, signature)
    write_run(root / "changed", path, "old")
    write_run(root / "wrongmodel", path, signature, model="yolo26n.pt")
    write_run(root / "wrongdata", path.parent / "other.yaml", signature)
    result = tuning.analyze_dataset(path, model="yolo26s.pt", history_dir=str(root))
    assert len(result["history"]["runs"]) == 1
    assert result["params"]["lr0"] == .0001 and result["params"]["scale"] == .12
    assert result["history"]["reused_run"].endswith("good")


def test_verified_collapse_reduces_lr_and_incomplete_cannot(tmp_path):
    path = make_dataset(tmp_path)
    sig = tuning.analyze_dataset(path)["signature"]
    root = tmp_path / "runs"
    run = write_run(root / "bad", path, sig, scores=[.8] * 3 + [.2] * 12)
    assert tuning.analyze_dataset(path, model="yolo26s.pt", history_dir=str(root))["params"]["lr0"] == .00005
    write_run(run, path, sig, complete=False)
    assert tuning.analyze_dataset(path, model="yolo26s.pt", history_dir=str(root))["params"]["lr0"] == .0002


def test_segment_history_uses_mask_metric_and_corrupt_ignored(tmp_path):
    path = make_dataset(tmp_path, labels=("0 0.1 0.1 0.8 0.1 0.8 0.8",))
    root = tmp_path / "runs"
    write_run(root / "seg", path, task="segment")
    run = write_run(root / "broken", path, task="segment")
    (run / "results.csv").write_text("epoch,metrics/mAP50-95(M)\n1,nan", encoding="utf-8")
    result = tuning.analyze_dataset(path, task="segment", model="yolo26s.pt", history_dir=str(root))
    assert len(result["history"]["runs"]) == result["history"]["skipped"] == 1
    assert result["history"]["metric"].endswith("(M)")


def test_context_completion_and_data_mutation(tmp_path):
    path = make_dataset(tmp_path)
    save_dir = tmp_path / "run"
    save_dir.mkdir()
    callback = make_context_recorder(str(path), "yolo26s.pt", "detect")
    trainer = SimpleNamespace(save_dir=save_dir)
    target = save_dir / "tuning_context.json"
    callback(trainer)
    assert not json.loads(target.read_text())["complete"]
    callback(trainer, complete=True)
    assert json.loads(target.read_text())["complete"]
    (path.parent / "labels/train/0.txt").write_text("", encoding="utf-8")
    callback(trainer, complete=True)
    assert not json.loads(target.read_text())["complete"]


def test_history_does_not_inherit_invalid_numeric_parameters():
    params = {"lr0": .0002, "scale": .15}
    run = {"run": "good", "verified": True, "epochs": 20, "best_epoch": 20,
           "best_map5095": .9, "last_map5095": .9, "baseline_map5095": .5,
           "late_drop": False, "early_drop": False,
           "params": {"optimizer": "AdamW", "lr0": float("nan"), "scale": 10}}
    result, _ = refine_recommendation(params, {"runs": [run]})
    assert result == params

# Capture the real hardware probe before the autouse fixture replaces it.
_PROBE_HARDWARE = tuning._hardware


def test_cpu_probe_does_not_execute_nvidia_smi(monkeypatch):
    def unexpected(*args, **kwargs):
        raise AssertionError("CPU must not invoke nvidia-smi")
    monkeypatch.setattr(tuning.subprocess, "run", unexpected)
    assert _PROBE_HARDWARE("cpu")["batch"] == 4


def test_single_gpu_probe_and_cpu_only_pytorch(monkeypatch):
    import torch
    monkeypatch.setattr(torch.version, "cuda", "12.8")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(tuning.subprocess, "run", lambda *a, **k: SimpleNamespace(
        stdout="0, GPU, 4096, 8192\n"))
    assert _PROBE_HARDWARE("0")["batch"] == -1
    monkeypatch.setattr(torch.version, "cuda", None)
    assert _PROBE_HARDWARE("0")["mode"] == "cpu"


def test_multiple_gpus_batch_is_divisible(tmp_path, monkeypatch):
    monkeypatch.setattr(tuning, "_hardware", _PROBE_HARDWARE)
    result = tuning.analyze_dataset(make_dataset(tmp_path), device="0,1,2")
    assert result["params"]["batch"] == 3


def test_model_task_mismatch(tmp_path):
    with pytest.raises(ValueError, match="任务"):
        tuning.analyze_dataset(make_dataset(tmp_path), model="yolo26s-seg.pt")


def test_relative_history_project_uses_training_runs_root(tmp_path, monkeypatch):
    import ultralytics.utils
    monkeypatch.setattr(ultralytics.utils, "SETTINGS", {"runs_dir": str(tmp_path / "output")})
    path = make_dataset(tmp_path)
    write_run(tmp_path / "output/detect/runs/studio/good", path)
    result = tuning.analyze_dataset(path, model="yolo26s.pt", history_dir="runs/studio")
    assert len(result["history"]["runs"]) == 1


def test_source_weight_change_excludes_verified_history(tmp_path):
    path = make_dataset(tmp_path)
    weight = tmp_path / "source.pt"
    weight.write_bytes(b"old weights")
    sig = tuning.analyze_dataset(path)["signature"]
    root = tmp_path / "runs"
    write_run(root / "good", path, sig, model=str(weight))
    weight.write_bytes(b"different source weights")
    result = tuning.analyze_dataset(path, model=str(weight), history_dir=str(root))
    assert not result["history"]["runs"]
    assert result["history"]["skipped"] == 1


def test_legacy_official_name_in_other_directory_is_diagnostic_only(tmp_path):
    path = make_dataset(tmp_path)
    root = tmp_path / "runs"
    write_run(root / "legacy", path, model=str(tmp_path / "old_cache/yolo26s.pt"))
    result = tuning.analyze_dataset(path, model="yolo26s.pt", history_dir=str(root))
    assert len(result["history"]["runs"]) == 1
    assert not result["history"]["runs"][0]["verified"]
    assert result["params"]["lr0"] == .0002


def test_context_write_failure_is_nonfatal(tmp_path, capsys):
    path = make_dataset(tmp_path)
    callback = make_context_recorder(str(path), "yolo26s.pt", "detect")
    callback(SimpleNamespace(save_dir=tmp_path / "missing_parent/missing_run"))
    assert "跳过" in capsys.readouterr().out


def test_extremely_small_finite_target_does_not_overflow(tmp_path):
    path = make_dataset(tmp_path, labels=("0 0.5 0.5 1e-320 1e-320",))
    result = tuning.analyze_dataset(path)
    assert result["applicable"] and result["params"]["imgsz"] == 640


def test_corrupt_history_hyperparameters_cannot_break_json_response(tmp_path):
    path = make_dataset(tmp_path)
    root = tmp_path / "runs"
    run = write_run(root / "nonfinite", path)
    args = YAML.load(run / "args.yaml")
    args.update(lr0=float("nan"), scale=float("inf"))
    YAML.save(run / "args.yaml", args)
    result = tuning.analyze_dataset(path, model="yolo26s.pt", history_dir=str(root))
    json.dumps(result, allow_nan=False)
    assert "lr0" not in result["history"]["runs"][0]["params"]
