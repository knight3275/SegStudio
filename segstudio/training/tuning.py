"""Read-only, evidence-based training recommendations; never launches training."""
from __future__ import annotations

import hashlib
import math
import os
import statistics
import subprocess
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from segstudio.datasets.signature import dataset_layout, dataset_signature, label_for
MAX_LABEL_SAMPLE = 3000
MAX_HASH_SAMPLE = 256
MAX_LABEL_BYTES = 4 * 1024 * 1024


def _sample(seq: list, limit: int) -> list:
    return list(seq) if len(seq) <= limit else [seq[i * len(seq) // limit] for i in range(limit)]


def _read_labels(path: Path, task: str, nc: int) -> tuple[list, list[str], set[str]]:
    if not path.is_file():
        return [], [], set()
    try:
        if path.stat().st_size > MAX_LABEL_BYTES:
            return [], ["标注文件过大，未分析"], set()
        lines = path.read_text(encoding="utf-8-sig").splitlines()
    except (OSError, UnicodeError) as exc:
        return [], [f"无法读取标注: {exc}"], set()
    boxes, errors, formats = [], [], set()
    for line_no, line in enumerate(lines, 1):
        if not line.strip():
            continue
        try:
            values = [float(v) for v in line.split()]
            if not all(math.isfinite(v) for v in values):
                raise ValueError("含非有限数值")
            cls, *coords = values
            if cls != int(cls) or not 0 <= cls < nc:
                raise ValueError("类别 ID 无效")
            if any(v < 0 or v > 1 for v in coords):
                raise ValueError("坐标须在 0~1 内")
            if len(coords) == 4 and task == "detect":
                _, _, width, height = coords
                if width <= 0 or height <= 0:
                    raise ValueError("框宽高必须大于 0")
                formats.add("box")
            else:
                if len(coords) < 6 or len(coords) % 2 or (task == "obb" and len(coords) != 8):
                    raise ValueError("图形点数或任务格式不匹配")
                points = np.array(coords, dtype=np.float32).reshape(-1, 2)
                if abs(cv2.contourArea(points)) <= 1e-10:
                    raise ValueError("图形面积必须大于 0")
                if task == "obb" and not cv2.isContourConvex(points):
                    raise ValueError("旋转框须为凸四边形")
                width, height = np.ptp(points, axis=0)
                formats.add("polygon")
            boxes.append((int(cls), float(width), float(height)))
        except (ValueError, OverflowError) as exc:
            errors.append(f"第 {line_no} 行: {exc}")
    return boxes, errors, formats


def _scan_split(paths: list[Path], task: str, nc: int) -> dict:
    counts, short_sides, aspects, dimensions = Counter(), [], [], []
    issues, formats = [], set()
    missing = empty = invalid = unreadable = labeled = 0
    sampled = _sample(paths, MAX_LABEL_SAMPLE)
    for image in sampled:
        try:
            with Image.open(image) as im:
                # EXIF orientation changes the dimensions used during training.
                width, height = im.size
                if im.getexif().get(274) in {6, 8}:
                    width, height = height, width
            with Image.open(image) as im:
                im.verify()
            if min(width, height) <= 0:
                raise ValueError("图片尺寸无效")
        except (OSError, ValueError, SyntaxError, RuntimeError, Image.DecompressionBombError) as exc:
            unreadable += 1
            if len(issues) < 8:
                issues.append(f"{image.name}: 无法读取图片 ({exc})")
            continue
        aspects.append(width / height)
        dimensions.append(max(width, height))
        label = label_for(image)
        boxes, errors, kinds = _read_labels(label, task, nc)
        formats.update(kinds)
        invalid += bool(errors)
        if errors and len(issues) < 8:
            issues.append(f"{label.name}: {errors[0]}")
        missing += not label.is_file()
        empty += label.is_file() and not boxes and not errors
        labeled += bool(boxes)
        for cls, bw, bh in boxes:
            counts[cls] += 1
            short_sides.append(min(bw * width, bh * height) * 640 / max(width, height))
    return {
        "sampled": len(sampled), "counts": counts, "short_sides": short_sides,
        "aspects": aspects, "dimensions": dimensions, "labeled": labeled,
        "missing": missing, "empty": empty, "invalid": invalid, "unreadable": unreadable,
        "issues": issues, "formats": formats,
    }


def _leakage(splits: dict[str, list[Path]]) -> dict:
    overlap = len({p.resolve() for p in splits["train"]} & {p.resolve() for p in splits["val"]})
    digests = {}
    sampled = {}
    for split, paths in splits.items():
        sampled[split] = _sample(sorted(set(paths)), MAX_HASH_SAMPLE)
        hashes = set()
        for path in sampled[split]:
            try:
                digest = hashlib.sha256()
                with path.open("rb") as stream:
                    for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                        digest.update(chunk)
                hashes.add(digest.digest())
            except OSError:
                continue
        digests[split] = hashes
    return {"shared_paths": overlap, "identical_content": len(digests["train"] & digests["val"]),
            "hashed_images": {key: len(value) for key, value in sampled.items()}}


def _hardware(device: str) -> dict:
    if device.lower() == "cpu":
        return {"mode": "cpu", "batch": 4, "note": "CPU 使用保守 batch=4；可按实际内存下调"}
    # Multi-GPU training requires a positive batch divisible by the GPU count.
    indices = device.split(",")
    if len(indices) > 1 and all(index.strip().isdigit() for index in indices):
        count = len(indices)
        return {"mode": "multi_cuda", "batch": count, "minimum_batch": count,
                "note": f"选择 {count} 个 GPU，保守使用 batch={count}（每卡 1 张）；按实测显存手动调整"}
    try:
        import torch
        if torch.version.cuda is None or not torch.cuda.is_available():
            return {"mode": "cpu", "batch": 4, "note": "当前 PyTorch 无可用 CUDA，按 CPU 使用保守 batch=4"}
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=index,name,memory.free,memory.total", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=3, check=True,
            creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
        )
        gpus = []
        for line in result.stdout.splitlines():
            index, name, free, total = [part.strip() for part in line.split(",")]
            gpus.append({"index": int(index), "name": name, "free_mb": int(free), "total_mb": int(total)})
        selected = [int(device)] if device.isdigit() else ([gpus[0]["index"]] if not device and gpus else [])
        if len(selected) == 1 and any(gpu["index"] == selected[0] for gpu in gpus):
            return {"mode": "cuda", "gpus": gpus, "batch": -1,
                    "note": "单 GPU 使用 batch=-1，由训练时按实际模型和分辨率测量显存后确定批量"}
    except (OSError, subprocess.SubprocessError, ValueError):
        pass
    return {"mode": "unknown", "batch": 4,
            "note": "未确认单 GPU（或使用多 GPU），采用保守 batch=4；不代表显存容量保证"}


def _recommend(stats: dict, hardware: dict, model: str) -> tuple[dict, list[str]]:
    n = stats["train_images"]
    small = n < 150
    imgsz = 640
    p10 = stats["object_short_p10_at640"]
    if p10 and p10 < 12:
        target = min(1280, max(640, int(math.ceil(640 * min(2.0, 12 / p10) / 32) * 32)))
        imgsz = min(target, max(640, int(math.ceil(stats["median_max_dim"] / 32) * 32)))
    fine_tune = Path(model.replace("\\", "/")).name.lower() in {"best.pt", "last.pt"}
    lr = 0.0001 if fine_tune else (0.0002 if small else (0.0005 if n < 2000 else 0.001))
    rect = stats["image_aspect"] >= 1.25 or stats["image_aspect"] <= 0.8
    params = {
        "epochs": 100 if small or n >= 2000 else 150, "imgsz": imgsz,
        "batch": max(hardware.get("minimum_batch", 1), min(hardware["batch"], n)) if hardware["batch"] != -1 else -1,
        "patience": 30 if small else 50, "rect": rect,
        "optimizer": "AdamW", "lr0": lr, "lrf": 0.01, "cos_lr": True,
        "momentum": 0.937, "weight_decay": 0.0005, "warmup_epochs": 3,
        "warmup_momentum": 0.8, "warmup_bias_lr": 0.0, "seed": 0, "deterministic": True,
        "box": 7.5, "cls": 0.5, "dfl": 1.5, "cls_pw": 0.0,
        "degrees": 0.0, "translate": 0.05 if small else 0.1, "scale": 0.15 if small else 0.5,
        "shear": 0.0, "perspective": 0.0, "fliplr": 0.5, "flipud": 0.0,
        "hsv_h": 0.01 if small else 0.015, "hsv_s": 0.2 if small else 0.7,
        "hsv_v": 0.15 if small else 0.4, "mosaic": 0.0 if rect or small else 1.0,
        "mixup": 0.0, "cutmix": 0.0, "copy_paste": 0.0, "close_mosaic": 10,
    }
    notes = [f"仅用训练集统计：{n} 张；AdamW lr0={lr:g}，warmup_bias_lr=0，避免小样本大步更新",
             f"训练轮数是预算（{params['epochs']} 轮），由验证集 mAP50-95 和 patience 判断收敛",
             hardware["note"],
             "小样本使用弱增强，默认不开 MixUp / Copy-Paste；翻转是否符合业务仍需人工判断" if small
             else "增强采用保守基线；方向、颜色是否允许改变需要结合业务判断",
             "不自动启用固定 P/R 达标停训，避免定位质量尚在改善时提前结束"]
    if rect:
        notes.append("宽高比偏离正方形，开启 rect；同步关闭会被 rect 禁用的 Mosaic/MixUp/CutMix")
    if p10:
        notes.append(f"目标短边 P10 在 imgsz=640 时约 {p10:.1f}px，建议 imgsz={imgsz}（12px 为启发式目标）")
    if stats["imbalance"] >= 5:
        notes.append(f"训练类别计数相差 {stats['imbalance']:.1f} 倍；优先补充少数类，不凭频数自动修改损失权重")
    return params, notes


def analyze_dataset(data_yaml: Path, task: str = "detect", *, model: str = "", device: str = "",
                    history_dir: str = "", resume: bool = False, extra: dict | None = None) -> dict:
    if task not in {"detect", "segment", "obb"}:
        raise ValueError("一键优化仅支持 detect / segment / obb")
    stem = Path(model).stem.lower()
    for suffix, model_task in (("-seg", "segment"), ("-obb", "obb"), ("-pose", "pose"), ("-cls", "classify")):
        if stem.endswith(suffix) and task != model_task:
            raise ValueError(f"模型名称显示任务为 {model_task}，与当前项目任务 {task} 不一致")
    if resume:
        raise ValueError("断点续训会恢复 checkpoint 参数；请关闭断点续训后再优化新训练参数")
    if not isinstance(extra, (dict, type(None))):
        raise ValueError("高级参数必须是 JSON 对象")
    context_keys = {"data", "model", "task", "device", "resume", "fraction", "classes", "single_cls", "split", "project",
                    "tile", "val", "save_dir", "pretrained", "freeze"}
    overridden = sorted(context_keys & (extra or {}).keys())
    if overridden:
        raise ValueError("请先将影响分析上下文的高级参数移到页面或移除: " + ", ".join(overridden))
    path = Path(data_yaml).expanduser().resolve()
    _, names, splits = dataset_layout(path)
    signature = dataset_signature(path, splits)
    train = _scan_split(splits["train"], task, len(names))
    val = _scan_split(splits["val"], task, len(names))
    leakage = _leakage(splits)
    counts = train["counts"]
    instances = sum(counts.values())
    short = sorted(train["short_sides"])
    positive = list(counts.values())
    stats = {
        "train_images": len(splits["train"]), "val_images": len(splits["val"]), "num_classes": len(names),
        "sampled_images": train["sampled"], "labeled_images_sampled": train["labeled"],
        "instances_est": round(instances * len(splits["train"]) / train["sampled"]),
        "avg_objects": instances / train["sampled"],
        "object_short_p10_at640": short[int((len(short) - 1) * 0.1)] if short else 0,
        "small_ratio": sum(side < 12 for side in short) / len(short) if short else 0,
        "imbalance": max(positive) / min(positive) if positive else 0,
        "image_aspect": statistics.median(train["aspects"]) if train["aspects"] else 1,
        "median_max_dim": statistics.median(train["dimensions"]) if train["dimensions"] else 640,
        "classes": [{"id": i, "name": name, "train": counts[i], "val": val["counts"][i]} for i, name in enumerate(names)],
        "missing_classes": [name for i, name in enumerate(names) if not counts[i]],
        "validation": {key: val[key] for key in ("sampled", "labeled", "missing", "empty", "invalid", "unreadable")},
        "quality": {key: train[key] for key in ("missing", "empty", "invalid", "unreadable")},
        "leakage": leakage,
    }
    issues = []
    if not instances:
        issues.append("训练集抽样未发现有效目标，无法推荐；请核对标注目录、任务格式和抽样范围")
    if not splits["val"] or not val["counts"]:
        issues.append("验证集为空或抽样没有有效目标，无法评估收敛")
    for label, scan in (("训练集", train), ("验证集", val)):
        if scan["invalid"] or scan["unreadable"]:
            issues.append(f"{label}有 {scan['invalid']} 个无效标注文件 / {scan['unreadable']} 张不可读图片")
            issues.extend(scan["issues"])
        if len(scan["formats"]) > 1:
            issues.append(f"{label}混用矩形与多边形标签，训练加载器可能丢弃分割信息，请统一格式")
    if leakage["shared_paths"] or leakage["identical_content"]:
        issues.append(f"训练/验证存在交叉：共享路径 {leakage['shared_paths']}，抽样相同内容 {leakage['identical_content']} 组")
    if signature != dataset_signature(path, dataset_layout(path)[2]):
        raise ValueError("分析过程中数据集发生变化，请重试")
    hardware = _hardware(device)
    params, notes = _recommend(stats, hardware, model)
    if stats["missing_classes"]:
        notes.append("训练抽样未覆盖类别: " + ", ".join(stats["missing_classes"]))
    absent_val = [name for i, name in enumerate(names) if counts[i] and not val["counts"][i]]
    if absent_val:
        notes.append("验证抽样未覆盖训练类别: " + ", ".join(absent_val))
    if train["missing"] or train["empty"]:
        notes.append(f"训练抽样缺失标签 {train['missing']} 张、空标签 {train['empty']} 张，均按背景图处理，请核对是否有漏标")
    notes.append(f"标签每个 split 最多抽样 {MAX_LABEL_SAMPLE} 张；重复内容每个 split 最多检查 {MAX_HASH_SAMPLE} 张，未检查近似画面泄漏")
    if len(splits["val"]) < 20:
        notes.append("验证样本少于 20 张，历史高分不足以证明泛化；建议独立采集验证/测试集")
    from segstudio.training.history import analyze_history, refine_recommendation
    history = analyze_history(history_dir, path, task, model, signature)
    params, history_notes = refine_recommendation(params, history)
    notes.extend(history_notes)
    return {"ok": True, "applicable": not issues, "stats": stats, "params": params if not issues else {},
            "extra": {}, "early_stop": {"enabled": False}, "notes": notes, "issues": issues,
            "hardware": hardware, "history": history, "signature": signature,
            "method": "数据统计 + 保守规则 + 兼容历史反馈；未运行超参数搜索"}
