"""Example selection, isolated dataset snapshots and cancellable training."""
import hashlib
import json
import math
import shutil
import subprocess
import sys
import tempfile
import threading
from collections import Counter
from pathlib import Path

import cv2

import segstudio.annotations.io as annotation_io
import segstudio.datasets.tools as dataset_tools
from segstudio.projects.data import image_path, label_path, list_images, read_annotation


def collect_examples(proj, pending, stopped=lambda: False):
    """Only reviewed positive labels; reserve an independent validation subset."""
    samples, seen, errors = [], {}, []
    targets = duplicates = excluded = 0
    counts = Counter()
    for im in list_images(proj):
        if stopped():
            raise dataset_tools.Stopped()
        rel = im["rel"]
        if rel in pending:
            excluded += 1
            continue
        if not im["has_label"]:
            targets += 1
            continue
        if im.get("split") in ("val", "test"):
            excluded += 1
            continue
        try:
            if proj["format"] == "yolo":
                for line in label_path(proj, rel).read_text(encoding="utf-8").splitlines():
                    if not line.strip():
                        continue
                    values = [float(v) for v in line.split()]
                    if (not all(math.isfinite(v) for v in values) or not values[0].is_integer()
                            or not 0 <= values[0] < len(proj["classes"])
                            or not all(0 <= v <= 1 for v in values[1:])):
                        raise ValueError("YOLO 类别或归一化坐标无效")
                    if proj["task"] == "detect" and (len(values) != 5 or min(values[3:]) <= 0):
                        raise ValueError("检测框尺寸或坐标数量无效")
                    if proj["task"] == "obb" and len(values) != 9:
                        raise ValueError("旋转框必须有 4 个点")
                    if proj["task"] == "segment" and (len(values) < 7 or len(values) % 2 != 1):
                        raise ValueError("多边形坐标数量无效")
            ann = read_annotation(proj, rel)
            if not ann["shapes"]:
                if label_path(proj, rel).read_text(encoding="utf-8").strip() and proj["format"] == "yolo":
                    raise ValueError("存在无法读取的 YOLO 标注行")
                continue
            image = cv2.imread(str(image_path(proj, rel)))
            if image is None or (ann["width"], ann["height"]) != (image.shape[1], image.shape[0]):
                raise ValueError("图片无法读取或与标注记录尺寸不一致")
            lines = []
            for shape in ann["shapes"]:
                annotation_io.validate_shape(shape, proj["task"])
                line = annotation_io.shape_to_yolo_line(
                    shape, ann["width"], ann["height"], proj["task"], proj["classes"])
                if line is None:
                    raise ValueError("类别、坐标或图片尺寸无效")
                for point in shape["points"]:
                    if not all(math.isfinite(float(v)) for v in point):
                        raise ValueError("坐标不是有限数值")
                lines.append(line)
            if proj["format"] == "yolo":
                raw = label_path(proj, rel).read_text(encoding="utf-8").splitlines()
                if len([line for line in raw if line.strip()]) != len(lines):
                    raise ValueError("存在无法读取的 YOLO 标注行")
            with image_path(proj, rel).open("rb") as stream:
                digest = hashlib.file_digest(stream, "sha256").hexdigest()
            signature = tuple(sorted(lines))
            if digest in seen:
                if seen[digest] != signature:
                    raise ValueError("相同图片存在不一致的标注")
                duplicates += 1
                continue
            seen[digest] = signature
            labels = {sh["label"] for sh in ann["shapes"]}
            counts.update(labels)
            samples.append({"rel": rel, "ann": ann, "labels": labels, "digest": digest})
        except (ValueError, OSError, KeyError, TypeError, IndexError, OverflowError) as exc:
            errors.append(f"{rel}: {exc}")
    issues = list(errors)
    if len(samples) < 3:
        issues.append("至少需要 3 张内容不同、含有效目标的已标注示例（建议每类 5～20 张）")
    missing = [c for c in proj["classes"] if not counts[c]]
    if not proj["classes"]:
        issues.append("请先设置项目类别")
    elif missing:
        issues.append("以下类别尚无示例：" + "、".join(missing))
    remaining, validation = counts.copy(), []
    wanted = max(1, len(samples) // 5)
    for i in reversed(range(len(samples))):
        if len(validation) >= wanted:
            break
        if all(remaining[c] > 1 for c in samples[i]["labels"]):
            validation.append(i)
            remaining.subtract(samples[i]["labels"])
    if samples and not validation:
        issues.append("无法保留独立验证图片，请为仅出现一次的类别补充示例")
    notes = []
    if len(samples) < 10:
        notes.append("示例较少，先检查第一批结果；补标不同姿态、背景和尺寸后可再次学习")
    if duplicates:
        notes.append(f"已去除 {duplicates} 张内容完全相同的重复示例")
    if excluded:
        notes.append(f"已排除 {excluded} 张待审阅或原 val/test 划分图片")
    summary = {"examples": len(samples), "targets": targets,
               "train": len(samples) - len(validation), "val": len(validation),
               "class_images": dict(counts), "missing_classes": missing,
               "issues": issues, "notes": notes, "ready": not issues and targets > 0}
    if not targets:
        summary["issues"].append("没有剩余的无标注图片")
    return {"samples": samples, "validation": set(validation), "summary": summary}


def prepare_dataset(proj, plan, run_dir, stopped=lambda: False):
    root = run_dir / "dataset"
    for split in ("train", "val"):
        (root / "images" / split).mkdir(parents=True)
        (root / "labels" / split).mkdir(parents=True)
    manifest = []
    for i, sample in enumerate(plan["samples"]):
        if stopped():
            raise dataset_tools.Stopped()
        src = image_path(proj, sample["rel"])
        split = "val" if i in plan["validation"] else "train"
        name = f"{i:06d}{src.suffix.lower()}"
        dest = root / "images" / split / name
        shutil.copy2(src, dest)
        with dest.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != sample["digest"]:
                raise ValueError("示例图片已变化，请重新开始：" + sample["rel"])
        ann = sample["ann"]
        annotation_io.write_annotation(root / "images", root / "labels", "yolo", proj["task"],
                                       proj["classes"], f"{split}/{name}", ann["shapes"],
                                       ann["width"], ann["height"])
        manifest.append({"rel": sample["rel"], "split": split, "sha256": sample["digest"]})
    text = f"path: {json.dumps(str(root.resolve()))}\ntrain: images/train\nval: images/val\nnames:\n"
    text += "".join(f"  {i}: {json.dumps(c, ensure_ascii=False)}\n" for i, c in enumerate(proj["classes"]))
    data = root / "data.yaml"
    data.write_text(text, encoding="utf-8")
    (run_dir / "examples.json").write_text(json.dumps(
        {"project": proj["id"], "task": proj["task"], "classes": proj["classes"],
         "summary": plan["summary"], "samples": manifest}, ensure_ascii=False, indent=2), encoding="utf-8")
    return data


def learn_examples(proj, plan, opts, pkg, log, progress, stopped):
    runs = pkg / "runs" / "auto_examples"
    runs.mkdir(parents=True, exist_ok=True)
    run_dir = Path(tempfile.mkdtemp(prefix="examples-", dir=runs))
    data = prepare_dataset(proj, plan, run_dir, stopped)
    config = {"model": opts["model"], "task": proj["task"], "data": str(data),
              "run_dir": str(run_dir), "device": opts["device"],
              "imgsz": opts["imgsz"], "epochs": opts.get("epochs", 40),
              "batch": min(4, plan["summary"]["train"])}
    config_path = run_dir / "learning.json"
    config_path.write_text(json.dumps(config), encoding="utf-8")
    progress(0, config["epochs"])
    if stopped():
        raise dataset_tools.Stopped()
    log(f"示例 {len(plan['samples'])} 张，训练 {plan['summary']['train']} / 独立验证 {plan['summary']['val']} 张")
    log(f"开始从示例学习，最多 {config['epochs']} 轮；输出目录：{run_dir}")
    proc = subprocess.Popen([sys.executable, "-u", str(pkg / "segstudio" / "training" / "example_worker.py"),
                             "--config", str(config_path)], cwd=str(pkg),
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            encoding="utf-8", errors="replace",
                            creationflags=subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0)

    def read_output():
        for line in proc.stdout:
            line = line.strip()
            if line.startswith("EXAMPLE_EPOCH "):
                try:
                    done, total = map(int, line.split()[1:])
                    progress(done, total)
                except ValueError:
                    pass
            elif line:
                log(line)
    reader = threading.Thread(target=read_output, daemon=True)
    reader.start()
    try:
        while True:
            if stopped():
                raise dataset_tools.Stopped()
            try:
                code = proc.wait(timeout=0.2)
                break
            except subprocess.TimeoutExpired:
                pass
        if code:
            raise RuntimeError(f"示例学习失败（退出码 {code}），请查看日志；尚未开始预标注")
    finally:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
        reader.join(timeout=5)
        proc.stdout.close()
    checkpoint = run_dir / "fit" / "weights" / "best.pt"
    if not checkpoint.is_file():
        raise RuntimeError("示例学习未生成模型，尚未开始预标注")
    return str(checkpoint)
