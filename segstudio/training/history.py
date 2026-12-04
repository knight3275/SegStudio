"""Bounded, read-only training-curve inspection and reproducible context records."""
from __future__ import annotations

import csv
import io
import json
import math
import os
import re
from pathlib import Path

from segstudio.datasets.signature import dataset_layout, dataset_signature

MAX_RUNS = 100
MAX_DIRS = 500
MAX_CSV_BYTES = 8 * 1024 * 1024
REUSABLE = {
    "lr0": (1e-6, 0.01), "lrf": (0.001, 1), "scale": (0, 0.9),
    "translate": (0, 0.9), "degrees": (0, 45), "hsv_h": (0, 0.1),
    "hsv_s": (0, 0.9), "hsv_v": (0, 0.9),
}


def _model_key(model: str) -> str:
    path = Path(model).expanduser()
    # Explicit local weights must match the same resolved source, not just best.pt.
    return os.path.normcase(str(path.resolve())) if path.parent != Path(".") or path.exists() else model.lower()



def model_stamp(model: str) -> dict:
    path = Path(model).expanduser()
    stamp = {"key": _model_key(model)}
    try:
        info = path.stat()
        stamp.update(size=info.st_size, mtime_ns=info.st_mtime_ns)
    except OSError:
        pass
    return stamp


def _legacy_model_match(source: str, selected: str) -> bool:
    left, right = Path(source).name.lower(), Path(selected).name.lower()
    return left == right and bool(re.fullmatch(r"yolo[0-9]+[nslmx](?:-(?:seg|obb))?\.pt", left))


def _run_dirs(root: Path) -> list[Path]:
    if not root.is_dir():
        return []
    found, pending, visited = [], [(root, 0)], 0
    while pending and visited < MAX_DIRS:
        directory, depth = pending.pop()
        visited += 1
        if (directory / "results.csv").is_file() and (directory / "args.yaml").is_file():
            found.append(directory)
        if depth >= 5:
            continue
        try:
            children = sorted((p for p in directory.iterdir() if p.is_dir() and not p.is_symlink()
                               and p.name not in {"weights", "images", "labels", "env", ".git"}),
                              key=lambda p: p.stat().st_mtime_ns)
            pending.extend((p, depth + 1) for p in children[-MAX_DIRS:])
        except OSError:
            continue
    return sorted(found, key=lambda p: (p / "results.csv").stat().st_mtime_ns, reverse=True)[:MAX_RUNS]


def _bounded_text(path: Path, limit: int) -> str:
    with path.open("rb") as stream:
        payload = stream.read(limit + 1)
    if len(payload) > limit:
        raise ValueError("文件超过历史分析大小上限")
    return payload.decode("utf-8-sig")



def _history_params(args: dict) -> dict:
    # Corrupt history must not introduce NaN/Infinity into an otherwise valid JSON response.
    params = {}
    for key, (low, high) in REUSABLE.items():
        value = args.get(key)
        if isinstance(value, (float, int)) and not isinstance(value, bool) and math.isfinite(value) and low <= value <= high:
            params[key] = value
    if isinstance(args.get("optimizer"), str):
        params["optimizer"] = args["optimizer"]
    return params


def analyze_history(history_dir: str, data_path: Path, task: str, model: str, signature: str) -> dict:
    from ultralytics.utils import YAML
    response = {"runs": [], "skipped": 0, "limits": {"directories": MAX_DIRS, "runs": MAX_RUNS},
                "metric": f"metrics/mAP50-95({'M' if task == 'segment' else 'B'})"}
    if not history_dir or not model:
        response["note"] = "未指定历史目录或基础模型，跳过历史反馈"
        return response
    root = Path(history_dir).expanduser()
    if not root.is_absolute():
        # Matches Ultralytics get_save_dir for a relative project value.
        from ultralytics.utils import SETTINGS
        root = Path(SETTINGS["runs_dir"]) / task / root
    root = root.resolve()
    response["root"] = str(root)
    try:
        directories = _run_dirs(root)
    except OSError:
        directories = []
    for run in directories:
        try:
            args = YAML(_bounded_text(run / "args.yaml", 256 * 1024)).parse()
            if not isinstance(args, dict):
                raise ValueError("args 不是对象")
            if Path(str(args.get("data", ""))).expanduser().resolve() != data_path:
                continue
            if args.get("task", "detect") != task:
                continue
            context = {}
            if (run / "tuning_context.json").is_file():
                context = json.loads(_bounded_text(run / "tuning_context.json", 128 * 1024))
                if not isinstance(context, dict):
                    raise ValueError("无效训练上下文")
            source = str(context.get("model") or args.get("model") or "")
            if _model_key(source) != _model_key(model):
                if context or not _legacy_model_match(source, model):
                    continue
            if context.get("task", task) != task:
                continue
            if context.get("model_stamp") and context["model_stamp"] != model_stamp(model):
                response["skipped"] += 1
                continue
            # Old content signatures must not contribute to current recommendations.
            if context and context.get("signature") != signature:
                response["skipped"] += 1
                continue
            reader = csv.DictReader(io.StringIO(_bounded_text(run / "results.csv", MAX_CSV_BYTES)))
            rows = []
            metric = response["metric"]
            for index, raw in enumerate(reader):
                if index >= 10000:
                    raise ValueError("历史轮数超过分析上限")
                row = {str(k).strip(): v for k, v in raw.items()}
                score = float(row.get(metric, "nan"))
                epoch = float(row.get("epoch", "nan"))
                if not math.isfinite(score) or not 0 <= score <= 1 or not math.isfinite(epoch):
                    raise ValueError("无效历史指标")
                rows.append((epoch, score))
            if not rows or any(rows[i][0] <= rows[i - 1][0] for i in range(1, len(rows))):
                raise ValueError("历史轮数为空或无序")
            best_epoch, best = max(rows, key=lambda row: row[1])
            last = rows[-1][1]
            baseline = sum(score for _, score in rows[:min(3, len(rows))]) / min(3, len(rows))
            tail = sum(score for _, score in rows[-min(5, len(rows)):]) / min(5, len(rows))
            # Multiple observations are required; a single noisy epoch isn't collapse.
            collapse = len(rows) >= 8 and baseline >= 0.3 and sum(
                score < baseline - 0.15 for _, score in rows[3:10]) >= 3
            decline = len(rows) >= 10 and best - tail > 0.08
            verified = bool(context.get("complete") is True and context.get("signature") == signature
                            and not args.get("resume") and args.get("fraction", 1) == 1
                            and not args.get("classes") and not args.get("single_cls")
                            and not args.get("tile") and not args.get("freeze")
                            and args.get("val", True) and args.get("pretrained", True) is not False
                            and context.get("model_stamp") == model_stamp(model))
            response["runs"].append({
                "run": str(run), "verified": verified, "epochs": len(rows), "best_epoch": best_epoch,
                "best_map5095": best, "last_map5095": last, "baseline_map5095": baseline,
                "early_drop": collapse, "late_drop": decline,
                "params": _history_params(args),
            })
        except (OSError, ValueError, TypeError, OverflowError, UnicodeError, IndexError):
            response["skipped"] += 1
    return response


def refine_recommendation(params: dict, history: dict) -> tuple[dict, list[str]]:
    params = dict(params)
    runs = history["runs"]
    notes = [f"历史目录找到 {len(runs)} 次同数据路径、同任务、同基础模型的训练；最多检查 {MAX_DIRS} 个目录"]
    if history.get("note"):
        notes = [history["note"]]
    for run in runs[:3]:
        notes.append(f"历史 {Path(run['run']).name}: 最佳 mAP50-95={run['best_map5095']:.4f}"
                     f"（第 {run['best_epoch']:g} 轮），末轮={run['last_map5095']:.4f}；"
                     + ("数据元信息指纹一致且已完成" if run["verified"] else "无完整指纹记录，仅供诊断，不继承参数"))
    good = [r for r in runs if r["verified"] and r["epochs"] >= 10 and r["best_map5095"] >= 0.6
            and r["best_map5095"] >= r["baseline_map5095"] + 0.01
            and not r["late_drop"] and not r["early_drop"] and r["params"].get("optimizer") == "AdamW"]
    if good:
        chosen = max(good, key=lambda r: r["best_map5095"])
        changes = []
        for key, (low, high) in REUSABLE.items():
            value = chosen["params"].get(key)
            if isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value) and low <= value <= high:
                # Never raise the small-dataset conservative learning rate based on validation reuse alone.
                params[key] = min(params[key], value) if key == "lr0" else value
                changes.append(key)
        history["reused_run"] = chosen["run"]
        notes.append("参考指纹一致的已完成训练: " + ", ".join(changes) + "；同一验证集复用有选择偏差，仍需独立测试")
    trusted_bad = [r for r in runs if r["verified"] and r["early_drop"]
                   and r["params"].get("optimizer") == "AdamW"]
    if trusted_bad and not good:
        rates = [r["params"].get("lr0") for r in trusted_bad]
        rates = [v for v in rates if isinstance(v, (float, int)) and math.isfinite(v) and 1e-6 <= v <= 0.01]
        if rates:
            params["lr0"] = max(1e-6, min(params["lr0"], min(rates) * 0.5))
            notes.append(f"兼容历史连续多轮显著回落，保守下调 lr0={params['lr0']:g}；曲线不能单独证明回落原因")
    if any(r["late_drop"] for r in runs):
        notes.append("历史出现定位指标后期回落；关注 best.pt 与验证 mAP50-95，避免仅凭 P/R 或增加轮数判断效果")
    return params, notes


def make_context_recorder(data_path: str, model: str, task: str):
    """Capture before training; callbacks are nonfatal and never load checkpoints."""
    path = Path(data_path).expanduser().resolve()
    signature = dataset_signature(path, dataset_layout(path)[2])
    source_stamp = model_stamp(model)

    def record(trainer, complete=False):
        try:
            current = dataset_signature(path, dataset_layout(path)[2]) if complete else signature
            payload = {"schema": 1, "data": str(path), "model": model, "task": task,
                       "signature": signature, "model_stamp": source_stamp,
                       "complete": bool(complete and current == signature and model_stamp(model) == source_stamp)}
            target = Path(trainer.save_dir) / "tuning_context.json"
            temp = target.with_suffix(".tmp")
            temp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
            temp.replace(target)
        except Exception as exc:  # context recording must not interrupt training
            print(f"[worker] 跳过调参上下文记录: {exc}", flush=True)

    return record
