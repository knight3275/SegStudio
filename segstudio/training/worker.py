#!/usr/bin/env python3
"""训练子进程：由 app.py 启动，读取 JSON 配置并运行 Ultralytics 训练。

设计成独立子进程是为了：
  1. 训练日志能被 app.py 实时捕获并推送到前端；
  2. 训练崩溃不影响 Web 服务；
  3. 不同项目/任务（segment / detect / obb）共用同一入口，保持兼容。

用法（由 app.py 调用，也可手动调试）：
  python3 segstudio/training/worker.py --config /tmp/train_cfg.json

JSON 配置结构：
  {
    "model": "yolo26s-seg.pt",          // 基础权重（也可是已训练 best.pt 继续微调）
    "no_cudnn": false,                  // true 时禁用 cuDNN（旧 torch + 新驱动冲突时用）
    "train": { "data": "...", "epochs": 100, ... }  // 原样传给 model.train()
  }
"""
import argparse
import json
import os
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


def make_early_stop(precision: float, recall: float, min_epochs: int,
                    map5095: float = 0.0):
    """达到目标指标后提前结束训练。

    三项目标（P / R / mAP50-95）中，填 0 的项不检查；所有 >0 的目标都满足后
    trainer.stop=True，训练循环会在本轮结束后退出。mAP50-95 是 Ultralytics
    默认的选优 fitness，也是检测/分割最主要的综合指标。
    """
    def _check(trainer):
        if getattr(trainer, "stop", False):   # 已经决定停止，避免重复打印
            return
        if (getattr(trainer, "epoch", 0) + 1) < max(0, min_epochs):
            return
        m = getattr(trainer, "metrics", {}) or {}

        def pick(*keys):
            for k in keys:
                if k in m:
                    try:
                        return float(m[k] or 0.0)
                    except (TypeError, ValueError):
                        return 0.0
            return 0.0

        p = pick("metrics/precision(B)", "metrics/precision")
        r = pick("metrics/recall(B)", "metrics/recall")
        mp = pick("metrics/mAP50-95(B)", "metrics/mAP50-95")
        if precision > 0 and p < precision:
            return
        if recall > 0 and r < recall:
            return
        if map5095 > 0 and mp < map5095:
            return
        trainer.stop = True
        goals = []
        if precision > 0:
            goals.append(f"P={p:.4f} ≥ {precision}")
        if recall > 0:
            goals.append(f"R={r:.4f} ≥ {recall}")
        if map5095 > 0:
            goals.append(f"mAP50-95={mp:.4f} ≥ {map5095}")
        print("[worker] 达到收敛目标：" + "，".join(goals) + "，提前结束训练",
              flush=True)

    return _check


def resolve_model(model: str) -> str:
    """官方权重名（如 yolo26s.pt）统一缓存到用户缓存目录，不落到项目根目录。"""
    if os.path.basename(model) != model or not model.lower().endswith(".pt"):
        return model
    if not model.lower().startswith(("yolo", "rtdetr")):
        return model
    if Path(model).is_file():          # 当前目录已有同名权重则直接用
        return model
    if os.name == "nt":
        base = Path(os.environ.get("LOCALAPPDATA") or tempfile.gettempdir())
    else:
        base = Path(os.environ.get("XDG_CACHE_HOME") or (Path.home() / ".cache"))
    cache = base / "segstudio" / "weights"
    cache.mkdir(parents=True, exist_ok=True)
    return str(cache / model)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", required=True, help="训练配置 JSON 文件路径")
    args = ap.parse_args()

    with open(args.config, encoding="utf-8") as f:
        cfg = json.load(f)

    # 可选：禁用 cuDNN（解决 torch 2.13+cu130 与驱动 cuDNN 版本冲突，见 train_cloth1.py）
    if cfg.get("no_cudnn"):
        import torch
        torch.backends.cudnn.enabled = False
        torch.backends.cudnn.benchmark = False

    train = cfg.get("train", {})
    data = str(train.get("data") or "").strip()
    if not data:
        raise SystemExit("[worker] 未填写数据集 data.yaml 路径，训练未开始")
    data_path = Path(data).expanduser()
    if not data_path.is_file():
        raise SystemExit(f"[worker] data.yaml 不存在: {data_path}")
    train["data"] = str(data_path.resolve())
    model = str(cfg.get("model") or "").strip()
    if not model:
        raise SystemExit("[worker] 未指定基础模型 model，训练未开始")

    from ultralytics import YOLO

    model_path = resolve_model(model)
    print(f"[worker] 模型: {model_path}", flush=True)
    print(f"[worker] 数据: {train.get('data')}", flush=True)
    print(f"[worker] epochs={train.get('epochs')} imgsz={train.get('imgsz')} "
          f"batch={train.get('batch')} device={train.get('device')}", flush=True)
    print("[worker] 正在加载模型（首次使用官方权重会自动下载，可能较慢）…", flush=True)
    source_model = model
    model = YOLO(model_path)
    print("[worker] 模型加载完成，开始训练…", flush=True)
    # Read-only dataset metadata enables safe history matching on future recommendations.
    try:
        from segstudio.training.history import make_context_recorder
        record_context = make_context_recorder(train["data"], source_model, model.task)
        model.add_callback("on_train_start", record_context)
        model.add_callback("on_train_end", lambda trainer: record_context(trainer, complete=True))
    except Exception as exc:  # recording must not prevent a training run
        print(f"[worker] 跳过调参上下文记录: {exc}", flush=True)

    early = cfg.get("early_stop") or {}
    if early.get("enabled"):
        target_p = float(early.get("precision", 0.95))
        target_r = float(early.get("recall", 0.95))
        target_map = float(early.get("map5095", 0.0))
        min_epochs = int(early.get("min_epochs", 0))
        goals = []
        if target_p > 0:
            goals.append(f"P≥{target_p}")
        if target_r > 0:
            goals.append(f"R≥{target_r}")
        if target_map > 0:
            goals.append(f"mAP50-95≥{target_map}")
        if goals:
            print(f"[worker] 智能收敛：{' 且 '.join(goals)} 时提前结束"
                  f"（最少 {min_epochs} 轮）", flush=True)
            model.add_callback(
                "on_fit_epoch_end",
                make_early_stop(target_p, target_r, min_epochs, target_map))
        else:
            print("[worker] 智能收敛已启用，但 P/R/mAP50-95 目标都为 0，已忽略",
                  flush=True)

    model.train(**train)
    print("TRAIN_DONE best=", getattr(model.trainer, "best", None), flush=True)


if __name__ == "__main__":
    main()
