#!/usr/bin/env python3
"""训练子进程：由 app.py 启动，读取 JSON 配置并运行 Ultralytics 训练。

设计成独立子进程是为了：
  1. 训练日志能被 app.py 实时捕获并推送到前端；
  2. 训练崩溃不影响 Web 服务；
  3. 不同项目/任务（segment / detect / obb）共用同一入口，保持兼容。

用法（由 app.py 调用，也可手动调试）：
  python3 train_worker.py --config /tmp/train_cfg.json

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
import tempfile
from pathlib import Path


def make_early_stop(precision: float, recall: float, min_epochs: int):
    """达到目标 P/R 后提前结束训练。

    Ultralytics 每个 epoch 验证结束后会把指标放进 trainer.metrics；
    回调里设置 trainer.stop=True，训练循环会在本轮结束后退出。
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
        if p >= precision and r >= recall:
            trainer.stop = True
            print(f"[worker] 达到收敛目标：P={p:.4f} ≥ {precision}，"
                  f"R={r:.4f} ≥ {recall}，提前结束训练", flush=True)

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

    from ultralytics import YOLO

    train = cfg.get("train", {})
    model_path = resolve_model(cfg["model"])
    print(f"[worker] 模型: {model_path}", flush=True)
    print(f"[worker] 数据: {train.get('data')}", flush=True)
    print(f"[worker] epochs={train.get('epochs')} imgsz={train.get('imgsz')} "
          f"batch={train.get('batch')} device={train.get('device')}", flush=True)
    print("[worker] 正在加载模型（首次使用官方权重会自动下载，可能较慢）…", flush=True)
    model = YOLO(model_path)
    print("[worker] 模型加载完成，开始训练…", flush=True)

    early = cfg.get("early_stop") or {}
    if early.get("enabled"):
        target_p = float(early.get("precision", 0.95))
        target_r = float(early.get("recall", 0.95))
        min_epochs = int(early.get("min_epochs", 0))
        print(f"[worker] 智能收敛：P≥{target_p} 且 R≥{target_r} 时提前结束"
              f"（最少 {min_epochs} 轮）", flush=True)
        model.add_callback("on_fit_epoch_end",
                           make_early_stop(target_p, target_r, min_epochs))

    model.train(**train)
    print("TRAIN_DONE best=", getattr(model.trainer, "best", None), flush=True)


if __name__ == "__main__":
    main()
