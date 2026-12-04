"""Isolated, stoppable fine-tuning for example-driven preannotation."""
import argparse
import json
from pathlib import Path


def train_examples(cfg, model_factory=None):
    if model_factory is None:
        from ultralytics import YOLO
        model_factory = YOLO
    model = model_factory(cfg["model"])
    if model.task != cfg["task"]:
        raise ValueError(f"模型任务 {model.task} 与项目 {cfg['task']} 不一致")
    model.add_callback("on_fit_epoch_end", lambda trainer: print(
        f"EXAMPLE_EPOCH {min(trainer.epoch + 1, trainer.epochs)} {trainer.epochs}", flush=True))
    model.train(data=cfg["data"], project=str(Path(cfg["run_dir"]).resolve()), name="fit",
                exist_ok=True, epochs=cfg["epochs"], imgsz=cfg["imgsz"],
                batch=cfg["batch"], nbs=cfg["batch"], device=cfg["device"], workers=0,
                optimizer="AdamW", lr0=0.001, lrf=0.05, patience=12,
                warmup_epochs=2, mosaic=0.0, mixup=0.0, cutmix=0.0,
                degrees=5.0, translate=0.05, scale=0.2, fliplr=0.5,
                plots=False, cache=False, amp=False, seed=0, deterministic=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    train_examples(json.loads(Path(args.config).read_text(encoding="utf-8")))


if __name__ == "__main__":
    main()
