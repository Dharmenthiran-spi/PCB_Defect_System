"""
PCB Detection Version 1 - YOLO11n Training Script (6 Defect Classes)
Trains YOLO11n on DataSet/Version1 Used Data/dataset.yaml and exports best weights
to Models/PCB Detection/Version1/pcb_yolo11n_best.pt.
"""

from __future__ import annotations

import shutil
from pathlib import Path
import torch
from ultralytics import YOLO


def train_v1(epochs: int = 100, batch: int = 16, imgsz: int = 640):
    base_dir = Path(__file__).resolve().parents[2]
    data_yaml = base_dir / "DataSet" / "Version1 Used Data" / "dataset.yaml"
    pretrained_weights = base_dir / "Models" / "Pretrained" / "yolo11n.pt"
    out_dir = base_dir / "Models" / "PCB Detection" / "Version1"
    out_dir.mkdir(parents=True, exist_ok=True)

    if not data_yaml.exists():
        raise FileNotFoundError(f"Dataset YAML not found: {data_yaml}")

    model_src = str(pretrained_weights) if pretrained_weights.exists() else "yolo11n.pt"
    device = 0 if torch.cuda.is_available() else "cpu"

    print("=" * 65)
    print("PCB DETECTION VERSION 1 TRAINING (YOLO11n @ 640px)")
    print("=" * 65)
    print(f"Base Weights : {model_src}")
    print(f"Dataset YAML : {data_yaml}")
    print(f"Device       : {device}")
    print("=" * 65)

    model = YOLO(model_src)
    results = model.train(
        data=str(data_yaml),
        epochs=epochs,
        imgsz=imgsz,
        batch=batch,
        device=device,
        project=str(base_dir / "runs" / "train"),
        name="pcb_detection_v1_run",
        patience=20,
        cos_lr=True,
        mosaic=1.0,
        mixup=0.1,
        save=True,
        save_period=10,
        exist_ok=True,
        plots=True,
    )

    best_ckpt = base_dir / "runs" / "train" / "pcb_detection_v1_run" / "weights" / "best.pt"
    if best_ckpt.exists():
        dest = out_dir / "pcb_yolo11n_best.pt"
        shutil.copy2(best_ckpt, dest)
        print(f"[OK] Saved best weights to {dest}")

    return results


if __name__ == "__main__":
    train_v1()

