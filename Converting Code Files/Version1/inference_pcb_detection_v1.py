"""
PCB Detection Version 1 - Inference Script
"""

from __future__ import annotations

import sys
from pathlib import Path
from ultralytics import YOLO


def predict_pcb(image_path: str, conf: float = 0.25):
    base_dir = Path(__file__).resolve().parents[2]
    weights = base_dir / "Models" / "PCB Detection" / "Version1" / "pcb_yolo11n_best.pt"

    if not weights.exists():
        raise FileNotFoundError(f"Trained Version 1 weights not found: {weights}")

    model = YOLO(str(weights))
    results = model.predict(source=image_path, conf=conf, iou=0.45, verbose=False)
    for b in results[0].boxes:
        cls_id = int(b.cls[0])
        score = float(b.conf[0])
        print(f"[DETECT] {results[0].names[cls_id]} ({score * 100:.1f}%)")
    return results


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python inference_pcb_detection_v1.py <image_path>")
    else:
        predict_pcb(sys.argv[1])

