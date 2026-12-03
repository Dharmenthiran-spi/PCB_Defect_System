"""Visualize representative YOLO bounding-box samples across all 6 PCB defect classes."""

from __future__ import annotations

import sys
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import yaml


CONFIG_PATH = Path("D:/Yolo_PCB_Inspection/config/dataset_config.yaml")

COLORS = {
    0: (0, 200, 255),    # Missing Hole - orange/amber (BGR)
    1: (255, 0, 200),    # Mouse Bite - magenta
    2: (0, 140, 255),    # Open Circuit - orange
    3: (0, 0, 255),      # Short - red
    4: (0, 220, 0),      # Spur - green
    5: (255, 160, 0),    # Spurious Copper - blue
}


def load_config(config_path: Path = CONFIG_PATH) -> dict:
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def draw_yolo_boxes(img_path: Path, lbl_path: Path, class_names: dict[int, str]):
    img = cv2.imread(str(img_path))
    h, w = img.shape[:2]
    lines = [ln.strip() for ln in lbl_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    present_classes = set()

    for ln in lines:
        cls_id = int(ln.split()[0])
        cx, cy, bw, bh = map(float, ln.split()[1:])
        x1 = int((cx - bw / 2.0) * w)
        y1 = int((cy - bh / 2.0) * h)
        x2 = int((cx + bw / 2.0) * w)
        y2 = int((cy + bh / 2.0) * h)
        color = COLORS.get(cls_id, (255, 255, 255))
        label = class_names[cls_id]
        present_classes.add(cls_id)

        cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        ty1 = max(y1 - th - 6, 0)
        cv2.rectangle(img, (x1, ty1), (x1 + tw + 6, ty1 + th + 6), color, -1)
        cv2.putText(img, label, (x1 + 3, ty1 + th + 3), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)

    return img, present_classes


def main() -> int:
    cfg = load_config()
    yolo_dir = Path(cfg["paths"]["yolo_dir"])
    class_names = {int(k): v for k, v in cfg["classes"].items()}
    out_dir = Path(cfg["paths"]["runs_dir"]) / "detect" / "visual_samples"
    out_dir.mkdir(parents=True, exist_ok=True)

    # Pick one representative image from train/val/test ensuring all 6 classes are covered
    selected_for_class: dict[int, tuple[Path, Path, str]] = {}
    for split in ("train", "val", "test"):
        img_dir = yolo_dir / "images" / split
        lbl_dir = yolo_dir / "labels" / split
        for lbl_p in sorted(lbl_dir.glob("*.txt")):
            img_p = img_dir / f"{lbl_p.stem}.jpg"
            if not img_p.exists():
                continue
            cls_ids = {int(ln.split()[0]) for ln in lbl_p.read_text(encoding="utf-8").splitlines() if ln.strip()}
            for cid in cls_ids:
                if cid not in selected_for_class:
                    selected_for_class[cid] = (img_p, lbl_p, split)
            if len(selected_for_class) == len(class_names):
                break
        if len(selected_for_class) == len(class_names):
            break

    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    axes_flat = axes.flatten()

    for idx, cid in enumerate(sorted(class_names.keys())):
        cname = class_names[cid]
        if cid not in selected_for_class:
            continue
        img_p, lbl_p, split = selected_for_class[cid]
        annotated, _ = draw_yolo_boxes(img_p, lbl_p, class_names)
        sample_out = out_dir / f"sample_class_{cid}_{cname.lower().replace(' ', '_')}_{img_p.stem}.jpg"
        cv2.imwrite(str(sample_out), annotated)

        rgb = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)
        axes_flat[idx].imshow(rgb)
        axes_flat[idx].set_title(f"Class {cid}: {cname} ({split}: {img_p.stem})", fontsize=11)
        axes_flat[idx].axis("off")

    plt.tight_layout()
    grid_path = out_dir / "class_overview_grid.png"
    plt.savefig(grid_path, dpi=150)
    plt.close(fig)

    print(f"[OK] Saved {len(selected_for_class)} class samples and {grid_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

