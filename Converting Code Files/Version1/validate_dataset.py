"""Validate the final YOLO PCB defect dataset and generate dataset_statistics.json."""

from __future__ import annotations

import hashlib
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import cv2
from PIL import Image
from tqdm import tqdm
import yaml


CONFIG_PATH = Path("D:/Yolo_PCB_Inspection/config/dataset_config.yaml")


def load_config(config_path: Path = CONFIG_PATH) -> dict:
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 256), b""):
            h.update(chunk)
    return h.hexdigest()


def validate_dataset(cfg: dict) -> dict:
    dataset_yaml_path = Path(cfg["paths"]["dataset_yaml"])
    with open(dataset_yaml_path, "r", encoding="utf-8") as f:
        ds_cfg = yaml.safe_load(f)

    yolo_dir = Path(ds_cfg["path"])
    class_names: dict[int, str] = {int(k): v for k, v in ds_cfg["names"].items()}
    valid_cls_ids = set(class_names.keys())

    splits = ("train", "val", "test")
    split_image_counts: dict[str, int] = {}
    split_box_counts: dict[str, int] = {}
    class_counts_total: Counter[str] = Counter()
    class_counts_per_split: dict[str, Counter[str]] = {s: Counter() for s in splits}

    corrupted_images = []
    missing_labels = []
    orphan_labels = []
    empty_labels = []
    invalid_boxes = []
    seen_hashes: dict[str, str] = {}
    duplicate_images = []
    resolutions: Counter[str] = Counter()
    groups_per_split: dict[str, set[str]] = defaultdict(set)

    for split in splits:
        img_dir = yolo_dir / "images" / split
        lbl_dir = yolo_dir / "labels" / split

        img_files = sorted([p for p in img_dir.glob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png"}])
        lbl_files = sorted(lbl_dir.glob("*.txt"))

        img_stems = {p.stem: p for p in img_files}
        lbl_stems = {p.stem: p for p in lbl_files}

        for stem, img_p in img_stems.items():
            if stem not in lbl_stems:
                missing_labels.append(str(img_p))
        for stem, lbl_p in lbl_stems.items():
            if stem not in img_stems:
                orphan_labels.append(str(lbl_p))

        split_image_counts[split] = len(img_files)
        split_boxes = 0

        for img_p in tqdm(img_files, desc=f"Validating {split}", unit="img"):
            # Track group name (pcb_boardXX_...)
            parts = img_p.stem.split("_")
            if len(parts) >= 2 and (parts[1].startswith("board") or parts[1].startswith("group")):
                groups_per_split[split].add(parts[1])

            # Check image integrity
            try:
                with Image.open(img_p) as im:
                    im.verify()
                img = cv2.imread(str(img_p))
                if img is None:
                    corrupted_images.append({"path": str(img_p), "error": "cv2.imread returned None"})
                    continue
                h, w = img.shape[:2]
                resolutions[f"{w}x{h}"] += 1
            except Exception as exc:
                corrupted_images.append({"path": str(img_p), "error": str(exc)})
                continue

            # Duplicate check
            hval = file_sha256(img_p)
            if hval in seen_hashes:
                duplicate_images.append({"path": str(img_p), "duplicate_of": seen_hashes[hval]})
            else:
                seen_hashes[hval] = str(img_p)

            # Label check
            lbl_p = lbl_stems.get(img_p.stem)
            if lbl_p is None:
                continue

            lines = [ln.strip() for ln in lbl_p.read_text(encoding="utf-8").splitlines() if ln.strip()]
            if not lines:
                empty_labels.append(str(lbl_p))
                continue

            for idx, ln in enumerate(lines, start=1):
                tokens = ln.split()
                if len(tokens) != 5:
                    invalid_boxes.append({"file": str(lbl_p), "line": idx, "reason": "expected 5 tokens"})
                    continue
                try:
                    cls_id = int(tokens[0])
                    cx, cy, bw, bh = map(float, tokens[1:])
                except ValueError:
                    invalid_boxes.append({"file": str(lbl_p), "line": idx, "reason": "parse error"})
                    continue

                if cls_id not in valid_cls_ids:
                    invalid_boxes.append({"file": str(lbl_p), "line": idx, "reason": f"invalid class {cls_id}"})
                    continue

                if not (0.0 <= cx <= 1.0 and 0.0 <= cy <= 1.0 and 0.0 < bw <= 1.0 and 0.0 < bh <= 1.0):
                    invalid_boxes.append({"file": str(lbl_p), "line": idx, "reason": "normalized coords out of range"})
                    continue

                x1, y1 = cx - bw / 2.0, cy - bh / 2.0
                x2, y2 = cx + bw / 2.0, cy + bh / 2.0
                if x1 < -1e-5 or y1 < -1e-5 or x2 > 1.0 + 1e-5 or y2 > 1.0 + 1e-5:
                    invalid_boxes.append({"file": str(lbl_p), "line": idx, "reason": "box exceeds [0,1] bounds"})
                    continue

                cname = class_names[cls_id]
                class_counts_total[cname] += 1
                class_counts_per_split[split][cname] += 1
                split_boxes += 1

        split_box_counts[split] = split_boxes

    # Check group leakage across splits
    leakage_pairs = []
    for i, s1 in enumerate(splits):
        for s2 in splits[i + 1 :]:
            overlap = groups_per_split[s1] & groups_per_split[s2]
            if overlap:
                leakage_pairs.append({"splits": [s1, s2], "overlapping_groups": sorted(overlap)})

    # Class imbalance metrics
    counts_list = [class_counts_total[name] for name in class_names.values()]
    max_c = max(counts_list) if counts_list else 0
    min_c = min(counts_list) if counts_list else 0
    imbalance_ratio = round(max_c / min_c, 3) if min_c > 0 else None

    total_boxes = sum(split_box_counts.values())
    class_distribution = {}
    for cid, cname in class_names.items():
        cnt = class_counts_total[cname]
        class_distribution[cname] = {
            "class_id": cid,
            "count": cnt,
            "percentage": round((cnt / total_boxes * 100.0) if total_boxes else 0.0, 2),
            "per_split": {s: class_counts_per_split[s][cname] for s in splits},
        }

    stats = {
        "dataset_path": str(yolo_dir),
        "total_images": sum(split_image_counts.values()),
        "total_annotations": total_boxes,
        "images_per_split": split_image_counts,
        "annotations_per_split": split_box_counts,
        "resolutions": dict(resolutions),
        "class_distribution": class_distribution,
        "class_imbalance": {
            "max_class_count": max_c,
            "min_class_count": min_c,
            "max_to_min_ratio": imbalance_ratio,
        },
        "quality_checks": {
            "corrupted_images_count": len(corrupted_images),
            "corrupted_images": corrupted_images,
            "duplicate_images_count": len(duplicate_images),
            "duplicate_images": duplicate_images,
            "missing_labels_count": len(missing_labels),
            "missing_labels": missing_labels,
            "orphan_labels_count": len(orphan_labels),
            "orphan_labels": orphan_labels,
            "empty_labels_count": len(empty_labels),
            "empty_labels": empty_labels,
            "invalid_boxes_count": len(invalid_boxes),
            "invalid_boxes": invalid_boxes,
            "group_leakage_count": len(leakage_pairs),
            "group_leakage": leakage_pairs,
        },
        "groups_per_split": {s: sorted(groups_per_split[s]) for s in splits},
    }

    stats_path = Path(cfg["paths"]["statistics_json"])
    with open(stats_path, "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2)

    print(f"[OK] Validation complete. Statistics saved to {stats_path}")
    print(f"     Total images: {stats['total_images']} | Total boxes: {stats['total_annotations']}")
    print(f"     Splits: {split_image_counts}")
    print(f"     Corrupted: {len(corrupted_images)}, Duplicates: {len(duplicate_images)}, "
          f"Missing Labels: {len(missing_labels)}, Empty Labels: {len(empty_labels)}, "
          f"Invalid Boxes: {len(invalid_boxes)}, Group Leakage: {len(leakage_pairs)}")
    return stats


def main() -> int:
    cfg = load_config()
    stats = validate_dataset(cfg)
    qc = stats["quality_checks"]
    has_errors = any(
        qc[k] > 0
        for k in (
            "corrupted_images_count",
            "missing_labels_count",
            "orphan_labels_count",
            "invalid_boxes_count",
            "group_leakage_count",
        )
    )
    return 1 if has_errors else 0


if __name__ == "__main__":
    sys.exit(main())

