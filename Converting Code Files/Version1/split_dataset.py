"""Split processed PCB dataset into leakage-free train/val/test sets and write dataset.yaml."""

from __future__ import annotations

import itertools
import json
import shutil
import sys
from collections import Counter, defaultdict
from pathlib import Path

from tqdm import tqdm
import yaml


CONFIG_PATH = Path("D:/Yolo_PCB_Inspection/config/dataset_config.yaml")


def load_config(config_path: Path = CONFIG_PATH) -> dict:
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def choose_group_splits(
    group_counts: dict[str, int],
    target_train: float = 0.80,
    target_val: float = 0.10,
    target_test: float = 0.10,
) -> dict[str, str]:
    """Assign each PCB group entirely to train, val, or test to prevent design leakage."""
    groups = sorted(group_counts.keys())
    total = sum(group_counts.values())

    best_score = float("inf")
    best_val_groups: tuple[str, ...] = ()
    best_test_groups: tuple[str, ...] = ()

    # Exhaustive search over small number of PCB groups (e.g., 11 groups)
    for r_val in range(1, max(2, len(groups) // 2)):
        for val_comb in itertools.combinations(groups, r_val):
            val_n = sum(group_counts[g] for g in val_comb)
            val_ratio = val_n / total
            if abs(val_ratio - target_val) > 0.04:
                continue
            rem = [g for g in groups if g not in val_comb]
            for r_test in range(1, max(2, len(rem) // 2)):
                for test_comb in itertools.combinations(rem, r_test):
                    test_n = sum(group_counts[g] for g in test_comb)
                    test_ratio = test_n / total
                    train_ratio = 1.0 - val_ratio - test_ratio
                    score = (
                        abs(val_ratio - target_val)
                        + abs(test_ratio - target_test)
                        + abs(train_ratio - target_train)
                    )
                    if score < best_score:
                        best_score = score
                        best_val_groups = val_comb
                        best_test_groups = test_comb

    assignment = {}
    for g in groups:
        if g in best_val_groups:
            assignment[g] = "val"
        elif g in best_test_groups:
            assignment[g] = "test"
        else:
            assignment[g] = "train"
    return assignment


def write_dataset_yaml(cfg: dict) -> None:
    yolo_dir = Path(cfg["paths"]["yolo_dir"])
    dataset_yaml_path = Path(cfg["paths"]["dataset_yaml"])
    classes = {int(k): v for k, v in cfg["classes"].items()}

    yaml_data = {
        "path": str(yolo_dir).replace("\\", "/"),
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "nc": len(classes),
        "names": classes,
    }
    with open(dataset_yaml_path, "w", encoding="utf-8") as f:
        yaml.safe_dump(yaml_data, f, sort_keys=False, allow_unicode=True)
    print(f"[OK] Wrote {dataset_yaml_path}")


def main() -> int:
    cfg = load_config()
    processed_manifest = Path(cfg["paths"]["processed_dir"]) / "pcb_defects" / "manifest.json"
    if not processed_manifest.exists():
        raise FileNotFoundError(f"Manifest not found: {processed_manifest}. Run convert_annotations.py first.")

    with open(processed_manifest, "r", encoding="utf-8") as f:
        data = json.load(f)
    items = data["items"]

    group_counts = Counter(item["group"] for item in items)
    assignment = choose_group_splits(
        dict(group_counts),
        target_train=cfg["splits"]["train"],
        target_val=cfg["splits"]["val"],
        target_test=cfg["splits"]["test"],
    )

    yolo_dir = Path(cfg["paths"]["yolo_dir"])
    for split in ("train", "val", "test"):
        img_dir = yolo_dir / "images" / split
        lbl_dir = yolo_dir / "labels" / split
        # Clear existing files for idempotency
        for d in (img_dir, lbl_dir):
            d.mkdir(parents=True, exist_ok=True)
            for old_f in d.glob("*"):
                if old_f.is_file():
                    old_f.unlink()

    split_counts: Counter[str] = Counter()
    split_groups: dict[str, set[str]] = defaultdict(set)

    for item in tqdm(items, desc="Splitting dataset", unit="img"):
        split = assignment[item["group"]]
        src_img = Path(item["image_path"])
        src_lbl = Path(item["label_path"])
        dst_img = yolo_dir / "images" / split / src_img.name
        dst_lbl = yolo_dir / "labels" / split / src_lbl.name

        shutil.copy2(src_img, dst_img)
        shutil.copy2(src_lbl, dst_lbl)
        split_counts[split] += 1
        split_groups[split].add(item["group"])

    total = sum(split_counts.values())
    print("[OK] Group-aware split complete (zero PCB group overlap):")
    for split in ("train", "val", "test"):
        n = split_counts[split]
        pct = (n / total * 100.0) if total else 0.0
        print(f"     {split:5s}: {n:4d} images ({pct:.2f}%), groups={sorted(split_groups[split])}")

    split_meta = {
        "assignment_by_group": assignment,
        "counts": dict(split_counts),
        "groups_per_split": {k: sorted(v) for k, v in split_groups.items()},
    }
    split_meta_path = Path(cfg["paths"]["yolo_dir"]) / "split_metadata.json"
    with open(split_meta_path, "w", encoding="utf-8") as f:
        json.dump(split_meta, f, indent=2)

    write_dataset_yaml(cfg)
    return 0


if __name__ == "__main__":
    sys.exit(main())

