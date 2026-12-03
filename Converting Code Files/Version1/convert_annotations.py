"""Convert Pascal VOC XML annotations (akhatova/pcb-defects) to YOLO format in DataSet/Processed/Version1/."""

from __future__ import annotations

import hashlib
import json
import shutil
import sys
import xml.etree.ElementTree as ET
from collections import Counter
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


def check_image(img_path: Path) -> tuple[bool, int, int, str]:
    """Verify image readability and return (ok, width, height, error_msg)."""
    try:
        with Image.open(img_path) as im:
            im.verify()
        img = cv2.imread(str(img_path))
        if img is None:
            return False, 0, 0, "cv2.imread returned None"
        h, w = img.shape[:2]
        if w <= 0 or h <= 0:
            return False, 0, 0, f"Invalid dimensions: {w}x{h}"
        return True, w, h, ""
    except Exception as exc:
        return False, 0, 0, str(exc)


def find_image_for_xml(images_root: Path, xml_path: Path, filename_in_xml: str | None) -> Path | None:
    """Locate the corresponding image file under images_root for a given XML annotation."""
    subdir_name = xml_path.parent.name
    candidates: list[Path] = []
    if filename_in_xml:
        candidates.append(images_root / subdir_name / filename_in_xml)
    for ext in (".jpg", ".JPG", ".jpeg", ".JPEG", ".png", ".PNG"):
        candidates.append(images_root / subdir_name / f"{xml_path.stem}{ext}")
    for cand in candidates:
        if cand.exists() and cand.is_file():
            return cand
    return None


def convert_voc_pcb_defects(cfg: dict) -> dict:
    raw_root = Path(cfg["paths"]["raw_dir"]) / cfg["sources"]["pcb_defects"]["raw_subdir"]
    ann_root = raw_root / "Annotations"
    img_root = raw_root / "images"

    if not ann_root.exists() or not img_root.exists():
        raise FileNotFoundError(f"Expected Annotations/ and images/ under {raw_root}")

    processed_dir = Path(cfg["paths"]["processed_dir"]) / "pcb_defects"
    proc_images = processed_dir / "images"
    proc_labels = processed_dir / "labels"
    proc_images.mkdir(parents=True, exist_ok=True)
    proc_labels.mkdir(parents=True, exist_ok=True)

    voc_map: dict[str, int] = {k.strip().lower(): int(v) for k, v in cfg["voc_class_mapping"].items()}
    class_names: dict[int, str] = {int(k): v for k, v in cfg["classes"].items()}

    xml_files = sorted(ann_root.rglob("*.xml"))

    manifest_items = []
    corrupted_images = []
    missing_images = []
    empty_annotations = []
    invalid_boxes = []
    seen_hashes: dict[str, str] = {}
    duplicate_images = []
    class_counts: Counter[str] = Counter()

    for xml_path in tqdm(xml_files, desc="Converting PCB_DATASET (VOC -> YOLO)", unit="xml"):
        try:
            tree = ET.parse(xml_path)
            root = tree.getroot()
        except Exception as exc:
            invalid_boxes.append({"file": str(xml_path), "reason": f"XML parse error: {exc}"})
            continue

        filename_node = root.find("filename")
        filename_in_xml = filename_node.text.strip() if filename_node is not None and filename_node.text else None
        img_path = find_image_for_xml(img_root, xml_path, filename_in_xml)
        if img_path is None:
            missing_images.append(str(xml_path))
            continue

        ok, w, h, err = check_image(img_path)
        if not ok:
            corrupted_images.append({"image": str(img_path), "error": err})
            continue

        img_hash = file_sha256(img_path)
        if img_hash in seen_hashes:
            duplicate_images.append({
                "image": str(img_path),
                "duplicate_of": seen_hashes[img_hash],
                "sha256": img_hash,
            })
            continue
        seen_hashes[img_hash] = str(img_path)

        yolo_lines: list[str] = []
        objects = root.findall("object")
        for idx, obj in enumerate(objects, start=1):
            name_node = obj.find("name")
            raw_cls_name = name_node.text.strip().lower() if name_node is not None and name_node.text else ""
            if raw_cls_name not in voc_map:
                invalid_boxes.append({"file": str(xml_path), "object": idx, "reason": f"unknown class '{raw_cls_name}'"})
                continue

            bbox = obj.find("bndbox")
            if bbox is None:
                invalid_boxes.append({"file": str(xml_path), "object": idx, "reason": "missing bndbox"})
                continue

            try:
                xmin = float(bbox.findtext("xmin", default="0"))
                ymin = float(bbox.findtext("ymin", default="0"))
                xmax = float(bbox.findtext("xmax", default="0"))
                ymax = float(bbox.findtext("ymax", default="0"))
            except ValueError:
                invalid_boxes.append({"file": str(xml_path), "object": idx, "reason": "non-numeric bndbox"})
                continue

            xmin = max(0.0, min(xmin, float(w)))
            ymin = max(0.0, min(ymin, float(h)))
            xmax = max(0.0, min(xmax, float(w)))
            ymax = max(0.0, min(ymax, float(h)))

            if xmax <= xmin or ymax <= ymin:
                invalid_boxes.append({"file": str(xml_path), "object": idx, "reason": "zero/negative box area"})
                continue

            cx = ((xmin + xmax) / 2.0) / w
            cy = ((ymin + ymax) / 2.0) / h
            bw = (xmax - xmin) / w
            bh = (ymax - ymin) / h

            if not (0.0 <= cx <= 1.0 and 0.0 <= cy <= 1.0 and 0.0 < bw <= 1.0 and 0.0 < bh <= 1.0):
                invalid_boxes.append({"file": str(xml_path), "object": idx, "reason": "normalized coords out of range"})
                continue

            cls_id = voc_map[raw_cls_name]
            class_counts[class_names[cls_id]] += 1
            yolo_lines.append(f"{cls_id} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")

        if not yolo_lines:
            empty_annotations.append(str(xml_path))
            continue

        board_id = xml_path.stem.split("_")[0]
        group_name = f"board{board_id}"
        out_stem = f"pcb_{group_name}_{xml_path.stem}"

        dst_img = proc_images / f"{out_stem}{img_path.suffix.lower()}"
        dst_lbl = proc_labels / f"{out_stem}.txt"

        shutil.copy2(img_path, dst_img)
        dst_lbl.write_text("\n".join(yolo_lines) + "\n", encoding="utf-8")

        manifest_items.append({
            "id": out_stem,
            "source": "pcb_defects",
            "group": group_name,
            "width": w,
            "height": h,
            "image_path": str(dst_img),
            "label_path": str(dst_lbl),
            "num_boxes": len(yolo_lines),
        })

    report = {
        "source": "pcb_defects",
        "total_discovered_xml": len(xml_files),
        "converted_images": len(manifest_items),
        "total_boxes": sum(class_counts.values()),
        "class_counts": dict(class_counts),
        "corrupted_images": corrupted_images,
        "duplicate_images": duplicate_images,
        "missing_images": missing_images,
        "empty_annotations": empty_annotations,
        "invalid_boxes": invalid_boxes,
    }

    manifest_path = processed_dir / "manifest.json"
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump({"report": report, "items": manifest_items}, f, indent=2)

    print(f"[OK] Converted {len(manifest_items)} images, {report['total_boxes']} boxes.")
    print(f"[OK] Manifest written to {manifest_path}")
    return report


def main() -> int:
    cfg = load_config()
    convert_voc_pcb_defects(cfg)
    return 0


if __name__ == "__main__":
    sys.exit(main())
