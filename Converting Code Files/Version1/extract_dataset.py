"""Extract downloaded PCB dataset archives into dataset/raw/."""

from __future__ import annotations

import shutil
import sys
import zipfile
from pathlib import Path
from tqdm import tqdm
import yaml


CONFIG_PATH = Path("D:/Yolo_PCB_Inspection/config/dataset_config.yaml")


def load_config(config_path: Path = CONFIG_PATH) -> dict:
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def extract_zip(archive_path: Path, target_dir: Path) -> None:
    if not archive_path.exists():
        raise FileNotFoundError(f"Archive not found: {archive_path}")

    if target_dir.exists() and any(target_dir.iterdir()):
        print(f"[SKIP] Target directory already populated: {target_dir}")
        return

    tmp_extract = target_dir.parent / f"_tmp_{target_dir.name}"
    if tmp_extract.exists():
        shutil.rmtree(tmp_extract)
    tmp_extract.mkdir(parents=True, exist_ok=True)

    with zipfile.ZipFile(archive_path, "r") as zf:
        members = zf.infolist()
        for member in tqdm(members, desc=f"Extracting {archive_path.name}", unit="file"):
            zf.extract(member, tmp_extract)

    # Flatten single top-level directory (e.g., DeepPCB-master/) if present
    top_entries = list(tmp_extract.iterdir())
    if len(top_entries) == 1 and top_entries[0].is_dir():
        if target_dir.exists():
            shutil.rmtree(target_dir)
        top_entries[0].rename(target_dir)
        shutil.rmtree(tmp_extract, ignore_errors=True)
    else:
        if target_dir.exists():
            shutil.rmtree(target_dir)
        tmp_extract.rename(target_dir)

    print(f"[OK] Extracted to {target_dir}")


def main() -> int:
    cfg = load_config()
    raw_dir = Path(cfg["paths"]["raw_dir"])
    src = cfg["sources"]["pcb_defects"]
    archive_path = raw_dir / src["archive_filename"]
    target_dir = raw_dir / src["raw_subdir"]

    extract_zip(archive_path, target_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())

