"""Download PCB defect datasets to dataset/raw/ with resume support and logging."""

from __future__ import annotations

import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
import requests
from tqdm import tqdm
import yaml


CONFIG_PATH = Path("D:/Yolo_PCB_Inspection/config/dataset_config.yaml")


def load_config(config_path: Path = CONFIG_PATH) -> dict:
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def compute_sha256(file_path: Path) -> str:
    h = hashlib.sha256()
    with open(file_path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def load_log(log_path: Path) -> dict:
    if log_path.exists():
        with open(log_path, "r", encoding="utf-8") as f:
            return json.load(f)
    return {"downloads": {}}


def save_log(log_path: Path, data: dict) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with open(log_path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)


def download_with_resume(url: str, dest_path: Path, chunk_size: int = 1024 * 256) -> dict:
    """Download a file with HTTP Range resume support and progress bar."""
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    part_path = dest_path.with_suffix(dest_path.suffix + ".part")

    existing_bytes = part_path.stat().st_size if part_path.exists() else 0
    headers = {}
    if existing_bytes > 0:
        headers["Range"] = f"bytes={existing_bytes}-"
        print(f"[INFO] Resuming download from byte {existing_bytes:,}...")

    with requests.get(url, headers=headers, stream=True, timeout=60) as resp:
        if resp.status_code == 416:
            # Already complete or range not satisfiable
            if part_path.exists():
                part_path.rename(dest_path)
            return {
                "status": "completed",
                "bytes": dest_path.stat().st_size,
                "resumed_from": existing_bytes,
            }

        resp.raise_for_status()
        is_partial = resp.status_code == 206
        if existing_bytes > 0 and not is_partial:
            print("[WARN] Server did not honor Range request; restarting from byte 0.")
            existing_bytes = 0

        content_length = resp.headers.get("Content-Length")
        total_bytes = (int(content_length) + existing_bytes) if content_length else None

        mode = "ab" if is_partial else "wb"
        with open(part_path, mode) as f, tqdm(
            total=total_bytes,
            initial=existing_bytes,
            unit="B",
            unit_scale=True,
            unit_divisor=1024,
            desc=dest_path.name,
        ) as pbar:
            for chunk in resp.iter_content(chunk_size=chunk_size):
                if chunk:
                    f.write(chunk)
                    pbar.update(len(chunk))

    part_path.replace(dest_path)
    return {
        "status": "completed",
        "bytes": dest_path.stat().st_size,
        "resumed_from": existing_bytes,
    }


def main() -> int:
    cfg = load_config()
    raw_dir = Path(cfg["paths"]["raw_dir"])
    log_path = Path(cfg["paths"]["download_log"])
    log_data = load_log(log_path)

    src = cfg["sources"]["pcb_defects"]
    archive_path = raw_dir / src["archive_filename"]

    existing_entry = log_data["downloads"].get("pcb_defects")
    if archive_path.exists() and existing_entry and existing_entry.get("status") == "completed":
        print(f"[SKIP] pcb-defects already downloaded at {archive_path} ({archive_path.stat().st_size:,} bytes)")
        return 0

    if not archive_path.exists():
        print(f"[DOWNLOAD] Fetching pcb-defects from {src['archive_url']}")
        result = download_with_resume(src["archive_url"], archive_path)
    else:
        print(f"[INFO] Found existing archive at {archive_path}, computing SHA-256...")
        result = {"bytes": archive_path.stat().st_size, "resumed_from": 0}

    sha256 = compute_sha256(archive_path)

    log_data["downloads"]["pcb_defects"] = {
        "name": src["name"],
        "source_url": src["url"],
        "archive_url": src["archive_url"],
        "license": src["license"],
        "file_path": str(archive_path),
        "bytes": result["bytes"],
        "sha256": sha256,
        "resumed_from": result["resumed_from"],
        "status": "completed",
        "downloaded_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    save_log(log_path, log_data)
    print(f"[OK] Saved {archive_path} ({result['bytes']:,} bytes, sha256={sha256[:12]}...)")
    return 0


if __name__ == "__main__":
    sys.exit(main())

