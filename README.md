# PCB Defect Detection — Industrial AOI Dataset & YOLO11n Pipeline

An independent, production-structured computer vision project for **Printed Circuit Board (PCB) Defect Detection** targeting industrial **Automated Optical Inspection (AOI)** with **Ultralytics YOLO11n**.

---

## Project Structure

```text
D:\Yolo_PCB_Inspection
├── config/
│   └── dataset_config.yaml                 # Central dataset & training configuration
├── Converting Code Files/
│   ├── README.md                           # Versioned script usage guide
│   └── Version1/
│       ├── download_dataset.py             # Resumable downloader with SHA-256 logging
│       ├── extract_dataset.py              # Archive extraction to DataSet/RawData/Version1/
│       ├── convert_annotations.py          # DeepPCB -> YOLO format conversion & checks
│       ├── split_dataset.py                # Group-aware 80/10/10 split (zero design leakage)
│       ├── validate_dataset.py             # Full dataset quality & statistics generator
│       └── visualize_annotations.py        # Ground-truth bounding box visualization
├── DataSet/
│   ├── RawData/
│   │   └── Version1/                       # Original DeepPCB archive & extracted files
│   ├── Processed/
│   │   └── Version1/                       # Intermediate YOLO-converted files & manifests
│   └── Version1 Used Data/                 # Final YOLO dataset (images/ & labels/ for train/val/test)
│       ├── images/
│       ├── labels/
│       ├── dataset.yaml                    # Ultralytics YOLO dataset config
│       ├── dataset_statistics.json         # Automated validation & class statistics
│       └── split_metadata.json             # Group-aware split manifest
├── Docs/
│   ├── class_definitions.md                # 6-class mapping & coordinate specification
│   ├── dataset_sources.md                  # Verified sources, licenses & supplementary audit
│   └── dataset_report.md                   # Quality validation report
├── Models/
│   ├── Pretrained/                         # Pretrained weights (e.g., yolo11n.pt)
│   └── PCB Detection/
│       └── Version1/                       # Exported best/last trained checkpoints
├── NoteBooks/
│   ├── Basic Setting/                      # Environment & setup notebooks
│   └── PCB Detection/
│       └── Version1/
│           ├── PCB_Defect_Training.ipynb   # Google Colab-compatible YOLO11n training notebook
│           └── PCB_Defect_Evaluation.ipynb # Validation/test evaluation & inference notebook
└── runs/                                   # Training, validation, and visual sample outputs
```

---

## Dataset Summary

- **Primary Source**: Kaggle PCB Defects (`https://www.kaggle.com/datasets/akhatova/pcb-defects`)
- **Total Images**: 693
- **Total Bounding Boxes**: 2,953
- **Splits (Group-Aware by PCB Board Design, 0 Design Leakage)**:
  - `train`: 572 images (82.54%) — 8 PCB boards
  - `val`: 60 images (8.66%) — `board05`
  - `test`: 61 images (8.80%) — `board06`
- **Classes (6)**:
  - `0: Missing Hole`
  - `1: Mouse Bite`
  - `2: Open Circuit`
  - `3: Short`
  - `4: Spur`
  - `5: Spurious Copper`

---

## Reproducible Pipeline (Version 1)

```powershell
python "D:\Yolo_PCB_Inspection\Converting Code Files\Version1\download_dataset.py"
python "D:\Yolo_PCB_Inspection\Converting Code Files\Version1\extract_dataset.py"
python "D:\Yolo_PCB_Inspection\Converting Code Files\Version1\convert_annotations.py"
python "D:\Yolo_PCB_Inspection\Converting Code Files\Version1\split_dataset.py"
python "D:\Yolo_PCB_Inspection\Converting Code Files\Version1\validate_dataset.py"
python "D:\Yolo_PCB_Inspection\Converting Code Files\Version1\visualize_annotations.py"
```

## Training (YOLO11n)

Training is intentionally **not** auto-started. To train on GPU (recommended via Google Colab using `NoteBooks/PCB Detection/Version1/PCB_Defect_Training.ipynb`) or locally:

```powershell
yolo detect train data="D:/Yolo_PCB_Inspection/DataSet/Version1 Used Data/dataset.yaml" model=yolo11n.pt epochs=100 imgsz=640 batch=16 patience=20
```
