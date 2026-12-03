# PCB Detection - Dataset Converting & Pipeline Scripts

This directory contains versioned dataset preparation, conversion, splitting, validation, and visualization scripts. Each version transforms raw datasets from `DataSet/RawData/Version<N>` into ready-to-train YOLO datasets in `DataSet/Version<N> Used Data`.

---

## Directory Structure

```text
Converting Code Files/
├── README.md
└── Version1/
    ├── download_dataset.py      # Downloads DeepPCB archive to DataSet/RawData/Version1/
    ├── extract_dataset.py       # Extracts archive into DataSet/RawData/Version1/DeepPCB
    ├── convert_annotations.py   # Converts DeepPCB annotations to YOLO format -> DataSet/Processed/Version1/
    ├── split_dataset.py         # Group-aware 80/10/10 split -> DataSet/Version1 Used Data/
    ├── validate_dataset.py          # Validates dataset & writes dataset_statistics.json
    ├── visualize_annotations.py     # Renders ground-truth bounding box samples -> runs/detect/visual_samples/
    ├── train_pcb_detection_v1.py    # Trains YOLO11n on Version1 Used Data -> Models/PCB Detection/Version1/
    └── inference_pcb_detection_v1.py # Runs inference on a PCB image using Version1 best weights
```

---

## Version 1 Usage

- **Input**: `DataSet/RawData/Version1/PCB_DATASET` (`akhatova/pcb-defects`, Pascal VOC XML)
- **Intermediate**: `DataSet/Processed/Version1/pcb_defects`
- **Output**: `DataSet/Version1 Used Data` (693 images, 2,953 boxes, 6 classes, train/val/test splits, `dataset.yaml`)

```powershell
python "D:\Yolo_PCB_Inspection\Converting Code Files\Version1\validate_dataset.py"
```

