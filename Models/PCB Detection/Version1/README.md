# PCB Detection Version 1 - Model Weights

This directory stores the trained model checkpoints for **PCB Defect Detection Version 1** (6 DeepPCB defect classes: `Open`, `Short`, `Mousebite`, `Spur`, `Copper`, `Pin Hole`).

---

## Checkpoint Types

| File Name | Purpose | When to Use |
|---|---|---|
| **`pcb_yolo11n_best.pt`** | Highest Validation mAP Model | Use for **inference**, evaluation, and production deployment. |
| **`last.pt`** | Latest Epoch Checkpoint | Use to **resume training** if a training run or Colab session is interrupted. |
| **`best.onnx`** | Cross-Platform Export | Optimized ONNX Runtime model for CPU or edge AOI deployment. |

---

## How to Use

```python
from ultralytics import YOLO

model = YOLO('Models/PCB Detection/Version1/pcb_yolo11n_best.pt')
results = model.predict(source='path/to/pcb_image.jpg', conf=0.25, save=True)
```

