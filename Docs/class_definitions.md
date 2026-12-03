# PCB Defect Class Definitions

This project standardizes on **6 industrial PCB defect classes** for Automated Optical Inspection (AOI) object detection.

## Canonical Class Mapping

| YOLO Class ID | Class Name | DeepPCB Raw ID | DeepPCB Label | Description & Visual Characteristics |
|---:|---|---:|---|---|
| **0** | `Open` | `1` | `open` | Break, gap, or disconnection in a conductive copper trace that interrupts electrical continuity. |
| **1** | `Short` | `2` | `short` | Unintended copper bridge or solder/trace connection between two adjacent conductive traces or pads. |
| **2** | `Mousebite` | `3` | `mousebite` | Irregular notch, indentation, or missing bite-like section along the edge of a copper trace. |
| **3** | `Spur` | `4` | `spur` | Small unwanted copper projection or sharp protrusion extending outward from a trace or pad edge. |
| **4** | `Copper` | `5` | `copper` | Spurious/isolated copper island, blob, or residue left in a non-conductive substrate area. |
| **5** | `Pin Hole` | `6` | `pin-hole` | Small circular void or pinhole perforation inside a conductive copper trace or pad. |

---

## Coordinate & Format Specification

- **Source format (DeepPCB `*_not/*.txt`)**:
  - Space-separated pixel coordinates: `x1 y1 x2 y2 type`
  - `(x1, y1)`: top-left corner in pixels; `(x2, y2)`: bottom-right corner in pixels (`640 × 640` image).
  - `type`: integer `1..6` (`0` = background, unused).
- **Target format (YOLO Object Detection `.txt`)**:
  - Space-separated normalized coordinates: `class_id center_x center_y width height`
  - `class_id = type - 1` (`0..5`).
  - `center_x = ((x1 + x2) / 2) / image_width`
  - `center_y = ((y1 + y2) / 2) / image_height`
  - `width = (x2 - x1) / image_width`
  - `height = (y2 - y1) / image_height`
  - All coordinates strictly validated within `[0.0, 1.0]` with positive width and height.

Original raw annotations are preserved unmodified in `D:/Yolo_PCB_Inspection/dataset/raw/DeepPCB/PCBData/`.

