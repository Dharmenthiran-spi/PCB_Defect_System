# PCB Defect Dataset Sources & Verification

## 1. Primary Dataset: DeepPCB (Included)

| Attribute | Verified Details |
|---|---|
| **Dataset Name** | DeepPCB |
| **Original Source** | GitHub: https://github.com/tangsanli5201/DeepPCB |
| **Archive Downloaded** | https://github.com/tangsanli5201/DeepPCB/archive/refs/heads/master.zip |
| **Paper Reference** | Tang et al., *"Online PCB Defect Detector on a New PCB Defect Dataset"* (2019) |
| **License & Usage** | `LICENSE` file in repository specifies **MIT License** (© 2018 tangsanli5201). Note: `README.md` also includes a notification stating *"You can only use this dataset for research purpose."* Users deploying commercially should review both notices. |
| **Image Count** | **1,500 image pairs** (`*_test.jpg` defective + `*_temp.jpg` defect-free template) across **11 PCB groups** (`group00041`, `group12000`, `group12100`, `group12300`, `group13000`, `group20085`, `group44000`, `group50600`, `group77000`, `group90100`, `group92000`). Note: `group90100` contains 75 template images and 74 tested/annotated images. |
| **Image Resolution** | **640 × 640** pixels (binarized/thresholded linear-scan CCD crops, ~48 px/mm). |
| **Annotation Format** | Axis-aligned bounding boxes in `*_not/*.txt`, space-separated `x1 y1 x2 y2 type` (`1`–`6`). |
| **Defect Categories** | 6 classes: `1: open`, `2: short`, `3: mousebite`, `4: spur`, `5: copper`, `6: pin-hole`. |
| **Annotation Quality** | Verified 100% clean: 0 corrupted images, 0 duplicate images, 0 missing annotations, 0 empty annotations, 0 invalid bounding boxes (10,013 total boxes). |
| **Splitting Note** | DeepPCB's original `trainval.txt` (1,000) and `test.txt` (500) split crops from the *same* PCB groups (e.g., `group20085` appears in both). To prevent PCB design data leakage, our pipeline uses a **group-aware 80/10/10 split** where each PCB group is assigned exclusively to `train`, `val`, or `test`. |

---

## 2. Supplementary Dataset Investigated: PKU-Market-PCB / HRIPCB (Not Merged)

| Attribute | Verified Details |
|---|---|
| **Dataset Name** | PKU-Market-PCB (HRIPCB) |
| **Original Source** | Open Lab on Human-Robot Interaction, Peking University (`robotics.pkusz.edu.cn`) |
| **Paper Reference** | W. Huang, P. Wei, M. Zhang, H. Liu, *"HRIPCB: a challenging dataset for PCB defects detection and classification"*, The Journal of Engineering, 2020 |
| **License & Usage** | **No explicit open-source license** stated by original authors; generally treated as academic/non-commercial research only. |
| **Image Count** | 1,386 synthetic PCB images (RGB, high resolution). |
| **Annotation Format** | Pascal VOC XML bounding boxes (originally rotated/axis-aligned depending on mirror). |
| **Defect Categories** | `missing_hole`, `mouse_bite`, `open_circuit`, `short`, `spur`, `spurious_copper`. |
| **Why Not Merged Automatically** | (1) **Class mismatch**: `missing_hole` (missing drilled via/through-hole) is semantically distinct from DeepPCB's `pin_hole` (void in copper trace); (2) **Domain gap**: RGB color PCB images vs. DeepPCB's 640×640 binarized grayscale CCD crops; (3) **License ambiguity** for industrial AOI use; (4) Original lab host often requires manual mirror download (e.g., Baidu Pan / Kaggle / Roboflow). |

### Manual Download Instructions (If Needed Later for RGB Experiments)
1. Download `PKU-Market-PCB` from Kaggle or Peking University HRI Lab mirror.
2. Place the archive under `D:/Yolo_PCB_Inspection/dataset/raw/PKU-Market-PCB/`.
3. Keep it in a separate source-attributed subset or map `missing_hole` explicitly before mixing with DeepPCB.

