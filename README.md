# RoadGuard — Two-Stage Vehicle & License Plate Detection

A two-stage computer vision pipeline using YOLOv8 for traffic monitoring. Stage 1 detects and classifies vehicles from surveillance footage. Stage 2 localizes license plates within detected vehicle regions.

---

## Pipeline

```
Traffic Image / Video Frame
            |
            v
  +---------------------+
  | Stage 1: Vehicle    |
  | Detection (YOLOv8s) |
  +----------+----------+
             |
     Vehicle Bounding Boxes
             |
             v
  +---------------------+
  | Stage 2: Plate      |
  | Localization (YOLOv8s) |
  +----------+----------+
             |
             v
   License Plate Bounding Box
```

---

## Stage 1 — Vehicle Detection

### Dataset: UA-DETRAC

A traffic surveillance dataset with ~140,000 annotated frames captured from real-world traffic cameras.

| Property | Value |
|----------|-------|
| Source | [UA-DETRAC](https://detrac-db.rit.albany.edu/) via Kaggle (`bratjay/ua-detrac-orig`) |
| Image Resolution | 960 x 540 |
| Original Format | XML annotations (left, top, width, height per target) |
| Classes | `car`, `van`, `bus`, `others` |

### Annotation Conversion: XML to YOLO

UA-DETRAC provides bounding boxes in corner format (`left, top, width, height`). YOLO requires normalized center-format (`class x_center y_center width height`).

The conversion pipeline implemented in the notebook:

```
UA-DETRAC XML
     |
     v
left, top, width, height
     |
     v
x_center = left + width / 2
y_center = top + height / 2
     |
     v
Normalize by image dimensions (960 x 540)
     |
     v
class x_center y_center width height   (all in [0, 1])
```

**Class mapping:**

| Class ID | Vehicle Type |
|----------|-------------|
| 0 | car |
| 1 | van |
| 2 | bus |
| 3 | others |

### Dataset Preparation

- Sequences were split 80/20 at the sequence level (not frame level) to prevent data leakage
- A subset was used for training: **5,000 train images** and **1,000 validation images**
- Frames without annotations were skipped
- Output structure follows the YOLO directory convention:

```
output_path/
  images/
    train/
    val/
  labels/
    train/
    val/
  data.yaml
```

### Training Configuration

| Parameter | Value |
|-----------|-------|
| Model | YOLOv8s (pretrained on COCO) |
| Epochs | 5 |
| Image Size | 640 x 640 |
| Batch Size | 16 |
| Device | NVIDIA Tesla T4 (GPU) |
| Workers | 2 |
| Patience | 8 |
| AMP | Enabled |

### Results

| Class | Precision | Recall | mAP@50 | mAP@50-95 |
|-------|----------:|-------:|-------:|----------:|
| Car | 0.935 | 0.797 | **0.865** | 0.638 |
| Van | 0.399 | 0.566 | **0.494** | 0.381 |
| Bus | 0.997 | 0.665 | **0.833** | 0.676 |
| **Overall** | **0.777** | **0.676** | **0.731** | **0.565** |

The model performs best on cars and buses. The lower performance on the `van` class is likely due to class imbalance and visual similarity with other vehicle types in the dataset.

---

## Stage 2 — License Plate Localization

### Dataset: CCPD (Chinese City Parking Dataset)

A large-scale license plate dataset with bounding box coordinates embedded directly in filenames.

| Property | Value |
|----------|-------|
| Source | [CCPD](https://github.com/szad6max/CCPD) via Kaggle (`banasmitajena/ccpd-dataset`) |
| Total Images | ~300,575 |
| Train | 100,000 |
| Validation | 99,996 |
| Test | 100,579 |
| Classes | `plate` (single class) |
| Annotation Format | Filename-encoded bounding box (`x1_y1_x2_y2`) |

**Note:** CCPD is based on Chinese license plates. It is effective for demonstrating plate localization and small-object detection, but results may not generalize to other plate formats without additional fine-tuning.

### Filename-Encoded Annotations

CCPD encodes the bounding box directly in the filename using the format:

```
{crop}_x1_y1_x2_y2_{points}_{plateID}.jpg
              |________|
              Bounding box (top-left x1,y1 and bottom-right x2,y2)
```

The extraction and conversion pipeline:

```
Filename
   |
   v
Parse: parts[2].split("_") -> x1, y1, x2, y2
   |
   v
Convert to center format:
  x_center = (x1 + x2) / (2 * img_width)
  y_center = (y1 + y2) / (2 * img_height)
  width    = (x2 - x1) / img_width
  height   = (y2 - y1) / img_height
   |
   v
YOLO label: 0 x_center y_center width height
```

### Training

The full CCPD dataset (100K+ images per split) proved impractical to train on CPU — a single epoch took over a day. Training was moved to GPU and a smaller subset was used for experimentation:

| Parameter | Value |
|-----------|-------|
| Model | YOLOv8s (pretrained on COCO) |
| Subset Size | 10,000 train / 1,000 val |
| Epochs | 3 |
| Image Size | 640 x 640 |
| Batch Size | 32 |
| Device | NVIDIA Tesla T4 (GPU) |
| Workers | 4 |

The best checkpoint was saved as `plate_detector_best.pt`.

---

## Key Technical Concepts

### Annotation Format Conversion
- **UA-DETRAC (XML):** Corner-format bounding boxes with absolute pixel coordinates
- **CCPD (Filename):** Corner-format bounding boxes encoded as integers in the filename
- **YOLO:** Normalized center-format (`x_center y_center width height`) with values in `[0, 1]`

### Evaluation Metrics
- **mAP@50:** Mean Average Precision at IoU threshold 0.50 — standard metric for object detection
- **mAP@50-95:** Mean Average Precision averaged over IoU thresholds from 0.50 to 0.95 — a stricter measure of localization accuracy

### Small-Object Detection
License plates appear as small objects within larger vehicle images, making this a challenging detection task that benefits from high-resolution input and careful augmentation.

### Speed vs. Accuracy Tradeoffs
The project compares CPU and GPU inference to evaluate deployment feasibility:
- **GPU (T4):** Fast inference, suitable for real-time applications
- **CPU:** Significantly slower, but necessary for edge deployment scenarios

---

## Tech Stack

- **Framework:** [Ultralytics YOLOv8](https://github.com/ultralytics/ultralytics)
- **Language:** Python
- **Libraries:** PyTorch, Pillow, Matplotlib, NumPy, OpenCV, tqdm
- **Dataset Access:** KaggleHub
- **Compute:** Google Kaggle (NVIDIA Tesla T4 GPU)
- **Notebook Environment:** Kaggle Notebooks

---

## Project Structure

```
Yolo_Vehicle-Plate-Localization/
  Vehicle_Model.ipynb      # Stage 1: Vehicle detection on UA-DETRAC
  Pate_Localization.ipynb  # Stage 2: Plate localization on CCPD
  flow.txt                 # Project architecture and benchmark plan
  README.md
```

---

## How to Run

### Prerequisites
```bash
pip install ultralytics torch torchvision pillow matplotlib numpy opencv-python tqdm kagglehub pyyaml
```

### Running the Notebooks

Both notebooks are designed to run on **Kaggle Notebooks** with GPU acceleration enabled.

1. **Vehicle Model** (`Vehicle_Model.ipynb`)
   - Downloads UA-DETRAC via `kagglehub`
   - Converts XML annotations to YOLO format
   - Trains YOLOv8s on vehicle classes
   - Evaluates with mAP metrics

2. **Plate Localization** (`Pate_Localization.ipynb`)
   - Downloads CCPD via `kagglehub`
   - Extracts bounding boxes from filenames and converts to YOLO format
   - Fine-tunes YOLOv8s on plate detection
   - Validates and visualizes predictions

---

## Results Summary

| Model | Dataset | Train Images | Epochs | mAP@50 | mAP@50-95 |
|-------|---------|-------------:|-------:|-------:|----------:|
| YOLOv8s (Vehicle) | UA-DETRAC | 5,000 | 5 | 0.731 | 0.565 |
| YOLOv8s (Plate) | CCPD | 10,000 | 3 | - | - |

---

## Future Work

- Scale plate model training to the full CCPD dataset with GPU acceleration
- Add OCR stage for actual plate text recognition
- Benchmark inference speed (FPS) across CPU and GPU
- Explore YOLOv8m/l variants for accuracy vs. latency comparison
- Test cross-domain generalization (Chinese plates vs. other regions)
- Build a complete end-to-end video inference pipeline

---

## License

This project is for educational and research purposes.
