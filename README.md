# Driver Drowsiness Detection (YOLO26)

This repository contains a small computer-vision project for **detecting driver drowsiness** using **Ultralytics YOLO26** (nano variant). It includes a **Google Colab training notebook** that pulls a labeled dataset from **Roboflow**, trains a detection model, and a **desktop demo** built with **Tkinter** that runs inference on still images with the trained weights.

The goal is practical experimentation: train a compact object detector on a driver-focused dataset, export weights (for example as `drowsy.pt`), and try predictions through a simple graphical interface.

---

## Table of contents

- [Overview](#overview)
- [What is in this repository](#what-is-in-this-repository)
- [Technology stack](#technology-stack)
- [Dataset and training](#dataset-and-training)
- [Training metrics](#training-metrics)
- [Desktop inference app](#desktop-inference-app)
- [Installation](#installation)
- [Quick start](#quick-start)
- [Repository layout](#repository-layout)
- [Security and secrets](#security-and-secrets)
- [Troubleshooting](#troubleshooting)
- [References](#references)

---

## Overview

Driver fatigue is a major factor in road incidents. This project uses **object detection** so the model can localize regions or states associated with drowsiness (exact class names depend on your `data.yaml` and Roboflow project; training logs show **3 classes** for this dataset).

The workflow implemented here is:

1. **Acquire data** in YOLO26 format via the Roboflow Python API.
2. **Train** `yolo26n.pt` with the Ultralytics CLI (`yolo train`).
3. **Evaluate** using logged metrics (also summarized in `results.csv` in this repo).
4. **Run inference** on images through `tkinter_inferface.py` using a PyTorch export such as `drowsy.pt`.

---

## What is in this repository

| Asset | Purpose |
|--------|--------|
| [`DrowsyYOLO26_TrainCode.ipynb`](DrowsyYOLO26_TrainCode.ipynb) | End-to-end Colab workflow: install dependencies, download the dataset, launch training on GPU. |
| [`results.csv`](results.csv) | Per-epoch training and validation metrics exported from the training run (20 epochs). |
| [`tkinter_inferface.py`](tkinter_inferface.py) | Tkinter GUI to load an image, run the model, and display YOLO’s built-in plotted output. |

**Note:** The trained weight file (`drowsy.pt` referenced by the GUI) is **not** committed to this repository. After training, copy your best weights from the Ultralytics run directory (for example `runs/detect/train/weights/best.pt`) next to the script or update the path in code.

---

## Technology stack

- **Python 3** (Colab log shows Python 3.12)
- **[Ultralytics](https://docs.ultralytics.com/)** `8.4.x` — YOLO26 training and inference
- **[Roboflow](https://roboflow.com/)** — dataset hosting and export as **YOLO26**
- **PyTorch** with CUDA on Colab (example: Tesla T4, ~15 GB)
- **OpenCV**, **Pillow**, **NumPy** — image handling in the desktop app
- **Tkinter** — standard library GUI

---

## Dataset and training

The notebook downloads **version 4** of a Roboflow project in the workspace used during development, exported as **`yolo26`**. After extraction, training points to a `data.yaml` under a folder named like `Driver_Drowsiness_YOLO-4` (path differs on Colab `/content/...` vs your local machine).

From the embedded training log in the notebook:

- **Train split:** about **3790** labeled images and **602** background images.
- **Validation split:** about **542** images and **81** backgrounds.
- The model head was configured for **3 classes** (`nc=3`), overriding the default COCO 80 classes from the pretrained backbone summary.

### Training command (as in the notebook)

Training was invoked with the Ultralytics CLI, for example:

```bash
yolo train model=yolo26n.pt data=/path/to/Driver_Drowsiness_YOLO-4/data.yaml epochs=20 imgsz=640 batch=128 device=0 workers=4 half=True
```

**Practical note from the logs:** on a **Tesla T4**, batch size **128** triggered a **CUDA out-of-memory** warning; Ultralytics **automatically retried with batch 64**. If you reproduce training locally, adjust `batch` to fit your GPU memory.

### Environment used in the logged run

- **GPU:** NVIDIA Tesla T4 (~14.9 GiB reported)
- **Mixed precision:** `half=True` with AMP checks passing
- **Base weights:** `yolo26n.pt` (~5.3 MB download from Ultralytics assets)
- **Approximate model summary (from log):** ~2.5M parameters, ~5.8 GFLOPs for YOLO26n

---

## Training metrics

The file [`results.csv`](results.csv) lists losses, precision, recall, and mAP for each epoch. **Epoch 20** (final row in the file) shows:

| Metric | Value (epoch 20) |
|--------|-------------------|
| Precision (Box) | 0.669 |
| Recall (Box) | 0.861 |
| mAP@0.5 | 0.825 |
| mAP@0.5:0.95 | 0.528 |
| Train box / cls / dfl loss | 1.198 / 0.655 / 0.0176 |

Earlier epochs show the expected trend: losses decrease while mAP generally improves as training progresses. Use Ultralytics’ generated plots under `runs/detect/train/` for curves, confusion matrix, and sample predictions when you train on your machine.

---

## Desktop inference app

[`tkinter_inferface.py`](tkinter_inferface.py) provides a minimal **image-only** demo (filename uses “inferface”):

1. Loads **`drowsy.pt`** with `YOLO("drowsy.pt")`.
2. **Load Image** — pick JPG/JPEG/PNG; preview resized to 500×350 for display.
3. **Predict** — runs `model(img_path)` and shows **`results[0].plot()`** (native YOLO visualization, BGR→RGB for Tkinter).
4. **Reset** — clears the current image and message.

Detected class names are shown in the status line; if no boxes pass the model’s criteria, the UI reports that nothing was detected.

---

## Installation

Create a virtual environment (recommended), then install dependencies for the **GUI** (training on Colab already uses `pip` in the notebook):

```bash
pip install ultralytics opencv-python pillow numpy
```

Tkinter is part of most standard Python installs on Windows; on some Linux distributions you may need `python3-tk` from your package manager.

Place your trained weights as **`drowsy.pt`** in the same directory as the script, or edit the `YOLO(...)` line in `tkinter_inferface.py` to point to `best.pt` or another filename.

---

## Quick start

### Run the desktop demo

```bash
python tkinter_inferface.py
```

Ensure `drowsy.pt` exists or update the model path inside the script.

### Re-train or fine-tune

1. Open [`DrowsyYOLO26_TrainCode.ipynb`](DrowsyYOLO26_TrainCode.ipynb) in **Google Colab** (or Jupyter with a suitable GPU).
2. Configure your **Roboflow API key** safely (see [Security](#security-and-secrets)).
3. Run cells in order: install packages → download dataset → `yolo train ...`.
4. Download `best.pt` from the run folder and rename or reference it from the GUI.

---

## Repository layout

```
yolo26-obj/
├── DrowsyYOLO26_TrainCode.ipynb   # Colab: Roboflow + YOLO26 training
├── results.csv                    # Epoch-by-epoch metrics from training
├── tkinter_inferface.py           # Tkinter image inference demo
└── README.md                      # This file
```

---

## Security and secrets

The notebook currently contains a **hard-coded Roboflow API key** in source form. **Treat this as compromised if the notebook was ever shared or pushed to a public remote.** You should:

1. **Revoke or regenerate** the key in your Roboflow account.
2. **Never commit** new keys; use environment variables or Colab secrets, for example:

```python
import os
from roboflow import Roboflow

rf = Roboflow(api_key=os.environ["ROBOFLOW_API_KEY"])
```

Replace workspace, project, and version identifiers with your own if you fork the dataset or create a new export.

---

## Troubleshooting

| Issue | Suggestion |
|--------|------------|
| `CUDA out of memory` | Lower `batch`, reduce `imgsz`, or use CPU (`device=cpu`) for debugging only. |
| `drowsy.pt` not found | Export or copy `best.pt` from `runs/detect/train/weights/` and align the path in `tkinter_inferface.py`. |
| Mixed detection / segment warnings in log | Roboflow export had box/segment inconsistencies; Ultralytics used boxes only. Cleaning the dataset export avoids the warning. |
| Tkinter window empty on Linux | Install Tk for your distro (`python3-tk` on Debian/Ubuntu). |

---

## References

- [Ultralytics YOLO documentation](https://docs.ultralytics.com/)
- [Roboflow Python package](https://docs.roboflow.com/)
- [YOLO26 release / assets](https://github.com/ultralytics/assets) (weights versioning as used by Ultralytics)

---

## Acknowledgments

Dataset labeling, hosting, and export are attributed to the **Roboflow** project and workspace referenced in the training notebook. Model architecture and training tooling are provided by **Ultralytics**.

If this work is part of a course or research project (for example under a “Drowsy” driver-safety theme), cite this repository and the original dataset creators according to your institution’s guidelines.
