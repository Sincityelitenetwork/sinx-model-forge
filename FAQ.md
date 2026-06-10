# SinX Model Forge — Frequently Asked Questions (FAQ)

---

## General

**What is SinX Model Forge?**
SinX Model Forge is a desktop GUI application for training, testing, and exporting custom YOLO object detection and segmentation models — no coding required. It wraps the Ultralytics YOLO library in a user-friendly PyQt5 interface.

**What YOLO versions are supported?**
The app supports YOLOv3, YOLOv5, YOLOv6, YOLOv7, YOLOv8, YOLOv9, YOLOv10, YOLO11, and YOLO26 — including segmentation variants for most of them.

**Do I need a GPU?**
No, but it is strongly recommended for training. A CUDA-compatible NVIDIA GPU will train significantly faster than CPU. The app lets you choose your device (CPU or GPU) in the **Settings** tab.

**Is this free to use?**
Yes. The project is open-source and available on GitHub at https://github.com/memidhun/vcstudio.

---

## Installation & Setup

**How do I install SinX Model Forge on Windows?**
The easiest way is to double-click `start.bat`. It will:
1. Check for Python
2. Create a virtual environment
3. Install PyTorch with CUDA 12.8 support (or CPU fallback)
4. Install all required dependencies
5. Launch the application

**Can I install it manually?**
Yes. With Python 3.10+ and pip installed:
```bash
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
python sinxmodelforge.py
```

**Do I need to install Ultralytics separately?**
No. The **Settings** tab has an **Install Ultralytics** button that installs and verifies the library from within the app.

**What Python version do I need?**
Python 3.7 or higher. Python 3.10 is recommended for best compatibility.

**The app won't start — what should I check?**
- Ensure Python is in your system PATH
- Try running `start.bat` as Administrator
- Check that all dependencies installed without errors (`pip install -r requirements.txt`)
- Verify PyQt5 is installed: `pip show PyQt5`

---

## Dataset Preparation

**What format does my dataset need to be in?**
YOLO format: images paired with `.txt` label files (one per image), where each line is:
```
class_id center_x center_y width height
```
All values (except class_id) are normalized to 0–1 relative to the image size.

**How do I create labels?**
Use an annotation tool such as:
- **Label Studio** — free, web-based
- **CVAT** — free, feature-rich
- **Roboflow** — cloud-based, easiest to export in YOLO format

**How do I load my dataset into the app?**
1. Package your dataset as a `.zip` file
2. Go to the **Data** tab
3. Click **Load ZIP Dataset**
4. The app will automatically split it into train/validation sets and generate a `data.yaml` file

**Can I use a dataset from a local folder instead of a ZIP?**
Yes. The **Data** tab also supports loading directly from a local folder. The app supports three common folder layout styles.

**How should my ZIP file be structured?**
Your ZIP should contain an `images/` folder and a `labels/` folder at the top level. Subfolders (`train/`, `val/`) are optional — the app can split them automatically.

**What is `data.yaml` and where is it saved?**
`data.yaml` is the configuration file YOLO uses to locate your dataset and class names. The app generates it automatically and saves it to the `yolo_gui_workspace/` folder.

---

## Training

**How do I train a model?**
1. Prepare your dataset (Data tab)
2. Go to the **Train** tab
3. Select a base YOLO model (e.g., `yolo11n` for speed, `yolo11x` for accuracy)
4. Set epochs, batch size, and image size
5. Click **Start Training**

**Which model should I choose?**
| Model suffix | Speed | Accuracy | Use case |
|---|---|---|---|
| `n` (nano) | Fastest | Lowest | Edge devices, real-time |
| `s` (small) | Fast | Low-medium | Balanced speed |
| `m` (medium) | Medium | Medium | General use |
| `l` (large) | Slow | High | High-accuracy tasks |
| `x` (extra-large) | Slowest | Highest | Maximum accuracy |

**What are recommended training settings for beginners?**
- **Epochs:** 50–100
- **Batch size:** 16 (use `-1` for auto-batch if unsure)
- **Image size:** 640
- **Learning rate:** 0.01 (default)
- **Augmentation preset:** Moderate

**Can I pause and resume training?**
Yes. Use the **Pause** and **Resume** buttons during training. Paused time is excluded from ETA calculations. You can also resume a previous run by loading the `last.pt` checkpoint.

**Where are trained models saved?**
In the `trained_models_gui/` folder inside the application directory.

**What is `best.pt` vs `last.pt`?**
- `best.pt` — the checkpoint with the highest validation mAP during training
- `last.pt` — the most recent checkpoint (used for resuming)

For deployment, always use `best.pt`.

**What do the augmentation presets mean?**
- **Conservative** — minimal augmentation; good if your dataset is already diverse
- **Moderate** — balanced; good default for most datasets
- **Aggressive** — heavy augmentation; useful for small or visually uniform datasets
- **Custom** — manually configure all 12+ augmentation parameters

**The app recommends augmentation settings — how?**
Use the **Augmentation Scan** feature. It analyzes your training images (brightness, contrast, object sizes, aspect ratios) and suggests optimal augmentation parameters for your specific dataset.

---

## Inference & Testing

**How do I test my trained model?**
Go to the **Deploy** tab (may also be labeled **Extras** depending on version):
- Load your `best.pt` model
- Choose **Webcam** for live inference or select an image/video file
- Adjust the confidence threshold slider to filter detections

**What confidence threshold should I use?**
Start at 0.25–0.5. Lower values detect more objects but increase false positives. Raise it if you see too many incorrect detections.

**Can I run inference on video files?**
Yes. In the inference section, select a video file instead of a webcam source.

---

## Model Export

**How do I export my model for deployment?**
1. Go to the **Extras** tab → **Model Export** section
2. Select your trained `.pt` file
3. Choose an export format
4. Click **Export Model**

Exported models are saved to `exported_models_gui/`.

**Which export format should I use?**

| Format | Best for |
|---|---|
| ONNX | General cross-platform deployment |
| TorchScript | PyTorch-based applications |
| TensorRT | NVIDIA GPU (fastest inference) |
| TFLite | Mobile devices (Android) |
| CoreML | Apple devices (iOS/macOS) |
| OpenVINO | Intel CPU/GPU |
| NCNN | Mobile (lightweight) |

**Can I use the exported model without this app?**
Yes. Exported models (e.g., `.onnx`) can be used independently with OpenCV, ONNXRuntime, or any compatible inference engine.

---

## Advanced Features

**What is Knowledge Distillation?**
Knowledge distillation lets a large "teacher" model guide the training of a smaller "student" model. The teacher generates pseudo-labels which the student learns from. The result is a smaller, faster model that retains much of the teacher's accuracy.

To use it: go to **Extras** → **Knowledge Distillation**, select teacher and student models, and start distillation.

**How do I compare two models?**
Go to **Extras** → **Model Comparison**. Select two `.pt` models, point them at the same dataset, and the app will run validation on both and display side-by-side metrics.

**How do I analyze my dataset statistics?**
Go to the **Data** tab and use the **Dataset Analysis** feature. It scans your dataset and shows per-class distribution, background image counts, and pie charts.

---

## Settings & Configuration

**How do I change the UI theme?**
Go to the **Settings** tab and select Light, Dark (Dracula), or SinX theme.

**How do I switch between CPU and GPU?**
Go to **Settings** → select your compute device from the dropdown (e.g., `cpu`, `cuda:0`).

**Where is the configuration file?**
`config/settings.yaml` — it stores your default model save path and export format. You can edit it directly or change settings from within the app.

---

## Troubleshooting

**Training crashes immediately — what's wrong?**
- Verify your `data.yaml` path is correct and all referenced folders exist
- Check that labels match the images (no missing or mismatched files)
- Reduce batch size if you're running out of GPU memory
- Try setting batch to `-1` to let the app auto-select a safe batch size

**CUDA out of memory error?**
- Reduce batch size (try 8 or 4)
- Reduce image size (try 416 instead of 640)
- Use a smaller model variant (e.g., `n` instead of `m`)

**The webcam feed is black or not working?**
- Make sure no other application is using the webcam
- Try a different webcam index (0, 1, 2...) in the inference settings
- Verify OpenCV is installed: `pip show opencv-python`

**Model downloads fail?**
YOLO base models are downloaded automatically from Ultralytics servers on first use. Ensure you have an internet connection. Downloaded models are cached locally for future runs.

**Where can I get help or report a bug?**
- GitHub Issues: https://github.com/memidhun/vcstudio/issues
- Check `DEVLOG.md` for known limitations in the current version
