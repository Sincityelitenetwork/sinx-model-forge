from __future__ import annotations

import sys
import os
import subprocess
import zipfile
import shutil
import yaml
import random
import glob
import time
import io
import threading
import traceback
from collections import Counter
from typing import Optional, List, Dict, Tuple, Any, Union
from pathlib import Path
# torch MUST be imported before PyQt on Windows (PyTorch 2.9+ DLL loading conflict)
import torch
from PyQt5.QtWidgets import (
    QApplication,
    QMainWindow,
    QWidget,
    QVBoxLayout,
    QHBoxLayout,
    QPushButton,
    QFileDialog,
    QComboBox,
    QLabel,
    QSpinBox,
    QDoubleSpinBox,
    QProgressBar,
    QTextEdit,
    QGroupBox,
    QScrollArea,
    QSizePolicy,
    QStackedWidget,
    QFrame,
    QGridLayout,
    QCheckBox,
    QMessageBox,
    QSpacerItem,
)
from PyQt5.QtCore import QThread, pyqtSignal, pyqtSlot, Qt, QTimer, QSize, QEvent
from PyQt5.QtGui import QPixmap, QImage, QIcon, QFont

# Try to import ultralytics, prompt for installation if not found
_ultralytics_state = {"installed": False, "lock": threading.Lock()}

try:
    from ultralytics import YOLO
    from ultralytics.utils.checks import (
        check_requirements,
    )  # For specific checks if needed

    _ultralytics_state["installed"] = True
except ImportError:
    pass


def is_ultralytics_installed() -> bool:
    with _ultralytics_state["lock"]:
        return _ultralytics_state["installed"]


def set_ultralytics_installed(value: bool) -> None:
    with _ultralytics_state["lock"]:
        _ultralytics_state["installed"] = value

# --- Debug Logging Setup ---
import logging as _dbg_logging

_dbg_logger = _dbg_logging.getLogger("SinXModelForge")
_dbg_logger.setLevel(_dbg_logging.DEBUG)
if not _dbg_logger.handlers:
    _dbg_handler = _dbg_logging.StreamHandler()
    _dbg_handler.setLevel(_dbg_logging.DEBUG)
    _dbg_handler.setFormatter(_dbg_logging.Formatter(
        "[%(levelname)s][%(funcName)s:%(lineno)d] %(message)s"
    ))
    _dbg_logger.addHandler(_dbg_handler)
_dbg_logger.propagate = False
DBG = _dbg_logger.debug
DBGW = _dbg_logger.warning
DBGE = _dbg_logger.error
# --- End Debug Logging Setup ---

# Anchor all relative paths to the script's directory so the app works
# regardless of which directory it is launched from.
_APP_DIR = Path(__file__).parent

# --- Training Constants ---
_AUTO_BATCH_CAP = 36
_AUTO_BATCH_FALLBACK = 16
_AUTO_BATCH_FRACTION = 0.60
_DECODED_IMAGE_SIZE_MULTIPLIER = 15  # JPEG/PNG decompress to ~10-20x file size
_RAM_CACHE_THRESHOLD_FRACTION = 0.87  # use 87% of available RAM as cache limit
_DEFAULT_IMGSZ = 640
_DEFAULT_BATCH_SIZE = 16
_IMGSZ_TRAIN_MIN = 32
_IMGSZ_TRAIN_MAX = 2048
_IMGSZ_EXPORT_MAX = 4096


def resolve_yaml_base_path(yaml_path: str) -> str:
    """Resolve the base path from a YOLO data YAML file, handling relative 'path' keys."""
    yaml_dir = str(Path(yaml_path).resolve().parent)
    with open(yaml_path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    base_path = data.get("path", yaml_dir)
    if not Path(base_path).is_absolute():
        base_path = str(Path(yaml_dir, base_path))
    return base_path


def _make_spinbox_with_checkbox(spinbox: "QSpinBox", checkbox: "QCheckBox") -> "QWidget":
    """Wrap a spinbox and checkbox into a single horizontal widget."""
    layout = QHBoxLayout()
    layout.setContentsMargins(0, 0, 0, 0)
    layout.addWidget(spinbox)
    layout.addWidget(checkbox)
    widget = QWidget()
    widget.setLayout(layout)
    return widget


# --- Utility Functions ---
def get_yolo_models() -> List[str]:
    return [
        # --- YOLO26 (latest) ---
        "yolo26n.pt",
        "yolo26s.pt",
        "yolo26m.pt",
        "yolo26l.pt",
        "yolo26x.pt",
        "yolo26n-seg.pt",
        "yolo26s-seg.pt",
        "yolo26m-seg.pt",
        "yolo26l-seg.pt",
        "yolo26x-seg.pt",
        # --- YOLO11 ---
        "yolo11n.pt",
        "yolo11s.pt",
        "yolo11m.pt",
        "yolo11l.pt",
        "yolo11x.pt",
        "yolo11n-seg.pt",
        "yolo11s-seg.pt",
        "yolo11m-seg.pt",
        "yolo11l-seg.pt",
        "yolo11x-seg.pt",
        # --- YOLOv10 ---
        "yolov10n.pt",
        "yolov10s.pt",
        "yolov10m.pt",
        "yolov10b.pt",
        "yolov10l.pt",
        "yolov10x.pt",
        # --- YOLOv9 ---
        "yolov9t.pt",
        "yolov9s.pt",
        "yolov9m.pt",
        "yolov9c.pt",
        "yolov9e.pt",
        "yolov9c-seg.pt",
        "yolov9e-seg.pt",
        # --- YOLOv8 ---
        "yolov8n.pt",
        "yolov8s.pt",
        "yolov8m.pt",
        "yolov8l.pt",
        "yolov8x.pt",
        "yolov8n-seg.pt",
        "yolov8s-seg.pt",
        "yolov8m-seg.pt",
        "yolov8l-seg.pt",
        "yolov8x-seg.pt",
        # --- YOLOv7 ---
        "yolov7-tiny.pt",
        "yolov7.pt",
        "yolov7-X.pt",
        # --- YOLOv6 (train from scratch, no pretrained weights) ---
        "yolov6n.yaml",
        "yolov6s.yaml",
        "yolov6m.yaml",
        "yolov6l.yaml",
        "yolov6x.yaml",
        # --- YOLOv5 ---
        "yolov5nu.pt",
        "yolov5su.pt",
        "yolov5mu.pt",
        "yolov5lu.pt",
        "yolov5xu.pt",
        # --- YOLOv3 ---
        "yolov3u.pt",
        "yolov3-tinyu.pt",
        "yolov3-sppu.pt",
    ]


def get_export_formats() -> List[str]:
    return [
        "onnx",
        "torchscript",
        "engine",
        "coreml",
        "openvino",
        "tflite",
        "edgetpu",
        "tfjs",
        "paddle",
        "ncnn",
        "saved_model",
        "pb",
    ]


# --- Worker Threads ---


class InstallThread(QThread):  # For Ultralytics
    finished = pyqtSignal(bool, str)
    log_message = pyqtSignal(str)

    def run(self) -> None:
        DBG("InstallThread.run() entered")
        try:
            DBG("Emitting log_message: Installing ultralytics...")
            self.log_message.emit("Installing ultralytics...")
            # Use a more robust way to capture output, especially errors
            process = subprocess.Popen(
                [sys.executable, "-m", "pip", "install", "ultralytics"],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                creationflags=(
                    subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0
                ),
            )
            stdout, stderr = process.communicate()

            if process.returncode == 0:
                DBG("pip install returned 0 — success; emitting finished(True)")
                self.log_message.emit("Ultralytics installed successfully.")
                set_ultralytics_installed(True)
                self.finished.emit(True, "Installation successful!")
            else:
                error_msg = (
                    f"Installation failed: {stderr or stdout or 'Unknown pip error'}"
                )
                DBGW(f"pip install failed (returncode={process.returncode}): {error_msg}")
                self.log_message.emit(error_msg)
                self.finished.emit(False, error_msg)

        except Exception as e:
            DBGE(f"InstallThread.run() exception: {e}", exc_info=True)
            error_msg = f"An error occurred during installation: {e}"
            self.log_message.emit(error_msg)
            self.finished.emit(False, error_msg)


class DataPrepThread(QThread):
    progress = pyqtSignal(str, int)
    finished = pyqtSignal(bool, str)
    log_message = pyqtSignal(str)

    def __init__(self, zip_path: str, data_dir: str, train_pct: float = 0.9) -> None:
        super().__init__()
        self.zip_path = zip_path
        self.data_dir = data_dir
        self.custom_data_dir = str(Path(self.data_dir) / "custom_data_extracted")
        self.final_data_dir = str(Path(self.data_dir) / "dataset_formatted")
        self.yaml_path = str(Path(self.final_data_dir) / "data.yaml")
        self.train_pct = train_pct
        DBG(f"DataPrepThread.__init__: zip_path={zip_path!r}, data_dir={data_dir!r}, train_pct={train_pct}")

    def run(self) -> None:
        DBG("DataPrepThread.run() entered")
        try:
            self.log_message.emit(
                f"Starting data preparation for {Path(self.zip_path).name}..."
            )
            if Path(self.custom_data_dir).exists():
                DBG(f"Removing existing custom_data_dir: {self.custom_data_dir}")
                shutil.rmtree(self.custom_data_dir)
            if Path(self.final_data_dir).exists():
                DBG(f"Removing existing final_data_dir: {self.final_data_dir}")
                shutil.rmtree(self.final_data_dir)
            Path(self.custom_data_dir).mkdir(parents=True, exist_ok=True)
            Path(self.final_data_dir).mkdir(parents=True, exist_ok=True)
            DBG("Emitting progress: Unzipping dataset... 10%")
            self.progress.emit("Unzipping dataset...", 10)

            with zipfile.ZipFile(self.zip_path, "r") as zip_ref:
                dest = Path(self.custom_data_dir).resolve()
                for member in zip_ref.infolist():
                    member_path = (dest / member.filename).resolve()
                    if not str(member_path).startswith(str(dest) + os.sep) and member_path != dest:
                        raise ValueError(
                            f"Zip Slip detected: {member.filename!r} escapes target directory"
                        )
                zip_ref.extractall(self.custom_data_dir)
            DBG(f"ZIP extracted to {self.custom_data_dir}")
            self.log_message.emit("Dataset unzipped.")
            self.progress.emit("Dataset unzipped.", 30)

            images_src, labels_src, classes_file_path = None, None, None

            possible_classes_files = glob.glob(
                str(Path(self.custom_data_dir) / "**" / "classes.txt"), recursive=True
            )
            if possible_classes_files:
                classes_file_path = possible_classes_files[0]
                self.log_message.emit(f"Found classes.txt at {classes_file_path}")

            for i in range(3):
                search_path = self.custom_data_dir
                for _ in range(i):
                    dirs_in_search_path = [
                        d
                        for d in os.listdir(search_path)
                        if (Path(search_path) / d).is_dir()
                    ]
                    if len(dirs_in_search_path) == 1:
                        search_path = str(Path(search_path) / dirs_in_search_path[0])
                    else:
                        break

                possible_images_dirs = glob.glob(
                    str(Path(search_path) / "**" / "images"), recursive=True
                )
                possible_labels_dirs = glob.glob(
                    str(Path(search_path) / "**" / "labels"), recursive=True
                )

                if possible_images_dirs:
                    images_src = possible_images_dirs[0]
                if possible_labels_dirs:
                    labels_src = possible_labels_dirs[0]

                if images_src and labels_src:
                    self.log_message.emit(f"Found images in: {images_src}")
                    self.log_message.emit(f"Found labels in: {labels_src}")
                    break

            DBG(f"images_src={images_src!r}, labels_src={labels_src!r}, classes_file_path={classes_file_path!r}")
            if not images_src or not Path(images_src).is_dir():
                DBGW("images_src not found; emitting finished(False)")
                self.finished.emit(
                    False,
                    "Could not find 'images' folder. Please ensure it's named 'images' and is within the zip structure.",
                )
                return
            if not labels_src or not Path(labels_src).is_dir():
                DBGW("labels_src not found; emitting finished(False)")
                self.finished.emit(
                    False,
                    "Could not find 'labels' folder. Please ensure it's named 'labels' and is within the zip structure.",
                )
                return
            if not classes_file_path or not Path(classes_file_path).is_file():
                DBGW("classes_file_path not found; emitting finished(False)")
                self.log_message.emit(
                    "classes.txt not found. It must be present in the zip (e.g., next to 'images' and 'labels' folders or in their parent)."
                )
                self.finished.emit(
                    False,
                    "Could not find 'classes.txt'. It must be present in the zip.",
                )
                return

            self.progress.emit("Splitting data...", 50)
            all_images = sorted(
                [
                    f
                    for f in os.listdir(images_src)
                    if f.lower().endswith((".png", ".jpg", ".jpeg", ".bmp", ".webp", ".tif", ".tiff", ".gif", ".avif"))
                ]
            )

            valid_images = []
            for img_file in all_images:
                base_name = Path(img_file).stem
                lbl_file = base_name + ".txt"
                if (Path(labels_src) / lbl_file).exists():
                    valid_images.append(img_file)
                else:
                    self.log_message.emit(
                        f"Warning: Label file for {img_file} not found. Skipping this image."
                    )

            DBG(f"valid_images count: {len(valid_images)}")
            if not valid_images:
                DBGW("No valid image-label pairs found; emitting finished(False)")
                self.finished.emit(False, "No valid image-label pairs found.")
                return

            random.shuffle(valid_images)
            split_idx = int(len(valid_images) * self.train_pct)
            train_images = valid_images[:split_idx]
            val_images = valid_images[split_idx:]
            DBG(f"Split: {len(train_images)} train, {len(val_images)} val (train_pct={self.train_pct})")

            train_img_path = str(Path(self.final_data_dir) / "train" / "images")
            train_lbl_path = str(Path(self.final_data_dir) / "train" / "labels")
            val_img_path = str(Path(self.final_data_dir) / "val" / "images")
            val_lbl_path = str(Path(self.final_data_dir) / "val" / "labels")

            Path(train_img_path).mkdir(parents=True, exist_ok=True)
            Path(train_lbl_path).mkdir(parents=True, exist_ok=True)
            Path(val_img_path).mkdir(parents=True, exist_ok=True)
            Path(val_lbl_path).mkdir(parents=True, exist_ok=True)
            self.progress.emit("Copying files...", 70)

            def link_files(
                file_list, src_img_dir, src_lbl_dir, dst_img_dir, dst_lbl_dir
            ):
                for img_file in file_list:
                    base_name = Path(img_file).stem
                    lbl_file = base_name + ".txt"
                    _fast_link_or_copy(
                        str(Path(src_img_dir) / img_file),
                        str(Path(dst_img_dir) / img_file),
                    )
                    _fast_link_or_copy(
                        str(Path(src_lbl_dir) / lbl_file),
                        str(Path(dst_lbl_dir) / lbl_file),
                    )

            link_files(
                train_images, images_src, labels_src, train_img_path, train_lbl_path
            )
            link_files(val_images, images_src, labels_src, val_img_path, val_lbl_path)
            self.log_message.emit("Train/validation files linked.")
            self.progress.emit("Files copied.", 90)

            with open(classes_file_path, "r", encoding="utf-8") as f:  # Added encoding
                classes = [line.strip() for line in f if line.strip()]

            DBG(f"Writing data.yaml to {self.yaml_path} with {len(classes)} classes: {classes}")
            write_data_yaml(self.yaml_path, self.final_data_dir, "train/images", "val/images", classes)
            self.log_message.emit(f"data.yaml created at {self.yaml_path}")
            self.progress.emit("data.yaml created.", 100)
            DBG(f"DataPrepThread.run() complete; emitting finished(True, {self.yaml_path!r})")
            self.finished.emit(True, self.yaml_path)

        except Exception as e:
            DBGE(f"DataPrepThread.run() exception: {e}", exc_info=True)
            self.log_message.emit(f"Data preparation error: {e}")
            self.finished.emit(False, f"Data preparation failed: {e}")


SUPPORTED_IMG_EXTENSIONS = (".png", ".jpg", ".jpeg", ".bmp", ".webp", ".tif", ".tiff", ".gif", ".avif")


def _fast_link_or_copy(src: str, dst: str) -> None:
    """Hard-link src to dst (instant, zero disk usage). Falls back to copy on cross-device."""
    import errno
    try:
        os.link(src, dst)
    except OSError as e:
        if e.errno in (errno.EXDEV, errno.EPERM, errno.EACCES, errno.ENOTSUP):
            shutil.copy2(src, dst)
        else:
            raise


def build_data_yaml(base_path: str, train_rel: str, val_rel: str, class_names: List[str], test_rel: Optional[str] = None) -> Dict[str, Any]:
    """Build a data.yaml dict compatible with YOLOv4 through YOLO26.

    - Uses forward slashes (works on all OSes, required by many YOLO versions)
    - Uses dict-style names {0: 'cls', 1: 'cls'} (universal across Ultralytics versions)
    - Always includes nc
    """
    names_dict = {i: name for i, name in enumerate(class_names)}
    content: Dict[str, Any] = {
        "path": Path(base_path).resolve().as_posix(),
        "train": train_rel.replace("\\", "/"),
        "val": val_rel.replace("\\", "/"),
    }
    if test_rel:
        content["test"] = test_rel.replace("\\", "/")
    content["nc"] = len(class_names)
    content["names"] = names_dict
    return content


def write_data_yaml(yaml_path: str, base_path: str, train_rel: str, val_rel: str, class_names: List[str], test_rel: Optional[str] = None) -> str:
    """Build and write a universally compatible data.yaml file."""
    content = build_data_yaml(base_path, train_rel, val_rel, class_names, test_rel)
    with open(yaml_path, "w", encoding="utf-8") as f:
        yaml.dump(content, f, sort_keys=False, default_flow_style=False, allow_unicode=True)
    return yaml_path


class FolderDataPrepThread(QThread):
    """Prepares a dataset from a local folder (images/ + labels/ + classes.txt)."""
    progress = pyqtSignal(str, int)
    finished = pyqtSignal(bool, str)
    log_message = pyqtSignal(str)

    def __init__(self, folder_path: str, output_dir: str, train_pct: float = 0.9) -> None:
        super().__init__()
        self.folder_path = folder_path
        self.output_dir = output_dir
        self.final_data_dir = str(Path(self.output_dir) / "dataset_formatted")
        self.yaml_path = str(Path(self.final_data_dir) / "data.yaml")
        self.train_pct = train_pct
        DBG(f"FolderDataPrepThread.__init__: folder_path={folder_path!r}, output_dir={output_dir!r}, train_pct={train_pct}")

    def _find_subdirectory(self, name: str) -> Optional[str]:
        """Search for a named subdirectory up to 2 levels deep."""
        for root, dirs, _ in os.walk(self.folder_path):
            depth = root.replace(self.folder_path, "").count(os.sep)
            if depth > 2:
                continue
            for d in dirs:
                if d.lower() == name.lower():
                    return str(Path(root) / d)
        return None

    def _find_classes(self) -> Optional[str]:
        """Search for classes.txt in common locations."""
        for search_dir in [self.folder_path]:
            candidate = Path(search_dir) / "classes.txt"
            if candidate.is_file():
                return str(candidate)
        # Recursive fallback
        for root, _, files in os.walk(self.folder_path):
            if "classes.txt" in files:
                return str(Path(root) / "classes.txt")
        return None

    def _detect_layout(self) -> Tuple[Optional[str], Any]:
        """Detect dataset layout. Returns (layout_type, details_dict) or (None, error_msg).

        Layout A: train/val at top level, each with images/ and labels/ inside
            folder/train/images/, folder/train/labels/, folder/val/images/, ...
        Layout B: top-level images/ and labels/ with train/val splits inside
            folder/images/train/, folder/images/val/, folder/labels/train/, ...
        Layout C: flat images/ and labels/ (no splits)
            folder/images/*.jpg, folder/labels/*.txt
        """
        fp = self.folder_path

        # --- Layout A: train/val at top level ---
        train_dir = str(Path(fp) / "train")
        val_dir = str(Path(fp) / "val")
        if Path(train_dir).is_dir() and Path(val_dir).is_dir():
            train_imgs = str(Path(train_dir) / "images")
            val_imgs = str(Path(val_dir) / "images")
            if Path(train_imgs).is_dir() and Path(val_imgs).is_dir():
                test_rel = None
                test_dir = str(Path(fp) / "test" / "images")
                if Path(test_dir).is_dir():
                    test_rel = "test/images"
                return "A", {
                    "base": fp,
                    "train_rel": "train/images",
                    "val_rel": "val/images",
                    "test_rel": test_rel,
                }

        # --- Layout B: images/ with train/val subdirs ---
        images_dir = str(Path(fp) / "images")
        labels_dir = str(Path(fp) / "labels")
        if Path(images_dir).is_dir():
            if Path(images_dir, "train").is_dir() and Path(images_dir, "val").is_dir():
                test_rel = None
                if Path(images_dir, "test").is_dir():
                    test_rel = "images/test"
                return "B", {
                    "base": fp,
                    "train_rel": "images/train",
                    "val_rel": "images/val",
                    "test_rel": test_rel,
                }

            # --- Layout C: flat images/ and labels/ ---
            if Path(labels_dir).is_dir():
                return "C", {
                    "images_dir": images_dir,
                    "labels_dir": labels_dir,
                }

        # --- Fallback: search deeper for images/ and labels/ ---
        images_found = self._find_subdirectory("images")
        labels_found = self._find_subdirectory("labels")
        if images_found and labels_found:
            return "C", {
                "images_dir": images_found,
                "labels_dir": labels_found,
            }

        return None, "Could not find a valid dataset structure. Expected images/ and labels/ folders, or train/val/ folders each containing images/ and labels/."

    def run(self) -> None:
        DBG(f"FolderDataPrepThread.run() entered; folder_path={self.folder_path!r}")
        try:
            self.log_message.emit(f"Processing folder: {self.folder_path}")
            self.progress.emit("Scanning folder structure...", 10)

            layout_type, details = self._detect_layout()
            DBG(f"_detect_layout returned: layout_type={layout_type!r}, details={details!r}")
            if layout_type is None:
                DBGW(f"No valid layout detected; details={details!r}")
                self.finished.emit(False, details)
                return

            self.log_message.emit(f"Detected layout type: {layout_type}")

            # Find classes
            classes_file_path = self._find_classes()
            DBG(f"_find_classes returned: {classes_file_path!r}")
            if not classes_file_path:
                # Auto-generate from label files
                self.log_message.emit("classes.txt not found, scanning labels to auto-detect classes...")
                classes = self._auto_detect_classes(layout_type, details)
                DBG(f"_auto_detect_classes returned: {classes!r}")
                if classes is None:
                    DBGW("Auto-detect classes returned None; emitting finished(False)")
                    self.finished.emit(False, "Could not find classes.txt and no labels found to auto-detect classes.")
                    return
            else:
                self.log_message.emit(f"Found classes.txt at: {classes_file_path}")
                with open(classes_file_path, "r", encoding="utf-8") as f:
                    classes = [line.strip() for line in f if line.strip()]
                DBG(f"Loaded {len(classes)} classes from file: {classes}")

            self.log_message.emit(f"Found {len(classes)} classes: {classes}")
            Path(self.final_data_dir).mkdir(parents=True, exist_ok=True)

            if layout_type in ("A", "B"):
                # Already split — just generate YAML pointing to existing structure
                DBG(f"Layout {layout_type}: pre-split; writing YAML pointing to {details['base']!r}")
                self.progress.emit("Pre-split dataset, generating YAML...", 70)
                write_data_yaml(
                    self.yaml_path,
                    details["base"],
                    details["train_rel"],
                    details["val_rel"],
                    classes,
                    test_rel=details.get("test_rel"),
                )
                DBG(f"YAML written to {self.yaml_path!r}; emitting finished(True)")
                self.log_message.emit(f"data.yaml created at {self.yaml_path}")
                self.progress.emit("Done!", 100)
                self.finished.emit(True, self.yaml_path)

            elif layout_type == "C":
                # Flat — need to split
                images_src = details["images_dir"]
                labels_src = details["labels_dir"]
                DBG(f"Layout C (flat): images_src={images_src!r}, labels_src={labels_src!r}")
                self.progress.emit("Splitting flat dataset...", 30)
                self.log_message.emit("Flat dataset detected, splitting into train/val...")

                all_images = sorted([
                    f for f in os.listdir(images_src)
                    if f.lower().endswith(SUPPORTED_IMG_EXTENSIONS)
                ])

                valid_images = []
                for img_file in all_images:
                    base_name = Path(img_file).stem
                    if (Path(labels_src) / (base_name + ".txt")).exists():
                        valid_images.append(img_file)
                    else:
                        self.log_message.emit(f"Warning: No label for {img_file}, skipping.")

                if not valid_images:
                    self.finished.emit(False, "No valid image-label pairs found.")
                    return

                self.log_message.emit(f"Found {len(valid_images)} valid image-label pairs.")
                random.shuffle(valid_images)
                split_idx = int(len(valid_images) * self.train_pct)
                train_images = valid_images[:split_idx]
                val_images = valid_images[split_idx:]
                self.log_message.emit(f"Split: {len(train_images)} train, {len(val_images)} val")

                if Path(self.final_data_dir).exists():
                    shutil.rmtree(self.final_data_dir)

                train_img_path = str(Path(self.final_data_dir) / "train" / "images")
                train_lbl_path = str(Path(self.final_data_dir) / "train" / "labels")
                val_img_path = str(Path(self.final_data_dir) / "val" / "images")
                val_lbl_path = str(Path(self.final_data_dir) / "val" / "labels")
                for p in [train_img_path, train_lbl_path, val_img_path, val_lbl_path]:
                    Path(p).mkdir(parents=True, exist_ok=True)

                self.progress.emit("Linking files...", 50)

                def link_files(file_list, src_img, src_lbl, dst_img, dst_lbl):
                    for img_file in file_list:
                        base_name = Path(img_file).stem
                        _fast_link_or_copy(str(Path(src_img) / img_file), str(Path(dst_img) / img_file))
                        _fast_link_or_copy(str(Path(src_lbl) / (base_name + ".txt")), str(Path(dst_lbl) / (base_name + ".txt")))

                link_files(train_images, images_src, labels_src, train_img_path, train_lbl_path)
                link_files(val_images, images_src, labels_src, val_img_path, val_lbl_path)
                self.progress.emit("Files linked.", 85)

                DBG(f"Writing YAML to {self.yaml_path!r}")
                write_data_yaml(self.yaml_path, self.final_data_dir, "train/images", "val/images", classes)

                DBG(f"FolderDataPrepThread.run() complete (Layout C); emitting finished(True)")
                self.log_message.emit(f"data.yaml created at {self.yaml_path}")
                self.progress.emit("Done!", 100)
                self.finished.emit(True, self.yaml_path)

        except Exception as e:
            DBGE(f"FolderDataPrepThread.run() exception: {e}", exc_info=True)
            self.log_message.emit(f"Folder data preparation error: {e}")
            self.finished.emit(False, f"Folder data preparation failed: {e}")

    def _auto_detect_classes(self, layout_type: str, details: Dict[str, Any]) -> Optional[List[str]]:
        """Scan label files to find the highest class index and generate placeholder names."""
        label_dirs: List[str] = []
        if layout_type == "A":
            for split in ["train", "val"]:
                d = str(Path(self.folder_path) / split / "labels")
                if Path(d).is_dir():
                    label_dirs.append(d)
        elif layout_type == "B":
            for split in ["train", "val"]:
                d = str(Path(self.folder_path) / "labels" / split)
                if Path(d).is_dir():
                    label_dirs.append(d)
        elif layout_type == "C":
            label_dirs.append(details["labels_dir"])

        max_class_idx = -1
        for label_dir in label_dirs:
            for fname in os.listdir(label_dir):
                if not fname.endswith(".txt"):
                    continue
                fpath = str(Path(label_dir) / fname)
                try:
                    with open(fpath, "r", encoding="utf-8") as f:
                        for line in f:
                            parts = line.strip().split()
                            if parts:
                                idx = int(parts[0])
                                if 0 <= idx <= 10000 and idx > max_class_idx:
                                    max_class_idx = idx
                except (ValueError, IndexError):
                    continue
            if max_class_idx >= 0:
                break  # Found classes, no need to scan more dirs

        if max_class_idx < 0:
            return None

        classes = [f"class_{i}" for i in range(max_class_idx + 1)]
        self.log_message.emit(f"Auto-detected {len(classes)} classes from label files (placeholder names).")
        return classes


class DatasetAnalysisThread(QThread):
    """Scans a dataset YAML and computes statistics: image counts, label counts,
    per-class distribution, background images, and generates a pie chart."""
    finished = pyqtSignal(dict)  # results dict
    log_message = pyqtSignal(str)

    def __init__(self, yaml_path: str) -> None:
        super().__init__()
        self.yaml_path = yaml_path
        DBG(f"DatasetAnalysisThread.__init__: yaml_path={yaml_path!r}")

    def run(self) -> None:
        DBG(f"DatasetAnalysisThread.run() entered; yaml_path={self.yaml_path!r}")
        results = {
            "total_images": 0,
            "total_labels": 0,
            "total_backgrounds": 0,
            "total_objects": 0,
            "class_counts": Counter(),
            "class_names": {},
            "splits": {},
            "pie_chart_pixmap": None,
        }
        try:
            with open(self.yaml_path, "r", encoding="utf-8") as f:
                data = yaml.safe_load(f)
            DBG(f"DatasetAnalysisThread YAML loaded: keys={list(data.keys())}")

            base_path = resolve_yaml_base_path(self.yaml_path).replace("/", os.sep)
            DBG(f"DatasetAnalysisThread: resolved base_path={base_path!r}")

            names = data.get("names", {})
            if isinstance(names, list):
                results["class_names"] = {i: n for i, n in enumerate(names)}
            elif isinstance(names, dict):
                results["class_names"] = {int(k): v for k, v in names.items()}
            DBG(f"class_names loaded: {results['class_names']}")

            splits_to_scan = {}
            for split_key in ["train", "val", "test"]:
                if split_key in data:
                    rel = data[split_key].replace("/", os.sep)
                    split_path = str(Path(base_path, rel))
                    if Path(split_path).is_dir():
                        splits_to_scan[split_key] = split_path

            DBG(f"splits_to_scan: {list(splits_to_scan.keys())}")
            for split_name, img_dir in splits_to_scan.items():
                # Derive labels dir: .../images/train -> .../labels/train
                lbl_dir = img_dir.replace(f"{os.sep}images{os.sep}", f"{os.sep}labels{os.sep}")
                if lbl_dir == img_dir:
                    # Fallback: sibling labels/ folder
                    lbl_dir = str(Path(img_dir).parent / "labels")
                DBG(f"Split '{split_name}': img_dir={img_dir!r}, lbl_dir={lbl_dir!r}")

                images = [f for f in os.listdir(img_dir) if f.lower().endswith(SUPPORTED_IMG_EXTENSIONS)]
                img_count = len(images)
                DBG(f"Split '{split_name}': {img_count} images found")

                # Count label files independently from the labels directory
                lbl_count = 0
                if Path(lbl_dir).is_dir():
                    lbl_count = len([f for f in os.listdir(lbl_dir) if f.lower().endswith(".txt")])

                bg_count = 0
                split_class_counts = Counter()

                def _parse_label(img_file: str) -> Tuple[Counter, bool]:
                    """Parse a single label file; returns (class_counts_dict, is_background)."""
                    base_name = Path(img_file).stem
                    lbl_path = str(Path(lbl_dir) / (base_name + ".txt"))
                    counts: Counter = Counter()
                    if Path(lbl_path).is_file():
                        try:
                            with open(lbl_path, "r", encoding="utf-8") as lf:
                                for line in lf:
                                    parts = line.strip().split()
                                    if parts:
                                        try:
                                            cls_idx = int(parts[0])
                                            if 0 <= cls_idx <= 10000:
                                                counts[cls_idx] += 1
                                        except ValueError:
                                            pass
                        except Exception as _label_err:
                            DBG(f"_parse_label: skipping file due to read error: {_label_err}")
                        return counts, len(counts) == 0
                    return counts, True  # no label file = background

                from concurrent.futures import ThreadPoolExecutor
                with ThreadPoolExecutor(max_workers=min(8, os.cpu_count() or 4)) as pool:
                    for counts, is_bg in pool.map(_parse_label, images):
                        split_class_counts += counts
                        if is_bg:
                            bg_count += 1

                results["splits"][split_name] = {
                    "images": img_count,
                    "labels": lbl_count,
                    "backgrounds": bg_count,
                }
                results["total_images"] += img_count
                results["total_labels"] += lbl_count
                results["total_backgrounds"] += bg_count
                results["class_counts"] += split_class_counts

            results["total_objects"] = sum(results["class_counts"].values())
            DBG(f"Analysis totals: images={results['total_images']}, labels={results['total_labels']}, "
                f"backgrounds={results['total_backgrounds']}, objects={results['total_objects']}, "
                f"classes={len(results['class_counts'])}")

            # Generate pie chart
            DBG("Generating pie chart...")
            results["pie_chart_pixmap"] = self._make_pie_chart(results)
            DBG(f"Pie chart generated: {results['pie_chart_pixmap'] is not None}")

            self.log_message.emit(
                f"Dataset analysis complete: {results['total_images']} images, "
                f"{results['total_objects']} objects across {len(results['class_counts'])} classes"
            )
            DBG("DatasetAnalysisThread.run() complete; emitting finished(results)")

            self.finished.emit(results)
        except Exception as e:
            DBGE(f"DatasetAnalysisThread.run() exception: {e}", exc_info=True)
            self.log_message.emit(f"Dataset analysis error: {e}")
            self.finished.emit({})

    def _make_pie_chart(self, results: Dict[str, Any]) -> Optional[QPixmap]:
        """Render a pie chart of class distribution + backgrounds as a QPixmap."""
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        class_counts = results["class_counts"]
        class_names = results["class_names"]
        bg_count = results["total_backgrounds"]

        if not class_counts and bg_count == 0:
            return None

        labels = []
        sizes = []

        # Sort by class index
        for cls_id in sorted(class_counts.keys()):
            name = class_names.get(cls_id, f"class_{cls_id}")
            labels.append(f"{name} ({class_counts[cls_id]})")
            sizes.append(class_counts[cls_id])

        if bg_count > 0:
            labels.append(f"background ({bg_count})")
            sizes.append(bg_count)

        fig, ax = plt.subplots(figsize=(5, 4), dpi=100)
        fig.patch.set_facecolor("#353746")

        wedges, texts, autotexts = ax.pie(
            sizes,
            labels=None,
            autopct=lambda pct: f"{pct:.1f}%" if pct > 3 else "",
            startangle=90,
            pctdistance=0.80,
        )

        for t in autotexts:
            t.set_color("white")
            t.set_fontsize(8)

        ax.legend(
            wedges, labels,
            loc="center left",
            bbox_to_anchor=(1.0, 0.5),
            fontsize=8,
            frameon=False,
            labelcolor="white",
        )
        ax.set_title("Label Distribution", color="white", fontsize=11, pad=10)

        fig.tight_layout()

        buf = io.BytesIO()
        fig.savefig(buf, format="png", facecolor=fig.get_facecolor(), bbox_inches="tight")
        plt.close(fig)
        buf.seek(0)

        qimg = QImage()
        qimg.loadFromData(buf.getvalue())
        return QPixmap.fromImage(qimg)


class AugmentationScanThread(QThread):
    """Deep-scans every image in the dataset to recommend optimal augmentation settings."""
    progress = pyqtSignal(str, int)  # message, percent
    finished = pyqtSignal(dict)  # recommended settings
    log_message = pyqtSignal(str)

    def __init__(self, yaml_path: str) -> None:
        super().__init__()
        self.yaml_path = yaml_path
        DBG(f"AugmentationScanThread.__init__: yaml_path={yaml_path!r}")

    def run(self) -> None:
        DBG(f"AugmentationScanThread.run() entered; yaml_path={self.yaml_path!r}")
        import cv2
        import numpy as np
        recommendations = {}
        try:
            with open(self.yaml_path, "r", encoding="utf-8") as f:
                data = yaml.safe_load(f)
            DBG(f"AugScan YAML loaded: keys={list(data.keys())}")

            base_path = resolve_yaml_base_path(self.yaml_path).replace("/", os.sep)
            DBG(f"AugScan: base_path={base_path!r}")

            # Collect all training image paths
            train_rel = data.get("train", "").replace("/", os.sep)
            train_dir = str(Path(base_path, train_rel))
            lbl_dir = train_dir.replace(f"{os.sep}images{os.sep}", f"{os.sep}labels{os.sep}")
            if lbl_dir == train_dir:
                lbl_dir = str(Path(train_dir).parent / "labels")
            DBG(f"AugScan: train_dir={train_dir!r}, lbl_dir={lbl_dir!r}")

            if not Path(train_dir).is_dir():
                DBGW(f"AugScan: train_dir not found: {train_dir!r}")
                self.log_message.emit(f"Train directory not found: {train_dir}")
                self.finished.emit(recommendations)
                return

            all_images = [f for f in os.listdir(train_dir) if f.lower().endswith(SUPPORTED_IMG_EXTENSIONS)]
            total = len(all_images)
            DBG(f"AugScan: {total} images to scan in {train_dir!r}")
            if total == 0:
                self.log_message.emit("No images found in training set.")
                self.finished.emit(recommendations)
                return

            sample = all_images
            self.log_message.emit(f"Scanning all {total} images...")

            # Metrics to collect
            brightnesses = []
            contrasts = []
            aspect_ratios = []
            widths = []
            heights = []
            obj_sizes_rel = []      # object area as fraction of image area
            obj_centers_x = []      # normalized x centers
            obj_centers_y = []      # normalized y centers
            objs_per_image = []
            class_counts = Counter()
            has_small_objects = 0
            has_large_objects = 0

            names = data.get("names", {})
            if isinstance(names, list):
                names = {i: n for i, n in enumerate(names)}
            nc = len(names) if names else data.get("nc", 0)

            for idx, img_file in enumerate(sample):
                if idx % 100 == 0:
                    pct = int((idx / len(sample)) * 90)
                    self.progress.emit(f"Scanning image {idx+1}/{len(sample)}...", pct)

                img_path = str(Path(train_dir) / img_file)
                try:
                    # Read at 1/8 resolution for speed — sufficient for brightness/contrast stats
                    img = cv2.imread(img_path, cv2.IMREAD_REDUCED_COLOR_8)
                    if img is None:
                        continue
                    # Get true dimensions from header without full decode
                    h_small, w_small = img.shape[:2]
                    w, h = w_small * 8, h_small * 8
                    widths.append(w)
                    heights.append(h)
                    aspect_ratios.append(w / max(h, 1))

                    # Brightness & contrast from downscaled grayscale
                    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
                    brightnesses.append(float(np.mean(gray)))
                    contrasts.append(float(np.std(gray)))

                    # Parse labels
                    base_name = Path(img_file).stem
                    lbl_path = str(Path(lbl_dir) / (base_name + ".txt"))
                    n_objs = 0
                    if Path(lbl_path).is_file():
                        with open(lbl_path, "r", encoding="utf-8") as lf:
                            for line in lf:
                                parts = line.strip().split()
                                if len(parts) >= 5:
                                    try:
                                        cls_id = int(parts[0])
                                        if cls_id < 0 or cls_id > 10000:
                                            continue
                                        cx, cy, bw, bh = float(parts[1]), float(parts[2]), float(parts[3]), float(parts[4])
                                        if not (0.0 <= cx <= 1.0 and 0.0 <= cy <= 1.0 and 0.0 <= bw <= 1.0 and 0.0 <= bh <= 1.0):
                                            continue
                                        class_counts[cls_id] += 1
                                        obj_centers_x.append(cx)
                                        obj_centers_y.append(cy)
                                        area = bw * bh
                                        obj_sizes_rel.append(area)
                                        if area < 0.01:
                                            has_small_objects += 1
                                        if area > 0.25:
                                            has_large_objects += 1
                                        n_objs += 1
                                    except ValueError:
                                        pass
                    objs_per_image.append(n_objs)
                except Exception as _scan_err:
                    DBG(f"AugmentationScan: skipping image due to error: {_scan_err}")
                    continue

            self.progress.emit("Computing recommendations...", 92)

            # --- Compute recommendations ---
            n = len(brightnesses)
            if n == 0:
                self.finished.emit(recommendations)
                return

            avg_brightness = np.mean(brightnesses)
            std_brightness = np.std(brightnesses)
            avg_contrast = np.mean(contrasts)
            std_contrast = np.std(contrasts)
            avg_aspect = np.mean(aspect_ratios)
            std_aspect = np.std(aspect_ratios)
            avg_objs = np.mean(objs_per_image)
            total_objs = sum(objs_per_image)

            # Class imbalance ratio
            if class_counts:
                counts = list(class_counts.values())
                imbalance_ratio = max(counts) / max(min(counts), 1)
            else:
                imbalance_ratio = 1.0

            small_obj_frac = has_small_objects / max(total_objs, 1)
            large_obj_frac = has_large_objects / max(total_objs, 1)

            # Spatial bias: how centered are objects?
            if obj_centers_x:
                cx_std = np.std(obj_centers_x)
                cy_std = np.std(obj_centers_y)
                spatial_bias = 1.0 - min(cx_std + cy_std, 1.0)  # higher = more clustered
            else:
                spatial_bias = 0.0

            # --- HSV ---
            # High brightness variance -> less HSV-V augmentation needed
            # Low brightness variance -> more needed to generalize
            recommendations["hsv_h"] = round(min(0.015 + (0.005 if std_brightness < 30 else 0), 0.03), 4)
            recommendations["hsv_s"] = round(min(0.5 + (0.2 if std_contrast < 30 else 0), 0.7), 2)
            recommendations["hsv_v"] = round(min(0.3 + (0.15 if std_brightness < 40 else 0), 0.5), 2)

            # --- Geometric ---
            # Varied aspect ratios -> less rotation needed; uniform -> more helps
            recommendations["degrees"] = round(min(5.0 + (5.0 if std_aspect < 0.2 else 0) + (5.0 if small_obj_frac < 0.3 else 0), 15.0), 1)
            # Spatial bias -> more translate
            recommendations["translate"] = round(min(0.1 + (0.05 if spatial_bias > 0.3 else 0), 0.2), 2)
            # Scale: small objects -> more scale variation
            recommendations["scale"] = round(min(0.3 + (0.2 if small_obj_frac > 0.3 else 0), 0.5), 2)
            recommendations["shear"] = round(min(2.0 + (2.0 if std_aspect > 0.3 else 0), 5.0), 1)
            recommendations["perspective"] = round(0.0005 if small_obj_frac < 0.5 else 0.0002, 5)

            # --- Flips ---
            recommendations["fliplr"] = 0.5  # almost always beneficial
            # flipud only if objects aren't orientation-sensitive (hard to auto-detect, keep conservative)
            recommendations["flipud"] = 0.0

            # --- Mosaic / Mixup / Copy-Paste ---
            # More objects per image or high imbalance -> mosaic helps
            recommendations["mosaic"] = round(min(0.5 + (0.3 if avg_objs > 3 else 0) + (0.2 if imbalance_ratio > 5 else 0), 1.0), 2)
            # Mixup: moderate, higher if class imbalance
            recommendations["mixup"] = round(min(0.1 + (0.1 if imbalance_ratio > 5 else 0), 0.3), 2)
            # Copy-paste: beneficial for segmentation or when class imbalance is high
            recommendations["copy_paste"] = round(min(0.1 + (0.2 if imbalance_ratio > 10 else 0), 0.3), 2)

            # --- Erasing ---
            recommendations["erasing"] = round(min(0.2 + (0.2 if avg_objs > 5 else 0), 0.4), 2)

            # --- Crop fraction ---
            recommendations["crop_fraction"] = round(max(0.5, 1.0 - (0.2 if small_obj_frac > 0.3 else 0)), 2)

            # Attach scan summary for logging
            recommendations["_scan_summary"] = {
                "images_scanned": total,
                "avg_brightness": round(avg_brightness, 1),
                "std_brightness": round(std_brightness, 1),
                "avg_contrast": round(avg_contrast, 1),
                "avg_aspect_ratio": round(avg_aspect, 2),
                "avg_objects_per_image": round(avg_objs, 1),
                "class_imbalance_ratio": round(imbalance_ratio, 1),
                "small_object_fraction": round(small_obj_frac, 3),
                "large_object_fraction": round(large_obj_frac, 3),
                "spatial_bias": round(spatial_bias, 2),
            }

            self.progress.emit("Scan complete!", 100)
            DBG(f"AugScan recommendations: {recommendations}")
            self.log_message.emit(
                f"Deep scan complete: {len(sample)} images analyzed. "
                f"Avg brightness={avg_brightness:.0f}, contrast={avg_contrast:.0f}, "
                f"aspect={avg_aspect:.2f}, objs/img={avg_objs:.1f}, "
                f"imbalance={imbalance_ratio:.1f}x, small_obj={small_obj_frac:.1%}"
            )
            DBG("AugmentationScanThread.run() complete; emitting finished(recommendations)")
            self.finished.emit(recommendations)
        except Exception as e:
            DBGE(f"AugmentationScanThread.run() exception: {e}", exc_info=True)
            self.log_message.emit(f"Augmentation scan error: {e}")
            self.finished.emit({})


class TrainThread(QThread):
    progress_update = pyqtSignal(str)
    # epoch_current (1-based), epoch_total, elapsed_seconds, eta_seconds
    epoch_progress = pyqtSignal(int, int, float, float)
    finished = pyqtSignal(bool, str)

    def __init__(self, model_name: str, data_yaml: Optional[str], device: str, project_name: str, train_params: Optional[Dict[str, Any]] = None, aug_params: Optional[Dict[str, Any]] = None, output_dir: Optional[str] = None, resume_checkpoint: Optional[str] = None) -> None:
        super().__init__()
        self.model_name = model_name
        self.data_yaml = data_yaml
        self.device = device
        self.project_name = project_name
        self._train_start_time = None
        self._epoch_timestamps: List[float] = []  # timestamps at end of each epoch for rolling ETA
        DBG(f"TrainThread.__init__: model_name={model_name!r}, data_yaml={data_yaml!r}, "
            f"device={device!r}, project_name={project_name!r}, "
            f"train_params={train_params}, aug_params={aug_params}, "
            f"output_dir={output_dir!r}, resume_checkpoint={resume_checkpoint!r}")
        self.run_name = "train_custom"
        self.train_params = train_params or {}
        self.aug_params = aug_params or {}
        self.output_dir = output_dir or str(_APP_DIR / "trained_models_gui")
        self.resume_checkpoint = resume_checkpoint  # Path to last.pt for resume
        # Pause support
        self._pause_event = threading.Event()
        self._pause_event.set()  # Start unpaused
        self._paused = False
        self._total_paused = 0  # accumulated seconds spent paused
        # Stop support
        self._stop_requested = False
        # Exposed for UI to find latest checkpoint
        self.train_run_dir = None

    def pause(self) -> None:
        """Pause training after the current epoch finishes."""
        DBG("TrainThread.pause() called; clearing _pause_event")
        self._paused = True
        self._pause_event.clear()
        DBG("Emitting progress_update: Training paused")
        self.progress_update.emit("Training paused. Will pause after current epoch completes.")

    def resume(self) -> None:
        """Resume paused training."""
        DBG("TrainThread.resume() called; setting _pause_event")
        self._paused = False
        self._pause_event.set()
        DBG("Emitting progress_update: Training resumed")
        self.progress_update.emit("Training resumed.")

    def stop(self) -> None:
        """Request a full stop after the current epoch finishes."""
        DBG("TrainThread.stop() called; setting _stop_requested=True")
        self._stop_requested = True
        # Unblock pause wait so the callback can proceed to the stop check
        self._pause_event.set()
        # Also signal the trainer directly so Ultralytics stops cleanly
        # even if it absorbs the KeyboardInterrupt internally
        trainer = getattr(self, '_trainer_ref', None)
        if trainer is not None:
            try:
                trainer.stop = True
                DBG("trainer.stop set to True via _trainer_ref")
            except Exception as e:
                DBGW(f"Could not set trainer.stop: {e}")
        DBG("Emitting progress_update: Stop requested")
        self.progress_update.emit("Stop requested. Training will stop after current epoch completes.")

    def force_stop(self) -> None:
        """Force-stop training. Uses cooperative signals instead of thread termination."""
        DBG("TrainThread.force_stop() called; cooperative force-stop")
        self._stop_requested = True
        self._pause_event.set()
        # Signal Ultralytics trainer directly
        trainer = getattr(self, '_trainer_ref', None)
        if trainer is not None:
            try:
                trainer.stop = True
            except Exception as e:
                DBGW(f"Could not set trainer.stop in force_stop: {e}")
        # Wait for thread to finish cooperatively
        if not self.wait(10000):
            DBGW("TrainThread did not stop within 10s timeout")
            self.progress_update.emit("Training force-stop timed out. The process may still be running.")
            self.finished.emit(False, "Training force-stop timed out.")
            return
        self.progress_update.emit("Training force-stopped.")
        self.finished.emit(False, "Training force-stopped by user.")

    def _make_epoch_callback(self, label: str):
        """Return an on_train_epoch_end callback with progress/pause/stop logic."""
        def _on_epoch_end(trainer):
            now = time.time()
            self._epoch_timestamps.append(now)
            epoch_current = trainer.epoch + 1
            epoch_total = trainer.epochs
            elapsed = now - self._train_start_time - self._total_paused
            remaining = epoch_total - epoch_current
            ts = self._epoch_timestamps
            window = min(len(ts) - 1, 5)
            if window > 0:
                recent_elapsed = ts[-1] - ts[-1 - window]
                avg_per_epoch = recent_elapsed / window
                eta = avg_per_epoch * remaining
            else:
                eta = 0.0
            DBG(f"[{label}] epoch_end callback: epoch={epoch_current}/{epoch_total}, "
                f"elapsed={elapsed:.1f}s, eta={eta:.1f}s, paused_total={self._total_paused:.1f}s")
            self.epoch_progress.emit(epoch_current, epoch_total, elapsed, eta)
            wait_start = time.time()
            self._pause_event.wait()
            paused_dur = time.time() - wait_start
            if paused_dur > 1.0:
                DBG(f"[{label}] Paused for {paused_dur:.1f}s; adjusting timestamps")
                self._total_paused += paused_dur
                self._epoch_timestamps[-1] += paused_dur
            if self._stop_requested:
                DBG(f"[{label}] Stop requested; raising KeyboardInterrupt")
                raise KeyboardInterrupt("Training stopped by user.")
        return _on_epoch_end

    def run(self) -> None:
        DBG("TrainThread.run() entered")
        try:
            # --- Resume from checkpoint ---
            if self.resume_checkpoint:
                DBG(f"Resume mode: checkpoint={self.resume_checkpoint!r}")
                self.progress_update.emit(f"Resuming training from checkpoint: {self.resume_checkpoint}")
                model = YOLO(self.resume_checkpoint)
                self._task_type = getattr(model, 'task', 'detect')
                DBG(f"YOLO model loaded from checkpoint: {self.resume_checkpoint!r}, task={self._task_type!r}")

                # Register epoch callback for progress + pause
                self._train_start_time = time.time()
                self._epoch_timestamps = [self._train_start_time]
                model.add_callback("on_train_epoch_end", self._make_epoch_callback("RESUME"))

                # Capture the actual save_dir from the trainer once training starts
                def _on_train_start(trainer):
                    self.train_run_dir = str(trainer.save_dir)
                    self._trainer_ref = trainer
                    DBG(f"[RESUME] on_train_start: save_dir={self.train_run_dir!r}")
                model.add_callback("on_train_start", _on_train_start)

                DBG("[RESUME] Calling model.train(resume=True)")
                results = model.train(resume=True)
                DBG("[RESUME] model.train(resume=True) returned")

            else:
                # --- Fresh training ---
                DBG(f"Fresh training mode: model_name={self.model_name!r}")
                is_yaml = self.model_name.endswith(".yaml")
                if is_yaml:
                    DBG(f"Model is YAML config; training from scratch")
                    self.progress_update.emit(
                        f"Building model from config: {self.model_name} (training from scratch, no pretrained weights)"
                    )
                elif not Path(self.model_name).exists():
                    DBG(f"Model not found locally; will download: {self.model_name!r}")
                    self.progress_update.emit(
                        f"Model {self.model_name} not found locally, downloading from Ultralytics..."
                    )
                else:
                    DBG(f"Loading existing model from disk: {self.model_name!r}")
                    self.progress_update.emit(
                        f"Loading model: {self.model_name}"
                    )
                model = YOLO(self.model_name)
                self._task_type = getattr(model, 'task', 'detect')
                DBG(f"YOLO model loaded: {self.model_name!r}, task={self._task_type!r}")
                self.progress_update.emit("Model ready.")

                device_arg = self.device if self.device not in ["cpu", None] else "cpu"
                if "cuda" in device_arg:
                    device_arg = device_arg.split(":")[-1]
                DBG(f"Resolved device_arg={device_arg!r} from self.device={self.device!r}")

                self.progress_update.emit(f"Device: {device_arg}")
                self.progress_update.emit(f"Training params: {self.train_params}")
                if self.aug_params:
                    self.progress_update.emit(f"Augmentations: {self.aug_params}")

                # Ultralytics creates: RUNS_DIR/task/project/name (with increment)
                # We can't predict the exact path, so we use exist_ok=False
                # and capture the real save_dir via on_train_start callback.

                # Use output_dir/project_name as the Ultralytics project path
                # so runs land inside the user's chosen output folder.
                project_path = str(Path(self.output_dir) / self.project_name)
                train_kwargs = {
                    "data": self.data_yaml,
                    "device": device_arg,
                    "project": project_path,
                    "name": self.run_name,
                    "exist_ok": False,
                }
                # Merge training params (epochs, imgsz, batch, lr, warmup, etc.)
                train_kwargs.update(self.train_params)
                # Merge augmentation params
                train_kwargs.update(self.aug_params)

                # If auto batch was requested, probe VRAM ourselves and cap.
                # Passing the capped value instead of -1 avoids Ultralytics choosing
                # an excessively large batch that hurts model quality.
                if train_kwargs.get("batch") == -1:
                    try:
                        from ultralytics.utils.autobatch import autobatch as _autobatch
                        imgsz = train_kwargs.get("imgsz", 640)
                        amp = train_kwargs.get("amp", True)
                        probed = int(_autobatch(model.model, imgsz=imgsz, fraction=_AUTO_BATCH_FRACTION))
                        capped = min(probed, _AUTO_BATCH_CAP)
                        DBG(f"Auto batch: probed={probed}, cap={_AUTO_BATCH_CAP}, using={capped}")
                        if probed > _AUTO_BATCH_CAP:
                            self.progress_update.emit(
                                f"Auto batch: GPU optimal={probed}, capped at {_AUTO_BATCH_CAP} "
                                f"for best model quality."
                            )
                        else:
                            self.progress_update.emit(f"Auto batch resolved to {capped}.")
                        train_kwargs["batch"] = capped
                    except Exception as _ab_err:
                        DBGW(f"Auto batch probe failed ({_ab_err}); falling back to batch={_AUTO_BATCH_FALLBACK}")
                        self.progress_update.emit(
                            f"Auto batch probe failed — using batch={_AUTO_BATCH_FALLBACK} as fallback."
                        )
                        train_kwargs["batch"] = _AUTO_BATCH_FALLBACK

                DBG(f"Final train_kwargs (keys): {list(train_kwargs.keys())}")
                DBG(f"Full train_kwargs: {train_kwargs}")

                # Register callback to track epoch progress and support pause
                self._train_start_time = time.time()
                self._epoch_timestamps = [self._train_start_time]
                model.add_callback("on_train_epoch_end", self._make_epoch_callback("FRESH"))

                # Capture the actual save_dir from the trainer once training starts
                def _on_train_start(trainer):
                    self.train_run_dir = str(trainer.save_dir)
                    self._trainer_ref = trainer
                    DBG(f"[FRESH] on_train_start: save_dir={self.train_run_dir!r}")
                model.add_callback("on_train_start", _on_train_start)

                DBG(f"[FRESH] Calling model.train(**train_kwargs)")
                results = model.train(**train_kwargs)
                DBG(f"[FRESH] model.train() returned")

            latest_train_dir = self.train_run_dir
            DBG(f"latest_train_dir={latest_train_dir!r}")
            self.progress_update.emit(f"Training run directory: {latest_train_dir}")
            if not latest_train_dir or not Path(latest_train_dir).exists():
                self.progress_update.emit(f"Run directory not found, searching for fallback...")
                # Fallback: search under output_dir/project_name first, then RUNS_DIR
                try:
                    # Primary: search where we told Ultralytics to save
                    search_base = str(Path(self.output_dir) / self.project_name)
                    search_pattern = str(Path(search_base) / (self.run_name + "*"))
                    self.progress_update.emit(f"Searching: {search_pattern}")
                    train_dirs = glob.glob(search_pattern)

                    # Secondary: search Ultralytics default RUNS_DIR
                    if not train_dirs:
                        from ultralytics.utils import RUNS_DIR
                        task_type = getattr(self, '_task_type', "detect" if "seg" not in self.model_name.lower() else "segment")
                        search_base = str(Path(str(RUNS_DIR)) / task_type / self.project_name)
                        search_pattern = str(Path(search_base) / (self.run_name + "*"))
                        self.progress_update.emit(f"Searching fallback: {search_pattern}")
                        train_dirs = glob.glob(search_pattern)

                    if train_dirs:
                        latest_train_dir = max(train_dirs, key=os.path.getctime)
                        self.progress_update.emit(f"Found fallback: {latest_train_dir}")
                except Exception as _fallback_err:
                    DBGE(f"Fallback run dir search failed: {_fallback_err}", exc_info=True)
                if not latest_train_dir or not Path(str(latest_train_dir)).exists():
                    self.finished.emit(False, "Could not find training results directory.")
                    return

            weights_dir = str(Path(latest_train_dir) / "weights")
            best_pt = str(Path(weights_dir) / "best.pt")
            last_pt = str(Path(weights_dir) / "last.pt")

            # Prefer best.pt, fall back to last.pt
            source_pt = None
            if Path(best_pt).exists():
                source_pt = best_pt
                DBG(f"Using best.pt: {best_pt!r}")
            elif Path(last_pt).exists():
                source_pt = last_pt
                DBGW(f"best.pt not found; falling back to last.pt: {last_pt!r}")
                self.progress_update.emit("best.pt not found, using last.pt instead.")
            else:
                DBGW(f"Neither best.pt nor last.pt found in {weights_dir!r}")

            if source_pt:
                output_model_dir = self.output_dir
                Path(output_model_dir).mkdir(parents=True, exist_ok=True)

                base_model_name = Path(self.model_name).stem
                timestamp = time.strftime("%Y%m%d_%H%M%S")
                which = "best" if source_pt == best_pt else "last"
                final_model_name = f"{self.project_name}_{base_model_name}_{which}_{timestamp}.pt"
                final_model_path = str(Path(output_model_dir) / final_model_name)
                DBG(f"Copying {source_pt!r} -> {final_model_path!r}")

                shutil.copy(source_pt, final_model_path)
                DBG(f"Model copied; emitting finished(True, {final_model_path!r})")
                self.progress_update.emit(
                    f"Training finished. Model ({which}.pt) saved to {final_model_path}"
                )
                self.finished.emit(True, str(Path(final_model_path).resolve()))
            else:
                self.progress_update.emit(
                    f"Training completed, but no .pt weights found in {weights_dir}"
                )
                self.finished.emit(
                    False,
                    f"Training completed, but no .pt weights found in {weights_dir}",
                )

        except KeyboardInterrupt:
            DBG("TrainThread.run(): KeyboardInterrupt caught (user stop)")
            self.progress_update.emit("Training stopped by user.")
            self.finished.emit(False, "Training stopped by user.")
        except Exception as e:
            DBGE(f"TrainThread.run() exception: {e}", exc_info=True)
            tb = traceback.format_exc()
            # Detect Windows paging file / virtual memory exhaustion
            err_str = f"{e}\n{tb}"
            if "1455" in err_str or "paging file" in err_str.lower():
                workers = self.train_params.get("workers", "unknown")
                friendly = (
                    "Training failed: Windows ran out of virtual memory.\n\n"
                    "Each DataLoader worker spawns a separate process that loads "
                    "PyTorch + CUDA libraries (~2-3 GB each). "
                    f"With workers={workers}, the system couldn't allocate enough memory.\n\n"
                    "How to fix:\n"
                    "  1. Reduce 'Workers' to 2 (or 0) in training settings and retry.\n"
                    "  2. Increase your Windows paging file:\n"
                    "     Win+R → sysdm.cpl → Advanced → Performance Settings →\n"
                    "     Advanced → Virtual Memory → Change → set to 16-32 GB.\n"
                    "  3. Close other memory-heavy applications before training."
                )
                self.progress_update.emit(friendly)
                self.finished.emit(False, friendly)
            else:
                self.progress_update.emit(f"Training error: {e}\n{tb}")
                self.finished.emit(False, f"Training failed: {e}")


class KDDetectionTrainer:
    """
    Factory that produces a custom Ultralytics DetectionTrainer subclass
    with response-based knowledge distillation loss.

    Usage:
        TrainerCls = KDDetectionTrainer.make(teacher_nn, temperature=4.0, alpha=0.5)
        student.train(trainer=TrainerCls, ...)
    """

    @staticmethod
    def make(teacher_nn, temperature: float = 4.0, alpha: float = 0.5):
        """
        Returns a DetectionTrainer subclass with the teacher model baked in.
        teacher_nn: the teacher's raw nn.Module (model.model), already on device,
                    set to train mode with all params frozen.
        temperature: softmax temperature for soft targets (higher = softer).
        alpha: weight of KD loss vs detection loss (0=pure detection, 1=pure KD).
        """
        try:
            import torch.nn.functional as F
            from ultralytics.models.yolo.detect.train import DetectionTrainer
        except ImportError as e:
            raise ImportError(f"Ultralytics DetectionTrainer not available: {e}")

        _teacher_nn = teacher_nn
        _T = temperature
        _alpha = alpha

        class _KDDetectionTrainer(DetectionTrainer):
            _kd_fail_lock = threading.Lock()
            _kd_fail_count: int = 0  # rate-limit terminal warnings for repeated failures

            def loss(self, batch, preds=None):
                if preds is None:
                    preds = self.model(batch["img"])
                det_loss, loss_items = self.criterion(preds, batch)

                if _teacher_nn is None or _alpha == 0.0:
                    return det_loss, loss_items

                try:
                    with torch.no_grad():
                        t_preds = _teacher_nn(batch["img"])

                    kd_loss = _KDDetectionTrainer._kd_loss(preds, t_preds, _T,
                                                            self.model)
                    combined = (1.0 - _alpha) * det_loss + _alpha * kd_loss
                    return combined, loss_items
                except Exception as _kd_err:
                    with _KDDetectionTrainer._kd_fail_lock:
                        _KDDetectionTrainer._kd_fail_count += 1
                        n = _KDDetectionTrainer._kd_fail_count
                    if n <= 3:
                        DBGW(
                            f"KD loss failed (#{n}), falling back to pure detection loss: {_kd_err}"
                        )
                    elif n == 4:
                        DBGW(
                            "KD loss is consistently failing — distillation has NO effect. "
                            "Check that teacher and student share the same YOLO architecture family. "
                            "(Further KD failure warnings suppressed.)"
                        )
                    return det_loss, loss_items

            @staticmethod
            def _kd_loss(s_preds, t_preds, T: float, student_model) -> "torch.Tensor":
                import torch.nn.functional as F

                # Ultralytics train-mode output is (inference_out, train_out)
                # train_out is a list of tensors, one per detection scale
                s_list = s_preds[1] if (isinstance(s_preds, (list, tuple))
                                        and len(s_preds) == 2
                                        and isinstance(s_preds[1], (list, tuple))) else s_preds
                t_list = t_preds[1] if (isinstance(t_preds, (list, tuple))
                                        and len(t_preds) == 2
                                        and isinstance(t_preds[1], (list, tuple))) else t_preds

                if not isinstance(s_list, (list, tuple)):
                    s_list = [s_list]
                    t_list = [t_list]

                # Resolve nc (number of classes)
                nc = getattr(student_model, "nc", None)
                if nc is None:
                    # fallback: infer from first tensor (DFL format: 4*reg_max + nc channels)
                    nc = s_list[0].shape[1] - 64 if s_list[0].shape[1] > 64 else s_list[0].shape[1]

                device = s_list[0].device
                total_kd = torch.tensor(0.0, device=device)
                count = 0

                for s, t in zip(s_list, t_list):
                    if s.shape != t.shape or s.shape[1] < nc:
                        continue

                    # Class logits are the last nc channels: (B, nc, H, W)
                    s_cls = s[:, -nc:].flatten(2).permute(0, 2, 1)  # (B, H*W, nc)
                    t_cls = t[:, -nc:].flatten(2).permute(0, 2, 1)

                    B, N, C = s_cls.shape
                    s_cls = s_cls.reshape(-1, C)  # (B*H*W, nc)
                    t_cls = t_cls.reshape(-1, C)

                    s_log_soft = F.log_softmax(s_cls / T, dim=1)
                    t_soft = F.softmax(t_cls / T, dim=1)

                    # KL divergence scaled by T^2 to preserve gradient magnitudes
                    kd = F.kl_div(s_log_soft, t_soft, reduction="batchmean") * (T ** 2)
                    total_kd = total_kd + kd
                    count += 1

                if count == 0:
                    raise RuntimeError(
                        "KD loss: no compatible scale tensors matched between teacher and student. "
                        "Verify both models are from the same YOLO architecture family (e.g. both YOLO11)."
                    )
                return total_kd / count

        return _KDDetectionTrainer


class DistillationThread(QThread):
    """True knowledge distillation: student trains on original dataset with KD loss against teacher."""
    progress_update = pyqtSignal(str)
    finished = pyqtSignal(bool, str)

    def __init__(
        self,
        teacher_path: str,
        student_model: str,
        data_yaml: str,
        device: str,
        output_dir: str,
        kd_temperature: float = 4.0,
        kd_alpha: float = 0.5,
        epochs: int = 100,
        imgsz: int = 640,
        batch: int = 16,
        amp: bool = True,
        train_params: dict = None,
    ) -> None:
        super().__init__()
        self.teacher_path = teacher_path
        self.student_model = student_model
        self.data_yaml = data_yaml
        self.device = device
        self.output_dir = output_dir
        self.kd_temperature = kd_temperature
        self.kd_alpha = kd_alpha
        self.epochs = epochs
        self.imgsz = imgsz
        self.batch = batch
        self.amp = amp
        self.train_params = train_params or {}
        self._stop_requested = False
        self._trainer_ref = None
        self._train_start_time = 0.0
        DBG(
            f"DistillationThread.__init__: teacher={teacher_path!r}, student={student_model!r}, "
            f"data_yaml={data_yaml!r}, device={device!r}, epochs={epochs}, "
            f"imgsz={imgsz}, batch={batch}, output_dir={output_dir!r}, "
            f"kd_temperature={kd_temperature}, kd_alpha={kd_alpha}, amp={amp}"
        )

    def stop(self) -> None:
        """Request a graceful stop of the distillation thread."""
        self._stop_requested = True
        if self._trainer_ref is not None:
            try:
                self._trainer_ref.stop = True
            except Exception:
                pass

    def run(self) -> None:
        DBG("DistillationThread.run() entered")
        try:
            # ── Step 1: Validate inputs immediately (fail fast) ──────────────────
            self.progress_update.emit("Validating inputs...")

            if not Path(self.teacher_path).is_file():
                self.finished.emit(False, f"Teacher model not found: {self.teacher_path}")
                return
            if not Path(self.data_yaml).is_file():
                self.finished.emit(False, f"Dataset YAML not found: {self.data_yaml}")
                return

            output_dir = Path(self.output_dir)
            try:
                output_dir.mkdir(parents=True, exist_ok=True)
            except Exception as e:
                self.finished.emit(False, f"Cannot create output directory: {e}")
                return

            # ── Step 2: Load teacher model ────────────────────────────────────────
            self.progress_update.emit(f"Loading teacher model: {Path(self.teacher_path).name}...")
            teacher = YOLO(self.teacher_path)
            DBG(f"Teacher loaded: task={getattr(teacher, 'task', 'unknown')}")

            if getattr(teacher, 'task', 'detect') != 'detect':
                self.finished.emit(False,
                    "Teacher model is not a detection model. "
                    "Only detection models are supported for distillation.")
                return

            teacher_names = getattr(teacher.model, 'names', None) or {}
            teacher_nc = len(teacher_names)
            if teacher_nc == 0:
                self.finished.emit(False, "Teacher model has no class names. Cannot validate compatibility.")
                return

            # ── Step 3: Load student model (fail fast before any heavy work) ──────
            self.progress_update.emit(f"Loading student model: {Path(self.student_model).name}...")
            try:
                student = YOLO(self.student_model)
                DBG(f"Student loaded: task={getattr(student, 'task', 'unknown')}")
            except Exception as e:
                self.finished.emit(False, f"Failed to load student model: {e}")
                return

            # ── Step 4: Validate class compatibility ──────────────────────────────
            self.progress_update.emit("Validating class compatibility...")
            try:
                with open(self.data_yaml, "r", encoding="utf-8") as f:
                    data_cfg = yaml.safe_load(f)
            except Exception as e:
                self.finished.emit(False, f"Failed to read dataset YAML: {e}")
                return

            dataset_names = data_cfg.get("names", {})
            if isinstance(dataset_names, list):
                dataset_names = {i: n for i, n in enumerate(dataset_names)}
            dataset_nc = data_cfg.get("nc", len(dataset_names))

            if teacher_nc != dataset_nc:
                self.finished.emit(False,
                    f"Class count mismatch: teacher has {teacher_nc} classes, "
                    f"dataset has {dataset_nc} classes. "
                    f"Teacher must be trained on the same classes as your dataset.")
                return

            # Check class names match (warn but don't fail on name differences)
            teacher_name_set = set(teacher_names.values()) if isinstance(teacher_names, dict) else set(teacher_names)
            dataset_name_set = set(dataset_names.values())
            if teacher_name_set != dataset_name_set:
                self.progress_update.emit(
                    f"WARNING: Teacher class names differ from dataset class names. "
                    f"Teacher: {sorted(teacher_name_set)} | "
                    f"Dataset: {sorted(dataset_name_set)}. "
                    f"Proceeding — ensure class IDs are correctly aligned."
                )
                DBGW(f"Class name mismatch: teacher={teacher_name_set}, dataset={dataset_name_set}")

            # ── Step 5: Prepare teacher nn.Module for KD ──────────────────────────
            self.progress_update.emit("Preparing teacher for knowledge distillation...")
            device_arg = self.device if self.device not in ["cpu", None] else "cpu"
            if ":" in device_arg:
                # Strip "cuda:" prefix: "cuda:0" → "0", "cuda:0,1" → "0,1"
                device_arg = device_arg.split(":", 1)[1]

            # Teacher must sit on a single device — use only the first if multi-GPU specified
            first_device_str = device_arg.split(",")[0].strip()
            try:
                teacher_device = torch.device(
                    f"cuda:{first_device_str}" if first_device_str.isdigit() else first_device_str
                )
            except Exception:
                teacher_device = torch.device("cpu")

            teacher_nn = teacher.model
            teacher_nn = teacher_nn.to(teacher_device)
            teacher_nn.train()  # train mode so output format matches student (raw logits per scale)
            # Freeze BatchNorm running stats so they don't drift from trained values during KD
            for _m in teacher_nn.modules():
                if isinstance(_m, (torch.nn.BatchNorm2d, torch.nn.BatchNorm1d)):
                    _m.eval()
            for p in teacher_nn.parameters():
                p.requires_grad_(False)  # frozen — no gradients computed
            DBG(f"Teacher nn.Module on device={teacher_device}, BN frozen in eval, params frozen")

            # ── Step 5b: Resolve batch size (probe AFTER teacher is on GPU) ────────
            # Probing here means the teacher's VRAM usage is already deducted, so the
            # probe reflects the memory truly available for student training.
            if self.batch == -1:
                self.progress_update.emit(
                    f"Probing optimal batch size with teacher on GPU (cap={_AUTO_BATCH_CAP})..."
                )
                try:
                    from ultralytics.utils.autobatch import autobatch as _autobatch
                    probed = int(_autobatch(student.model, imgsz=self.imgsz, fraction=_AUTO_BATCH_FRACTION))
                    resolved_batch = min(probed, _AUTO_BATCH_CAP)
                    if probed > _AUTO_BATCH_CAP:
                        self.progress_update.emit(
                            f"Auto batch: GPU optimal={probed}, capped at {_AUTO_BATCH_CAP} "
                            f"for training quality (teacher VRAM already accounted for)."
                        )
                    else:
                        self.progress_update.emit(f"Auto batch resolved: {resolved_batch}")
                    DBG(f"Distillation auto batch: probed={probed}, cap={_AUTO_BATCH_CAP}, using={resolved_batch}")
                except Exception as _ab_err:
                    resolved_batch = _AUTO_BATCH_FALLBACK
                    DBGW(f"Auto batch probe failed ({_ab_err}), defaulting to {_AUTO_BATCH_FALLBACK}")
                    self.progress_update.emit(f"Auto batch probe failed, defaulting to batch={_AUTO_BATCH_FALLBACK}")
            else:
                resolved_batch = self.batch

            # ── Step 6: Build KD trainer ──────────────────────────────────────────
            self.progress_update.emit(
                f"Initialising KD trainer "
                f"(temperature={self.kd_temperature:.1f}, alpha={self.kd_alpha:.2f})..."
            )
            try:
                KDTrainerClass = KDDetectionTrainer.make(
                    teacher_nn,
                    temperature=self.kd_temperature,
                    alpha=self.kd_alpha,
                )
            except ImportError as e:
                self.finished.emit(False, f"Cannot create KD trainer: {e}")
                return

            # ── Step 7: Register epoch callbacks ─────────────────────────────────
            self._train_start_time = time.time()
            epoch_count = [0]

            def _on_epoch_end(trainer) -> None:
                epoch_count[0] += 1
                elapsed = time.time() - self._train_start_time
                epochs_done = epoch_count[0]
                epochs_total = getattr(trainer, 'epochs', self.epochs)
                eta = (elapsed / epochs_done) * (epochs_total - epochs_done) if epochs_done else 0
                self.progress_update.emit(
                    f"Epoch {epochs_done}/{epochs_total} — "
                    f"elapsed {elapsed/60:.1f}m, ETA {eta/60:.1f}m"
                )
                if self._stop_requested:
                    raise KeyboardInterrupt("Distillation stopped by user.")

            student.add_callback("on_train_epoch_end", _on_epoch_end)

            def _on_train_start(trainer) -> None:
                self._trainer_ref = trainer
                self.progress_update.emit(f"Saving outputs to: {trainer.save_dir}")
                DBG(f"KD training started, save_dir={trainer.save_dir}")

            student.add_callback("on_train_start", _on_train_start)

            # ── Step 8: Train student with KD ─────────────────────────────────────
            self.progress_update.emit(
                f"Starting KD training — student: {Path(self.student_model).name}, "
                f"teacher: {Path(self.teacher_path).name}, "
                f"epochs: {self.epochs}, dataset: {Path(self.data_yaml).name}"
            )

            train_kwargs = {
                "data": self.data_yaml,
                "epochs": self.epochs,
                "imgsz": self.imgsz,
                "batch": resolved_batch,
                "device": device_arg,
                "project": str(output_dir),
                "name": "kd_train",
                "exist_ok": False,
                "amp": self.amp,
                "trainer": KDTrainerClass,
            }
            if self.train_params:
                train_kwargs.update(self.train_params)

            DBG(f"student.train kwargs: {train_kwargs}")
            results = student.train(**train_kwargs)
            DBG("student.train() returned")

            # ── Step 9: Locate and copy best.pt ───────────────────────────────────
            run_dir = getattr(self, '_trainer_ref', None)
            run_dir = Path(str(run_dir.save_dir)) if run_dir else None

            if run_dir is None or not run_dir.is_dir():
                # Fallback search
                for candidate in output_dir.rglob("best.pt"):
                    run_dir = candidate.parent.parent
                    break

            best_pt = None
            if run_dir:
                weights_dir = run_dir / "weights"
                if (weights_dir / "best.pt").is_file():
                    best_pt = weights_dir / "best.pt"
                elif (weights_dir / "last.pt").is_file():
                    best_pt = weights_dir / "last.pt"

            if best_pt and best_pt.is_file():
                dest = output_dir / f"kd_{Path(self.student_model).stem}_best.pt"
                shutil.copy2(str(best_pt), str(dest))
                self.progress_update.emit(f"Model saved to: {dest}")
                self.finished.emit(True, str(dest))
            else:
                self.finished.emit(False,
                    "Training completed but best.pt could not be located. "
                    f"Check {output_dir} for results.")

        except KeyboardInterrupt:
            DBG("DistillationThread: KeyboardInterrupt caught (user stop)")
            self.progress_update.emit("Distillation stopped by user.")
            self.finished.emit(False, "Stopped by user.")
        except Exception as e:
            DBGE(f"DistillationThread.run() exception: {e}", exc_info=True)
            self.finished.emit(False, f"Distillation failed: {e}")


class ComparisonThread(QThread):
    """Compare two models by running model.val() on each model's own dataset."""
    progress_update = pyqtSignal(str)
    # results_a_dict, results_b_dict
    finished = pyqtSignal(bool, str, dict, dict)

    def __init__(self, model_a_path: str, model_b_path: str, data_yaml: str, device: str, imgsz: int) -> None:
        super().__init__()
        self.model_a_path = model_a_path
        self.model_b_path = model_b_path
        self.data_yaml = data_yaml  # fallback if auto-detection fails
        self.device = device
        self.imgsz = imgsz
        DBG(f"ComparisonThread.__init__: model_a={model_a_path!r}, model_b={model_b_path!r}, "
            f"data_yaml={data_yaml!r}, device={device!r}, imgsz={imgsz}")

    @staticmethod
    def _detect_training_yaml(model_path: str, fallback: str) -> tuple:
        """Try to read the training data YAML stored in the checkpoint.

        Returns (yaml_path, was_autodetected).
        Falls back to `fallback` if the checkpoint has no record or the file no longer exists.
        """
        try:
            try:
                ckpt = torch.load(model_path, map_location="cpu", weights_only=True)
            except Exception:
                DBGW(
                    f"weights_only=True failed for {model_path!r}; "
                    "retrying with weights_only=False (trusted local checkpoint only)"
                )
                ckpt = torch.load(model_path, map_location="cpu", weights_only=False)
            # Ultralytics stores train args under 'train_args' or 'args' (version-dependent)
            train_args = ckpt.get("train_args") or ckpt.get("args")
            if train_args is not None:
                data_val = (
                    getattr(train_args, "data", None)       # SimpleNamespace
                    if not isinstance(train_args, dict)
                    else train_args.get("data")             # plain dict
                )
                if data_val and Path(str(data_val)).is_file():
                    return str(data_val), True
        except (OSError, RuntimeError, KeyError, AttributeError) as _e:
            DBGW(f"_detect_training_yaml: could not read ckpt ({type(_e).__name__}: {_e}), using fallback")
        return fallback, False

    def run(self) -> None:
        DBG("ComparisonThread.run() entered")
        try:
            device_arg = self.device if self.device not in ["cpu", None] else "cpu"
            if ":" in device_arg:
                device_arg = device_arg.split(":", 1)[1]
            DBG(f"ComparisonThread: device_arg={device_arg!r}")

            results = {}
            for label, path in [("A", self.model_a_path), ("B", self.model_b_path)]:
                self.progress_update.emit(f"Evaluating Model {label}: {Path(path).name}...")
                DBG(f"ComparisonThread: evaluating Model {label} at {path!r}")

                resolved_yaml, auto = self._detect_training_yaml(path, self.data_yaml)
                if auto:
                    self.progress_update.emit(
                        f"Model {label}: auto-detected training YAML \u2192 {Path(resolved_yaml).name}"
                    )
                else:
                    self.progress_update.emit(
                        f"Model {label}: using provided YAML \u2192 {Path(resolved_yaml).name}"
                    )
                DBG(f"ComparisonThread: Model {label} yaml={resolved_yaml!r}, auto={auto}")

                model = YOLO(path)
                metrics = model.val(data=resolved_yaml, device=device_arg, imgsz=self.imgsz,
                                    verbose=False, plots=False)
                DBG(f"ComparisonThread: Model {label} val() complete")

                # File size and parameter count
                file_size_mb = os.path.getsize(path) / (1024 * 1024)
                param_count = sum(p.numel() for p in model.model.parameters()) if hasattr(model, 'model') else 0

                # Inference speed (ms per image)
                speed = getattr(metrics, 'speed', {})
                inference_ms = speed.get('inference', 0) if isinstance(speed, dict) else 0

                _box = getattr(metrics, 'box', None)
                results[label] = {
                    "name": Path(path).name,
                    "file_size_mb": round(file_size_mb, 2),
                    "parameters": param_count,
                    "map50":    round(_box.map50, 4) if _box is not None and hasattr(_box, 'map50') else 0,
                    "map50_95": round(_box.map,   4) if _box is not None and hasattr(_box, 'map')   else 0,
                    "map75":    round(_box.map75, 4) if _box is not None and hasattr(_box, 'map75') else 0,
                    "inference_ms": round(inference_ms, 2),
                    "data_yaml": Path(resolved_yaml).name,
                    "data_yaml_auto": auto,
                }
                self.progress_update.emit(f"Model {label} evaluation complete.")

            DBG(f"ComparisonThread: emitting finished(True); A={results.get('A',{})}, B={results.get('B',{})}")
            self.finished.emit(True, "Comparison complete.", results.get("A", {}), results.get("B", {}))

        except Exception as e:
            DBGE(f"ComparisonThread.run() exception: {e}", exc_info=True)
            self.progress_update.emit(f"Comparison error: {e}")
            self.finished.emit(False, f"Comparison failed: {e}", {}, {})


class ExportThread(QThread):
    finished = pyqtSignal(bool, str)
    log_message = pyqtSignal(str)

    def __init__(self, model_path: str, export_format: str, imgsz: int = 640) -> None:
        super().__init__()
        self.model_path = model_path
        self.export_format = export_format
        self.imgsz = imgsz
        DBG(f"ExportThread.__init__: model_path={model_path!r}, export_format={export_format!r}, imgsz={imgsz}")

    def run(self) -> None:
        DBG(f"ExportThread.run() entered: model={self.model_path!r}, format={self.export_format!r}, imgsz={self.imgsz}")
        try:
            self.log_message.emit(f"Loading model for export: {self.model_path}")
            model = YOLO(self.model_path)
            DBG(f"ExportThread: model loaded; calling model.export(format={self.export_format!r}, imgsz={self.imgsz})")
            self.log_message.emit(f"Exporting model to {self.export_format} format (imgsz={self.imgsz})...")

            output_dir = str(_APP_DIR / "exported_models_gui")
            Path(output_dir).mkdir(parents=True, exist_ok=True)

            exported_path_or_dir = model.export(format=self.export_format, imgsz=self.imgsz)
            DBG(f"ExportThread: model.export() returned: {exported_path_or_dir!r}")

            # Ultralytics may return a Path object or str depending on version
            exported_path = Path(exported_path_or_dir) if exported_path_or_dir else None

            if exported_path and exported_path.exists():
                target_path = Path(output_dir) / exported_path.name
                if exported_path.resolve() != target_path.resolve():
                    if target_path.exists():
                        if target_path.is_dir():
                            shutil.rmtree(str(target_path))
                        else:
                            target_path.unlink()
                    shutil.move(str(exported_path), str(target_path))
                    final_destination = str(target_path.resolve())
                else:
                    final_destination = str(exported_path.resolve())
            else:
                final_destination = str(Path(str(exported_path_or_dir)).resolve())

            DBG(f"ExportThread: final_destination={final_destination!r}; emitting finished(True)")
            self.log_message.emit(f"Model successfully exported to: {final_destination}")
            self.finished.emit(True, final_destination)
        except Exception as e:
            DBGE(f"ExportThread.run() exception: {e}", exc_info=True)
            self.log_message.emit(f"Export failed: {e}")
            self.finished.emit(False, f"Export failed: {e}")


# Add this after the ExportThread class and before the ModernYoloGUI class
class ModelDownloadThread(QThread):
    """Downloads a YOLO model via the Ultralytics API (handles all versions automatically)."""
    progress = pyqtSignal(str, int)
    finished = pyqtSignal(bool, str)
    log_message = pyqtSignal(str)

    def __init__(self, model_name: str, target_path: str) -> None:
        super().__init__()
        self.model_name = model_name
        self.target_path = target_path
        DBG(f"ModelDownloadThread.__init__: model_name={model_name!r}, target_path={target_path!r}")

    def run(self) -> None:
        DBG(f"ModelDownloadThread.run() entered; model_name={self.model_name!r}")
        try:
            is_yaml = self.model_name.endswith(".yaml")
            if is_yaml:
                DBG(f"Model is YAML config; no download needed")
                self.log_message.emit(f"{self.model_name} is a config file (no download needed, will build from scratch).")
                self.progress.emit("Config loaded", 100)
                # Just verify it loads
                from ultralytics import YOLO
                YOLO(self.model_name)
                DBG(f"YAML config verified; emitting finished(True, {self.model_name!r})")
                self.finished.emit(True, self.model_name)
                return

            self.log_message.emit(f"Downloading {self.model_name} via Ultralytics...")
            DBG(f"Emitting progress 30%: Downloading {self.model_name!r}")
            self.progress.emit(f"Downloading {self.model_name}...", 30)

            # YOLO() auto-downloads the correct weights for any supported model version
            from ultralytics import YOLO
            model = YOLO(self.model_name)
            DBG(f"YOLO({self.model_name!r}) loaded/downloaded")

            self.progress.emit("Download complete", 90)

            # Copy to target path if different from where Ultralytics saved it
            downloaded_path = self.model_name
            if Path(downloaded_path).exists() and str(Path(downloaded_path).resolve()) != str(Path(self.target_path).resolve()):
                DBG(f"Copying {downloaded_path!r} to {self.target_path!r}")
                Path(self.target_path).parent.mkdir(parents=True, exist_ok=True)
                shutil.copy(downloaded_path, self.target_path)
            else:
                DBG(f"No copy needed: downloaded_path={downloaded_path!r}, target_path={self.target_path!r}")

            self.progress.emit("Done", 100)
            self.log_message.emit(f"Model {self.model_name} ready.")
            DBG(f"ModelDownloadThread: emitting finished(True, {self.target_path!r})")
            self.finished.emit(True, self.target_path)
        except Exception as e:
            DBGE(f"ModelDownloadThread.run() exception: {e}", exc_info=True)
            self.log_message.emit(f"Error downloading model: {e}")
            self.finished.emit(False, str(e))


# --- Main Application Window ---
class ModernYoloGUI(QMainWindow):
    APP_VERSION = "0.1.0"  # Incremented version

    def __init__(self) -> None:
        DBG("ModernYoloGUI.__init__() starting")
        super().__init__()

        # Define palettes first as they are used by get_icon indirectly via theme
        self.light_palette = {
            "window_bg": "#F0F0F0",
            "nav_bar_bg": "#E8E8E8",
            "nav_button_bg": "transparent",
            "nav_button_hover_bg": "#D8D8D8",
            "nav_button_checked_bg": "#C8C8C8",
            "nav_button_text": "#333333",
            "text_color": "#222222",
            "label_header_color": "#007AFF",
            "border_color": "#CCCCCC",
            "group_bg": "#FFFFFF",
            "button_bg": "#E0E0E0",
            "button_hover_bg": "#D0D0D0",
            "button_pressed_bg": "#B0B0B0",
            "button_text": "#333333",
            "input_bg": "#FFFFFF",
            "input_border": "#BDBDBD",
            "disabled_text": "#AAAAAA",
            "disabled_bg": "#E0E0E0",
            "scroll_bar_bg": "#F0F0F0",
            "scroll_bar_handle": "#C0C0C0",
            "log_bg": "#FDFDFD",
            "log_text": "#333333",
            "video_feed_border": "#CCCCCC",
            "video_feed_bg": "#DDDDDD",
            "icon_button_bg": "transparent",
            "icon_button_hover_bg": "#D0D0D0",
            "icon_button_pressed_bg": "#B0B0B0",
        }
        self.dracula_palette = {
            "window_bg": "#282a36",
            "nav_bar_bg": "#1e1f28",
            "nav_button_bg": "transparent",
            "nav_button_hover_bg": "#44475a",
            "nav_button_checked_bg": "#6272a4",
            "nav_button_text": "#f8f8f2",
            "text_color": "#f8f8f2",
            "label_header_color": "#007AFF",
            "border_color": "#44475a",
            "group_bg": "#353746",
            "button_bg": "#44475a",
            "button_hover_bg": "#6272a4",
            "button_pressed_bg": "#707EAA",
            "button_text": "#f8f8f2",
            "input_bg": "#282a36",
            "input_border": "#6272a4",
            "disabled_text": "#6272a4",
            "disabled_bg": "#343746",
            "scroll_bar_bg": "#282a36",
            "scroll_bar_handle": "#44475a",
            "log_bg": "#21222c",
            "log_text": "#bd93f9",
            "video_feed_border": "#6272a4",
            "video_feed_bg": "#1e1f28",
            "icon_button_bg": "transparent",
            "icon_button_hover_bg": "#6272a4",
            "icon_button_pressed_bg": "#44475a",
        }
        self.sinx_palette = {
            "window_bg": "#0A0A0A",
            "nav_bar_bg": "#0F0F0F",
            "nav_button_bg": "transparent",
            "nav_button_hover_bg": "#1A1A1A",
            "nav_button_checked_bg": "#2A0A0A",
            "nav_button_text": "#D0D0D0",
            "text_color": "#E0E0E0",
            "label_header_color": "#FF3333",
            "border_color": "#2A2A2A",
            "group_bg": "#111111",
            "button_bg": "#1A1A1A",
            "button_hover_bg": "#2A0A0A",
            "button_pressed_bg": "#3A1010",
            "button_text": "#E0E0E0",
            "input_bg": "#0F0F0F",
            "input_border": "#333333",
            "disabled_text": "#555555",
            "disabled_bg": "#151515",
            "scroll_bar_bg": "#0A0A0A",
            "scroll_bar_handle": "#2A2A2A",
            "log_bg": "#080808",
            "log_text": "#FF4444",
            "video_feed_border": "#333333",
            "video_feed_bg": "#0A0A0A",
            "icon_button_bg": "transparent",
            "icon_button_hover_bg": "#2A0A0A",
            "icon_button_pressed_bg": "#1A1A1A",
        }
        self.current_theme = "sinx"
        self.current_palette_colors = self.sinx_palette

        DBG(f"Setting window title: SinX Model Forge v{self.APP_VERSION}")
        self.setWindowTitle(f"SinX Model Forge v{self.APP_VERSION}")
        # Open at 80% of screen size, centered
        screen = QApplication.primaryScreen().availableGeometry()
        w = int(screen.width() * 0.8)
        h = int(screen.height() * 0.8)
        self.resize(w, h)
        self.move((screen.width() - w) // 2, (screen.height() - h) // 2)
        DBG(f"Window geometry: {w}x{h}")
        self.setWindowIcon(self.get_icon("app_icon", fallback_text=False))

        self.dataset_zip_path = None
        self.data_yaml_path = None

        self.work_dir = str(_APP_DIR / "yolo_gui_workspace")
        Path(self.work_dir).mkdir(parents=True, exist_ok=True)
        (Path(self.work_dir) / "dataset_processing").mkdir(parents=True, exist_ok=True)
        (_APP_DIR / "trained_models_gui").mkdir(parents=True, exist_ok=True)
        (_APP_DIR / "exported_models_gui").mkdir(parents=True, exist_ok=True)

        self.central_widget = QWidget()
        self.setCentralWidget(self.central_widget)
        self.main_layout = QVBoxLayout(self.central_widget)
        self.main_layout.setContentsMargins(0, 0, 0, 0)
        self.main_layout.setSpacing(0)

        self.stacked_widget = QStackedWidget()

        self.home_page = self.create_home_page()
        self.data_page = self.create_data_page()
        self.train_page = self.create_train_page()
        self.extras_page = self.create_extras_page()
        self.settings_page = self.create_settings_page()
        self.about_page = self.create_about_page()

        self.stacked_widget.addWidget(self.home_page)
        self.stacked_widget.addWidget(self.data_page)
        self.stacked_widget.addWidget(self.train_page)
        self.stacked_widget.addWidget(self.extras_page)
        self.stacked_widget.addWidget(self.settings_page)
        self.stacked_widget.addWidget(self.about_page)

        self.nav_bar = self.create_navigation_bar()

        self.log_area_widget = QWidget()
        self.log_area_widget.setObjectName("logAreaWidget")
        self.log_area_layout = QHBoxLayout(self.log_area_widget)
        self.log_area_layout.setContentsMargins(10, 5, 10, 5)
        self.log_area_layout.setSpacing(5)

        self.log_group = QGroupBox("Console Log")
        log_group_layout = QVBoxLayout()
        self.log_text = QTextEdit()
        self.log_text.setReadOnly(True)
        self.log_text.setMinimumHeight(150)  # Increased minimum height
        self.log_text.setMaximumHeight(200)  # Added maximum height
        log_group_layout.addWidget(self.log_text)
        self.log_group.setLayout(log_group_layout)

        # Create a container for the console toggle
        toggle_container = QWidget()
        toggle_container.setObjectName("toggleContainer")
        toggle_layout = QHBoxLayout(toggle_container)
        toggle_layout.setContentsMargins(0, 0, 0, 0)
        toggle_layout.setSpacing(5)

        self.toggle_console_button = QPushButton()
        self.toggle_console_button.setCheckable(True)
        self.toggle_console_button.setChecked(False)
        self.toggle_console_button.setToolTip("Show/Hide Console")
        self.toggle_console_button.clicked.connect(
            self.toggle_console_visibility_action
        )
        self.toggle_console_button.setObjectName("consoleToggle")
        self.toggle_console_button.setFixedSize(
            QSize(36, 20)
        )  # Apple-style toggle size
        toggle_layout.addWidget(self.toggle_console_button)

        self.log_area_layout.addWidget(self.log_group, 1)
        self.log_area_layout.addWidget(toggle_container, 0, Qt.AlignTop | Qt.AlignRight)

        self.main_layout.addWidget(self.stacked_widget)
        self.main_layout.addWidget(self.nav_bar)
        self.main_layout.addWidget(self.log_area_widget)

        self.apply_stylesheet(self.current_theme)

        # Prevent scroll wheel from changing values in spinboxes/comboboxes;
        # wheel events pass through to the scroll area instead.
        for widget in self.findChildren((QSpinBox, QDoubleSpinBox, QComboBox)):
            widget.setFocusPolicy(Qt.StrongFocus)
            widget.installEventFilter(self)

        DBG(f"ModernYoloGUI.__init__() complete; PyTorch={torch.__version__}, CUDA={torch.cuda.is_available()}")
        self.log(f"SinX Model Forge v{self.APP_VERSION} started.")
        self.log(f"PyTorch {torch.__version__} | CUDA available: {torch.cuda.is_available()}")
        self.update_ultralytics_status_display()
        if not is_ultralytics_installed():
            self.log(
                "Ultralytics library is not detected. Please install it via the Settings page."
            )

        self.toggle_console_visibility_action()

    def eventFilter(self, obj: Any, event: Any) -> bool:
        """Block wheel events on spinboxes/comboboxes so the page scrolls instead."""
        if event.type() == QEvent.Wheel and isinstance(obj, (QSpinBox, QDoubleSpinBox, QComboBox)):
            # Forward the wheel event to the parent scroll area
            parent = obj.parent()
            while parent is not None:
                if isinstance(parent, QScrollArea):
                    QApplication.sendEvent(parent.viewport(), event)
                    return True
                parent = parent.parent()
            return True  # block it even if no scroll area found
        return super().eventFilter(obj, event)

    def get_icon(self, name_no_ext: str, extension: str = ".png", fallback_text: bool = True) -> QIcon:
        # Special case for application icon
        if name_no_ext == "app_icon":
            for candidate in [
                str(_APP_DIR / "icons" / "app_icon.png"),
                str(_APP_DIR / "assets" / "icons" / "icon.png"),
            ]:
                if Path(candidate).exists():
                    return QIcon(candidate)
            if not fallback_text:
                self.log(f"Icon missing: app_icon (checked icons/ and assets/icons/)")
            return QIcon()

        # Regular icons from theme folders
        # SINX theme uses dark icons as fallback
        theme_folder = self.current_theme if self.current_theme != "sinx" else "dark"
        icon_path = str(_APP_DIR / "icons" / theme_folder / (name_no_ext + extension))
        if Path(icon_path).exists():
            return QIcon(icon_path)

        if not fallback_text:
            self.log(f"Critical Icon missing: icons/{theme_folder}/{name_no_ext}{extension}")
        return QIcon()

    @pyqtSlot()
    def toggle_console_visibility_action(self) -> None:
        DBG(f"toggle_console_visibility_action: checked={self.toggle_console_button.isChecked()}")
        if self.toggle_console_button.isChecked():
            self.log_group.show()
            self.log_text.setMinimumHeight(150)  # Match the minimum height
            self.log_text.setMaximumHeight(200)  # Match the maximum height
            self.toggle_console_button.setIcon(self.get_icon("console_hide"))
            self.toggle_console_button.setToolTip("Hide Console")
            self.log("Console shown.")
        else:
            self.log_group.hide()
            self.toggle_console_button.setIcon(self.get_icon("console_show"))
            self.toggle_console_button.setToolTip("Show Console")
            print(f"[{time.strftime('%H:%M:%S')}] Console hidden.")

    def create_navigation_bar(self) -> QWidget:
        nav_widget = QWidget()
        nav_widget.setObjectName("nav_widget")
        nav_layout = QHBoxLayout(nav_widget)
        nav_layout.setContentsMargins(0, 0, 0, 0)
        nav_layout.setSpacing(0)

        theme_folder = self.current_theme if self.current_theme != "sinx" else "dark"
        icon_path_base = str(_APP_DIR / "icons" / theme_folder)  # Use current theme

        self.nav_buttons_data = [
            {"text": "Home", "icon_name": "home", "page_index": 0},
            {"text": "Data", "icon_name": "data", "page_index": 1},
            {"text": "Train", "icon_name": "train", "page_index": 2},
            {"text": "Extras", "icon_name": "deploy", "page_index": 3},
            {"text": "Settings", "icon_name": "settings", "page_index": 4},
            {"text": "About", "icon_name": "about", "page_index": 5},
        ]

        self.nav_buttons = []
        for item in self.nav_buttons_data:
            icon_full_path = str(Path(icon_path_base) / (item["icon_name"] + ".png"))
            q_icon = (
                QIcon(icon_full_path) if Path(icon_full_path).exists() else QIcon()
            )

            button = QPushButton(q_icon, f" {item['text']}")
            button.setIconSize(QSize(22, 22))
            button.setCheckable(True)
            button.setProperty("class", "navButton")
            button.clicked.connect(
                lambda checked, index=item["page_index"]: self.switch_page(index)
            )
            nav_layout.addWidget(button)
            self.nav_buttons.append(button)

        if self.nav_buttons:
            self.nav_buttons[0].setChecked(True)
        nav_widget.setFixedHeight(50)
        return nav_widget

    def update_all_icons(self) -> None:
        for i, item in enumerate(self.nav_buttons_data):
            if i < len(self.nav_buttons):  # Ensure button exists
                self.nav_buttons[i].setIcon(self.get_icon(item["icon_name"]))

        if self.toggle_console_button.isChecked():
            self.toggle_console_button.setIcon(self.get_icon("console_hide"))
        else:
            self.toggle_console_button.setIcon(self.get_icon("console_show"))

        if hasattr(self, "load_dataset_button"):
            self.load_dataset_button.setIcon(self.get_icon("dataset_load"))
        if hasattr(self, "train_button"):
            self.train_button.setIcon(self.get_icon("train_action"))
        if hasattr(self, "install_ultralytics_button"):
            self.install_ultralytics_button.setIcon(self.get_icon("yolo_icon"))

        self.setWindowIcon(self.get_icon("app_icon", fallback_text=False))

    def switch_page(self, index: int) -> None:
        DBG(f"switch_page({index})")
        self.stacked_widget.setCurrentIndex(index)
        for i, btn in enumerate(self.nav_buttons):
            btn.setChecked(i == index)
        page_name = self.nav_buttons[index].text().strip()
        DBG(f"Switched to page: {page_name!r}")
        self.log(f"Switched to {page_name} page.")

    def create_page_widget(self) -> Tuple[QWidget, QVBoxLayout]:
        page = QWidget()
        outer_layout = QVBoxLayout(page)
        outer_layout.setContentsMargins(15, 15, 15, 15)

        scroll_area = QScrollArea()
        scroll_area.setWidgetResizable(True)
        scroll_area.setObjectName("pageScrollArea")
        scroll_area.setFrameShape(QFrame.NoFrame)

        content_widget = QWidget()
        content_layout = QVBoxLayout(content_widget)
        content_layout.setContentsMargins(0, 0, 0, 0)
        content_layout.setSpacing(15)

        scroll_area.setWidget(content_widget)
        outer_layout.addWidget(scroll_area)

        return page, content_layout

    def create_home_page(self) -> QWidget:
        DBG("create_home_page() entered")
        page, layout = self.create_page_widget()
        page.setObjectName("HomePage")

        # Disable scrolling on the home page — content should fit the window
        for scroll_area in page.findChildren(QScrollArea):
            scroll_area.setVerticalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
            scroll_area.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)

        # Create a container widget for the background image that fills the page
        background_container = QWidget()
        background_container.setObjectName("backgroundContainer")
        background_container.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        background_layout = QVBoxLayout(background_container)
        background_layout.setContentsMargins(0, 0, 0, 0)
        background_layout.setSpacing(0)

        # Create a semi-transparent overlay for better text readability
        content_overlay = QWidget()
        content_overlay.setObjectName("contentOverlay")
        content_layout = QVBoxLayout(content_overlay)
        content_layout.setContentsMargins(30, 20, 30, 20)
        content_layout.setSpacing(15)

        # Spacer for vertical centering
        content_layout.addStretch(1)

        # Title with improved styling
        title = QLabel("WELCOME TO <span style='color: #FF4444;'>SINX</span> MODEL FORGE")
        title.setObjectName("pageTitle")
        title.setAlignment(Qt.AlignCenter)
        content_layout.addWidget(title)

        # Create a container for the intro text with glass effect
        intro_container = QWidget()
        intro_container.setObjectName("introContainer")
        intro_layout = QVBoxLayout(intro_container)
        intro_layout.setContentsMargins(20, 15, 20, 15)
        intro_layout.setSpacing(10)

        intro_html = f"""
        <div style='text-align: center; color: white;'>
            <p style='font-size: 12pt; margin: 6px 0; line-height: 1.3; font-weight: 500; color: white;'>
                Build, train, and forge production-ready YOLO models &mdash; all in one place.
            </p>
            <p style='font-size: 10pt; margin: 8px 0; line-height: 1.3; color: white;'>
                Navigate using the tabs below:
            </p>
            <div style='text-align: left; margin: 8px auto; max-width: 500px; color: white;'>
                <ul style='font-size: 10pt; line-height: 1.4; list-style-type: none; padding: 0; color: white;'>
                    <li style='margin: 4px 0; padding: 6px 10px; border-radius: 6px; border: 1px solid rgba(255, 255, 255, 0.2);'>
                        <b style='font-size: 11pt; color: white;'>Data</b> &mdash;
                        <span style='font-size: 9pt; color: white;'>Load, split, and prepare your training datasets</span>
                    </li>
                    <li style='margin: 4px 0; padding: 6px 10px; border-radius: 6px; border: 1px solid rgba(255, 255, 255, 0.2);'>
                        <b style='font-size: 11pt; color: white;'>Train</b> &mdash;
                        <span style='font-size: 9pt; color: white;'>Select models, tune parameters, and launch training runs</span>
                    </li>
                    <li style='margin: 4px 0; padding: 6px 10px; border-radius: 6px; border: 1px solid rgba(255, 255, 255, 0.2);'>
                        <b style='font-size: 11pt; color: white;'>Extras</b> &mdash;
                        <span style='font-size: 9pt; color: white;'>Distill knowledge, export formats, and compare model performance</span>
                    </li>
                    <li style='margin: 4px 0; padding: 6px 10px; border-radius: 6px; border: 1px solid rgba(255, 255, 255, 0.2);'>
                        <b style='font-size: 11pt; color: white;'>Settings</b> &mdash;
                        <span style='font-size: 9pt; color: white;'>Configure devices, themes, and manage dependencies</span>
                    </li>
                    <li style='margin: 4px 0; padding: 6px 10px; border-radius: 6px; border: 1px solid rgba(255, 255, 255, 0.2);'>
                        <b style='font-size: 11pt; color: white;'>About</b> &mdash;
                        <span style='font-size: 9pt; color: white;'>Version info and credits</span>
                    </li>
                </ul>
            </div>
        """
        self.intro_text_label = QLabel()
        self.intro_text_label.setTextFormat(Qt.RichText)
        self.intro_text_label.setText(intro_html)
        self.intro_text_label.setWordWrap(True)
        self.intro_text_label.setObjectName("introText")
        intro_layout.addWidget(self.intro_text_label)

        content_layout.addWidget(intro_container)

        # Stats group with improved styling
        stats_group = QGroupBox("Statistics")
        stats_group.setObjectName("statsGroup")
        stats_layout = QHBoxLayout(stats_group)
        stats_layout.setContentsMargins(8, 5, 8, 5)
        stats_layout.setSpacing(15)

        # Create individual stat containers
        models_container = QWidget()
        models_container.setObjectName("statContainer")
        models_layout = QVBoxLayout(models_container)
        models_layout.setAlignment(Qt.AlignCenter)
        
        models_icon = QLabel()
        models_icon.setObjectName("statIcon")
        models_icon.setAlignment(Qt.AlignCenter)
        models_icon.setPixmap(self.get_icon("train").pixmap(QSize(32, 32)))
        models_layout.addWidget(models_icon)
        
        self.models_trained_label = QLabel("Models Trained: 0")
        self.models_trained_label.setObjectName("statsLabel")
        self.models_trained_label.setAlignment(Qt.AlignCenter)
        models_layout.addWidget(self.models_trained_label)

        datasets_container = QWidget()
        datasets_container.setObjectName("statContainer")
        datasets_layout = QVBoxLayout(datasets_container)
        datasets_layout.setAlignment(Qt.AlignCenter)
        
        datasets_icon = QLabel()
        datasets_icon.setObjectName("statIcon")
        datasets_icon.setAlignment(Qt.AlignCenter)
        datasets_icon.setPixmap(self.get_icon("data").pixmap(QSize(32, 32)))
        datasets_layout.addWidget(datasets_icon)
        
        self.datasets_prepared_label = QLabel("Datasets Prepared: 0")
        self.datasets_prepared_label.setObjectName("statsLabel")
        self.datasets_prepared_label.setAlignment(Qt.AlignCenter)
        datasets_layout.addWidget(self.datasets_prepared_label)

        stats_layout.addWidget(models_container)
        stats_layout.addWidget(datasets_container)
        stats_group.setLayout(stats_layout)
        content_layout.addWidget(stats_group)

        # Bottom stretch to balance the top stretch for vertical centering
        content_layout.addStretch(1)

        background_layout.addWidget(content_overlay)
        layout.addWidget(background_container)

        return page

    def create_data_page(self) -> QWidget:
        DBG("create_data_page() entered")
        page, layout = self.create_page_widget()
        page.setObjectName("DataPage")

        # --- Load options group ---
        load_group = QGroupBox("Load Dataset")
        load_group.setObjectName("contentGroup")
        load_layout = QVBoxLayout()

        self.data_source_label = QLabel("No dataset loaded.")
        self.data_source_label.setWordWrap(True)
        load_layout.addWidget(self.data_source_label)

        buttons_row = QHBoxLayout()

        self.load_zip_button = QPushButton(
            self.get_icon("dataset_load"), " Load ZIP"
        )
        self.load_zip_button.setToolTip("Load a dataset from a .zip archive containing images/, labels/, and classes.txt")
        self.load_zip_button.clicked.connect(self.select_dataset_zip)
        buttons_row.addWidget(self.load_zip_button)

        self.load_yaml_button = QPushButton(
            self.get_icon("dataset_load"), " Load YAML"
        )
        self.load_yaml_button.setToolTip("Load an existing data.yaml file (e.g. from a previously prepared dataset)")
        self.load_yaml_button.clicked.connect(self.select_dataset_yaml)
        buttons_row.addWidget(self.load_yaml_button)

        self.load_folder_button = QPushButton(
            self.get_icon("dataset_load"), " Load Folder"
        )
        self.load_folder_button.setToolTip("Load a dataset folder containing images/ and labels/ subdirectories")
        self.load_folder_button.clicked.connect(self.select_dataset_folder)
        buttons_row.addWidget(self.load_folder_button)

        load_layout.addLayout(buttons_row)
        load_group.setLayout(load_layout)
        layout.addWidget(load_group)

        # --- Preparation status group ---
        status_group = QGroupBox("Dataset Status")
        status_group.setObjectName("contentGroup")
        status_layout = QVBoxLayout()

        self.data_prep_progress = QProgressBar()
        self.data_prep_status_label = QLabel("Status: Waiting for dataset...")
        status_layout.addWidget(self.data_prep_progress)
        status_layout.addWidget(self.data_prep_status_label)

        self.data_yaml_path_label = QLabel("Data YAML: Not set.")
        self.data_yaml_path_label.setWordWrap(True)
        status_layout.addWidget(self.data_yaml_path_label)

        self.data_info_label = QLabel("")
        self.data_info_label.setWordWrap(True)
        status_layout.addWidget(self.data_info_label)

        status_group.setLayout(status_layout)
        layout.addWidget(status_group)

        # --- Dataset Analysis group ---
        analysis_group = QGroupBox("Dataset Analysis")
        analysis_group.setObjectName("contentGroup")
        analysis_layout = QVBoxLayout()

        self.dataset_stats_label = QLabel("Load a dataset to see analysis.")
        self.dataset_stats_label.setWordWrap(True)
        self.dataset_stats_label.setTextFormat(Qt.RichText)
        analysis_layout.addWidget(self.dataset_stats_label)

        self.dataset_class_table_label = QLabel("")
        self.dataset_class_table_label.setWordWrap(True)
        self.dataset_class_table_label.setTextFormat(Qt.RichText)
        analysis_layout.addWidget(self.dataset_class_table_label)

        self.pie_chart_label = QLabel()
        self.pie_chart_label.setAlignment(Qt.AlignCenter)
        analysis_layout.addWidget(self.pie_chart_label)

        analysis_group.setLayout(analysis_layout)
        layout.addWidget(analysis_group)

        layout.addStretch()
        return page

    def create_train_page(self) -> QWidget:
        DBG("create_train_page() entered")
        page, layout = self.create_page_widget()
        page.setObjectName("TrainPage")

        model_group = QGroupBox("1. Model Selection for Training")
        model_group.setObjectName("contentGroup")
        model_layout = QVBoxLayout()

        combo_layout = QHBoxLayout()
        combo_layout.addWidget(QLabel("Base YOLO Model:"))
        self.train_model_combo = QComboBox()
        self.train_model_combo.addItems(get_yolo_models())
        self.train_model_combo.setCurrentText("yolo11s.pt")
        combo_layout.addWidget(self.train_model_combo)
        model_layout.addLayout(combo_layout)

        # Add download button with modern styling
        download_container = QWidget()
        download_container.setObjectName("downloadContainer")
        download_layout = QHBoxLayout(download_container)
        download_layout.setContentsMargins(0, 10, 0, 0)
        
        self.download_model_button = QPushButton(self.get_icon("model_download"), " Download Selected Model")
        self.download_model_button.setObjectName("downloadButton")
        self.download_model_button.setCursor(Qt.PointingHandCursor)
        self.download_model_button.clicked.connect(self.download_selected_model)
        
        # Add loading spinner (initially hidden)
        self.download_spinner = QLabel()
        self.download_spinner.setObjectName("downloadSpinner")
        self.download_spinner.setFixedSize(16, 16)
        self.download_spinner.hide()
        
        download_layout.addWidget(self.download_model_button)
        download_layout.addWidget(self.download_spinner)
        download_layout.addStretch()
        
        model_layout.addWidget(download_container)
        model_group.setLayout(model_layout)
        layout.addWidget(model_group)

        params_group = QGroupBox("2. Training Parameters")
        params_group.setObjectName("contentGroup")
        params_form_layout = QGridLayout()
        params_form_layout.setColumnStretch(1, 1)
        params_form_layout.setColumnStretch(3, 1)

        row = 0

        # --- Basic ---
        params_form_layout.addWidget(QLabel("Epochs:"), row, 0)
        self.epochs_spinbox = QSpinBox()
        self.epochs_spinbox.setRange(1, 1000)
        self.epochs_spinbox.setValue(25)
        params_form_layout.addWidget(self.epochs_spinbox, row, 1)

        self.batch_label = QLabel("Batch Size:")
        params_form_layout.addWidget(self.batch_label, row, 2)
        self.batch_spinbox = QSpinBox()
        self.batch_spinbox.setRange(1, 512)
        self.batch_spinbox.setValue(_DEFAULT_BATCH_SIZE)
        self.batch_spinbox.setToolTip("Batch size for training.")
        self.auto_batch_checkbox = QCheckBox("Auto Batch")
        self.auto_batch_checkbox.setToolTip(
            "Let Ultralytics probe VRAM and find the largest batch size\n"
            "that fits your GPU memory. Recommended for large models."
        )
        self.auto_batch_checkbox.setChecked(False)
        self.auto_batch_checkbox.toggled.connect(self._toggle_auto_batch)
        params_form_layout.addWidget(
            _make_spinbox_with_checkbox(self.batch_spinbox, self.auto_batch_checkbox), row, 3
        )
        row += 1

        # --- Image Size ---
        self.imgsz_label = QLabel("Image Size (px):")
        params_form_layout.addWidget(self.imgsz_label, row, 0)
        self.imgsz_spinbox = QSpinBox()
        self.imgsz_spinbox.setRange(_IMGSZ_TRAIN_MIN, _IMGSZ_TRAIN_MAX)
        self.imgsz_spinbox.setValue(_DEFAULT_IMGSZ)
        self.imgsz_spinbox.setSingleStep(32)
        params_form_layout.addWidget(self.imgsz_spinbox, row, 1)

        self.dynamic_imgsz_checkbox = QCheckBox("Dynamic Image Size")
        self.dynamic_imgsz_checkbox.setToolTip(
            "When enabled, training randomly varies the input resolution each batch\n"
            "between the Min and Max sizes you specify (in steps of 32)."
        )
        self.dynamic_imgsz_checkbox.setChecked(False)
        self.dynamic_imgsz_checkbox.toggled.connect(self._toggle_dynamic_imgsz)
        params_form_layout.addWidget(self.dynamic_imgsz_checkbox, row, 2, 1, 2)
        row += 1

        # --- Dynamic Image Size Range (hidden by default) ---
        self.dynamic_min_label = QLabel("Min Size (px):")
        params_form_layout.addWidget(self.dynamic_min_label, row, 0)
        self.dynamic_min_spinbox = QSpinBox()
        self.dynamic_min_spinbox.setRange(_IMGSZ_TRAIN_MIN, _IMGSZ_TRAIN_MAX)
        self.dynamic_min_spinbox.setValue(320)
        self.dynamic_min_spinbox.setSingleStep(32)
        params_form_layout.addWidget(self.dynamic_min_spinbox, row, 1)

        self.dynamic_max_label = QLabel("Max Size (px):")
        params_form_layout.addWidget(self.dynamic_max_label, row, 2)
        self.dynamic_max_spinbox = QSpinBox()
        self.dynamic_max_spinbox.setRange(_IMGSZ_TRAIN_MIN, _IMGSZ_TRAIN_MAX)
        self.dynamic_max_spinbox.setValue(960)
        self.dynamic_max_spinbox.setSingleStep(32)
        params_form_layout.addWidget(self.dynamic_max_spinbox, row, 3)

        # Hide the dynamic range row by default
        self.dynamic_min_label.setVisible(False)
        self.dynamic_min_spinbox.setVisible(False)
        self.dynamic_max_label.setVisible(False)
        self.dynamic_max_spinbox.setVisible(False)
        row += 1

        # --- Workers ---
        params_form_layout.addWidget(QLabel("Workers:"), row, 0)
        self.workers_spinbox = QSpinBox()
        self.workers_spinbox.setRange(0, 32)
        self.workers_spinbox.setValue(2)
        self.workers_spinbox.setToolTip("Number of data loader worker processes. Each worker loads PyTorch + CUDA (~2-3 GB RAM each).\n0 = main thread only, 2 = safe default. Higher values may cause 'paging file' errors.")
        params_form_layout.addWidget(self.workers_spinbox, row, 1)

        params_form_layout.addWidget(QLabel("Patience:"), row, 2)
        self.patience_spinbox = QSpinBox()
        self.patience_spinbox.setRange(1, 500)
        self.patience_spinbox.setValue(50)
        self.patience_spinbox.setToolTip(
            "Early stopping patience: training stops if validation metric does not\n"
            "improve for this many consecutive epochs. Lower values stop sooner;\n"
            "higher values allow more time to recover from plateaus.\n"
            "Default: 50. Ultralytics default is 100."
        )
        self.auto_patience_checkbox = QCheckBox("Auto")
        self.auto_patience_checkbox.setToolTip(
            "Automatically compute patience from epoch count and augmentation intensity.\n"
            "Formula: max(10, round(epochs × 0.20) × aug_multiplier)\n"
            "Multipliers — None: 0.8×, Light: 1.0×, Moderate: 1.2×, Aggressive: 1.5×\n"
            "Updates live when epochs or augmentation preset changes."
        )
        self.auto_patience_checkbox.setChecked(False)
        self.auto_patience_checkbox.toggled.connect(self._toggle_auto_patience)
        params_form_layout.addWidget(
            _make_spinbox_with_checkbox(self.patience_spinbox, self.auto_patience_checkbox), row, 3
        )
        row += 1

        # --- Close Mosaic + Cos LR ---
        params_form_layout.addWidget(QLabel("Close Mosaic:"), row, 0)
        self.close_mosaic_spinbox = QSpinBox()
        self.close_mosaic_spinbox.setRange(0, 500)
        self.close_mosaic_spinbox.setValue(10)
        self.close_mosaic_spinbox.setToolTip(
            "Disable mosaic augmentation for the last N epochs.\n"
            "Lets the model fine-tune on clean images before evaluation.\n"
            "Ultralytics default: 10. Set 0 to keep mosaic for all epochs."
        )
        self.auto_close_mosaic_checkbox = QCheckBox("Auto")
        self.auto_close_mosaic_checkbox.setToolTip(
            "Automatically set close_mosaic based on epoch count and augmentation preset.\n"
            "Formula: round(epochs × 0.10), or 0 if augmentation is disabled.\n"
            "Updates live when epochs or augmentation preset changes."
        )
        self.auto_close_mosaic_checkbox.setChecked(False)
        self.auto_close_mosaic_checkbox.toggled.connect(self._toggle_auto_close_mosaic)
        params_form_layout.addWidget(
            _make_spinbox_with_checkbox(self.close_mosaic_spinbox, self.auto_close_mosaic_checkbox), row, 1
        )

        params_form_layout.addWidget(QLabel("LR Schedule:"), row, 2)
        self.cos_lr_combo = QComboBox()
        self.cos_lr_combo.addItems(["Linear", "Cosine", "Auto"])
        self.cos_lr_combo.setCurrentText("Linear")
        self.cos_lr_combo.setToolTip(
            "Learning rate decay shape over training.\n"
            "Linear: drops at a constant rate each epoch.\n"
            "Cosine: drops slowly at start and end, faster in the middle — better for longer runs.\n"
            "Auto: picks Cosine for 50+ epoch runs, Linear for shorter ones."
        )
        params_form_layout.addWidget(self.cos_lr_combo, row, 3)
        row += 1

        # --- Performance ---
        perf_header = QLabel("Performance")
        perf_header.setStyleSheet("font-weight: bold; margin-top: 6px;")
        params_form_layout.addWidget(perf_header, row, 0, 1, 4)
        row += 1

        self.amp_checkbox = QCheckBox("AMP (Mixed Precision)")
        self.amp_checkbox.setChecked(True)
        self.amp_checkbox.setToolTip(
            "Automatic Mixed Precision — uses FP16 where safe for ~30-50% faster\n"
            "training on modern NVIDIA GPUs with no quality loss. Disable if you\n"
            "encounter NaN losses or instability on older hardware."
        )
        params_form_layout.addWidget(self.amp_checkbox, row, 0, 1, 2)

        params_form_layout.addWidget(QLabel("Dataset Cache:"), row, 2)
        self.cache_combo = QComboBox()
        self.cache_combo.addItems(["Auto", "Off", "RAM", "Disk"])
        self.cache_combo.setCurrentText("Auto")
        self.cache_combo.setToolTip(
            "Cache dataset images for faster training after the first epoch.\n"
            "Auto: uses RAM if dataset fits within 87% of free memory, otherwise Disk.\n"
            "RAM: fastest, but needs enough free memory to hold all images.\n"
            "Disk: caches to .npy files on disk, good when RAM is limited.\n"
            "Off: read images from disk each epoch (slowest, least memory)."
        )
        params_form_layout.addWidget(self.cache_combo, row, 3)
        row += 1

        self.grad_accum_checkbox = QCheckBox("Gradient Accumulation")
        self.grad_accum_checkbox.setChecked(False)
        self.grad_accum_checkbox.setToolTip(
            "Simulate a larger effective batch size by accumulating gradients\n"
            "over multiple steps before updating weights.\n"
            "Accumulation steps = effective batch size ÷ actual batch size.\n"
            "Useful when GPU memory limits your batch size."
        )
        self.grad_accum_checkbox.toggled.connect(self._toggle_grad_accum)
        params_form_layout.addWidget(self.grad_accum_checkbox, row, 0, 1, 2)

        self.grad_accum_label = QLabel("Effective Batch:")
        self.grad_accum_label.setVisible(False)
        params_form_layout.addWidget(self.grad_accum_label, row, 2)
        self.grad_accum_spinbox = QSpinBox()
        self.grad_accum_spinbox.setRange(2, 512)
        self.grad_accum_spinbox.setValue(64)
        self.grad_accum_spinbox.setSingleStep(16)
        self.grad_accum_spinbox.setToolTip(
            "Target effective batch size (Ultralytics 'nbs' parameter).\n"
            "Gradients accumulate over (effective ÷ actual) steps.\n"
            "e.g. batch=8, effective=64 → 8 accumulation steps.\n"
            "Default 64 matches Ultralytics default."
        )
        self.grad_accum_spinbox.setVisible(False)
        params_form_layout.addWidget(self.grad_accum_spinbox, row, 3)
        row += 1

        # --- Learning Rate ---
        lr_header = QLabel("Learning Rate")
        lr_header.setStyleSheet("font-weight: bold; margin-top: 6px;")
        params_form_layout.addWidget(lr_header, row, 0, 1, 2)

        self.auto_lr_checkbox = QCheckBox("Auto (let Ultralytics decide)")
        self.auto_lr_checkbox.setChecked(True)
        self.auto_lr_checkbox.setToolTip(
            "When enabled, Ultralytics automatically selects the optimizer and\n"
            "learning rate based on model size and batch size.\n"
            "Uncheck to manually set lr0 and lrf with SGD."
        )
        self.auto_lr_checkbox.toggled.connect(self._toggle_auto_lr)
        params_form_layout.addWidget(self.auto_lr_checkbox, row, 2, 1, 2)
        row += 1

        self.lr0_label = QLabel("Initial LR (lr0):")
        params_form_layout.addWidget(self.lr0_label, row, 0)
        self.lr0_spinbox = QDoubleSpinBox()
        self.lr0_spinbox.setRange(0.0, 1.0)
        self.lr0_spinbox.setValue(0.01)
        self.lr0_spinbox.setSingleStep(0.001)
        self.lr0_spinbox.setDecimals(5)
        self.lr0_spinbox.setToolTip("Initial learning rate. Default 0.01 for SGD, 0.001 for Adam.")
        params_form_layout.addWidget(self.lr0_spinbox, row, 1)

        self.lrf_label = QLabel("Final LR factor (lrf):")
        params_form_layout.addWidget(self.lrf_label, row, 2)
        self.lrf_spinbox = QDoubleSpinBox()
        self.lrf_spinbox.setRange(0.0, 1.0)
        self.lrf_spinbox.setValue(0.01)
        self.lrf_spinbox.setSingleStep(0.005)
        self.lrf_spinbox.setDecimals(4)
        self.lrf_spinbox.setToolTip("Final learning rate = lr0 * lrf. 0.01 means LR decays to 1% of initial by end of training.")
        params_form_layout.addWidget(self.lrf_spinbox, row, 3)

        # Hidden by default when auto is checked
        self.lr0_label.setVisible(False)
        self.lr0_spinbox.setVisible(False)
        self.lrf_label.setVisible(False)
        self.lrf_spinbox.setVisible(False)
        row += 1

        # --- Warmup (hidden by default when auto LR is on) ---
        self.warmup_header = QLabel("Warmup")
        self.warmup_header.setStyleSheet("font-weight: bold; margin-top: 6px;")
        params_form_layout.addWidget(self.warmup_header, row, 0, 1, 4)
        self.warmup_header.setVisible(False)
        row += 1

        self.warmup_epochs_label = QLabel("Warmup Epochs:")
        params_form_layout.addWidget(self.warmup_epochs_label, row, 0)
        self.warmup_epochs_spinbox = QDoubleSpinBox()
        self.warmup_epochs_spinbox.setRange(0.0, 20.0)
        self.warmup_epochs_spinbox.setValue(3.0)
        self.warmup_epochs_spinbox.setSingleStep(0.5)
        self.warmup_epochs_spinbox.setDecimals(1)
        self.warmup_epochs_spinbox.setToolTip("Number of warmup epochs. LR ramps from ~0 to lr0 over this many epochs.")
        params_form_layout.addWidget(self.warmup_epochs_spinbox, row, 1)

        self.warmup_momentum_label = QLabel("Warmup Momentum:")
        params_form_layout.addWidget(self.warmup_momentum_label, row, 2)
        self.warmup_momentum_spinbox = QDoubleSpinBox()
        self.warmup_momentum_spinbox.setRange(0.0, 1.0)
        self.warmup_momentum_spinbox.setValue(0.8)
        self.warmup_momentum_spinbox.setSingleStep(0.05)
        self.warmup_momentum_spinbox.setDecimals(3)
        self.warmup_momentum_spinbox.setToolTip("Warmup initial momentum. Ramps to final momentum over warmup epochs.")
        params_form_layout.addWidget(self.warmup_momentum_spinbox, row, 3)

        # Hidden by default when auto LR is checked
        self.warmup_epochs_label.setVisible(False)
        self.warmup_epochs_spinbox.setVisible(False)
        self.warmup_momentum_label.setVisible(False)
        self.warmup_momentum_spinbox.setVisible(False)
        row += 1

        # --- Project Name ---
        proj_header = QLabel("Output")
        proj_header.setStyleSheet("font-weight: bold; margin-top: 6px;")
        params_form_layout.addWidget(proj_header, row, 0, 1, 4)
        row += 1

        params_form_layout.addWidget(QLabel("Project Name:"), row, 0)
        self.train_project_name_input = QComboBox()
        self.train_project_name_input.setEditable(True)
        self.train_project_name_input.addItems(["yolo_gui_runs", "my_custom_project"])
        self.train_project_name_input.setCurrentText("yolo_gui_runs")
        params_form_layout.addWidget(self.train_project_name_input, row, 1, 1, 3)
        row += 1

        params_form_layout.addWidget(QLabel("Output Folder:"), row, 0)
        self.output_dir_label = QLabel(str(_APP_DIR / "trained_models_gui"))
        self.output_dir_label.setWordWrap(True)
        self.output_dir_label.setToolTip("Folder where the trained best.pt model will be copied after training")
        params_form_layout.addWidget(self.output_dir_label, row, 1, 1, 2)
        self.output_dir_button = QPushButton("Browse...")
        self.output_dir_button.clicked.connect(self._select_output_dir)
        params_form_layout.addWidget(self.output_dir_button, row, 3)

        params_group.setLayout(params_form_layout)
        layout.addWidget(params_group)

        # --- 3. Live Augmentations ---
        aug_group = QGroupBox("3. Live Augmentations")
        aug_group.setObjectName("contentGroup")
        aug_group.setCheckable(True)
        aug_group.setChecked(True)
        aug_group.toggled.connect(lambda on: self.log(f"Augmentations {'enabled' if on else 'disabled'}."))
        aug_main_layout = QVBoxLayout()

        # Deep scan button + status
        scan_row = QHBoxLayout()
        self.aug_scan_button = QPushButton(" Deep Scan Dataset (Suggest Optimal Settings)")
        self.aug_scan_button.setToolTip("Scans training images to analyze brightness, contrast, object sizes, and class balance to recommend settings")
        self.aug_scan_button.clicked.connect(self.run_augmentation_scan)
        scan_row.addWidget(self.aug_scan_button)
        self.aug_scan_status = QLabel("")
        scan_row.addWidget(self.aug_scan_status)
        scan_row.addStretch()
        aug_main_layout.addLayout(scan_row)

        self.aug_scan_progress = QProgressBar()
        self.aug_scan_progress.setMaximumHeight(12)
        self.aug_scan_progress.setValue(0)
        self.aug_scan_progress.hide()
        aug_main_layout.addWidget(self.aug_scan_progress)

        # Preset row
        preset_row = QHBoxLayout()
        preset_row.addWidget(QLabel("Preset:"))
        self.aug_preset_combo = QComboBox()
        self.aug_preset_combo.addItems(["None (disabled)", "Light", "Moderate", "Aggressive", "Suggested from Scan"])
        self.aug_preset_combo.setCurrentText("Moderate")
        self.aug_preset_combo.currentTextChanged.connect(self._apply_aug_preset)
        self.aug_preset_combo.currentTextChanged.connect(self._update_auto_patience)
        self.aug_preset_combo.currentTextChanged.connect(self._update_auto_close_mosaic)
        self.epochs_spinbox.valueChanged.connect(self._update_auto_patience)
        self.epochs_spinbox.valueChanged.connect(self._update_auto_close_mosaic)
        self.epochs_spinbox.valueChanged.connect(self._on_cos_lr_epochs_changed)
        self.cos_lr_combo.currentTextChanged.connect(self._on_cos_lr_epochs_changed)
        self._scan_recommended_settings = {}  # saved scan results
        self._aug_preset_applying = False  # flag to suppress "Custom" switch during preset apply
        # Disable "Suggested from Scan" until a scan has been run
        scan_idx = self.aug_preset_combo.findText("Suggested from Scan")
        self.aug_preset_combo.model().item(scan_idx).setEnabled(False)
        preset_row.addWidget(self.aug_preset_combo)
        preset_row.addStretch()
        aug_main_layout.addLayout(preset_row)

        # Build augmentation controls in a grid
        aug_grid = QGridLayout()
        aug_grid.setColumnStretch(1, 1)
        aug_grid.setColumnStretch(3, 1)

        # Helper to create a labeled double spinbox
        self.aug_spinboxes = {}

        def add_aug_spin(row, col_offset, label_text, key, min_val, max_val, default, step, decimals, tooltip):
            lbl = QLabel(label_text)
            lbl.setToolTip(tooltip)
            spin = QDoubleSpinBox()
            spin.setRange(min_val, max_val)
            spin.setValue(default)
            spin.setSingleStep(step)
            spin.setDecimals(decimals)
            spin.setToolTip(tooltip)
            aug_grid.addWidget(lbl, row, col_offset)
            aug_grid.addWidget(spin, row, col_offset + 1)
            self.aug_spinboxes[key] = spin

        # --- Color / HSV ---
        color_header = QLabel("Color Augmentations")
        color_header.setStyleSheet("font-weight: bold; margin-top: 4px;")
        aug_grid.addWidget(color_header, 0, 0, 1, 4)

        add_aug_spin(1, 0, "HSV-Hue:", "hsv_h", 0.0, 1.0, 0.015, 0.005, 4,
                     "Randomly shift hue channel. Higher = more color variation.")
        add_aug_spin(1, 2, "HSV-Saturation:", "hsv_s", 0.0, 1.0, 0.7, 0.05, 2,
                     "Randomly adjust saturation. Higher = more vivid/dull variation.")
        add_aug_spin(2, 0, "HSV-Value:", "hsv_v", 0.0, 1.0, 0.4, 0.05, 2,
                     "Randomly adjust brightness. Higher = more bright/dark variation.")

        # --- Geometric ---
        geo_header = QLabel("Geometric Augmentations")
        geo_header.setStyleSheet("font-weight: bold; margin-top: 8px;")
        aug_grid.addWidget(geo_header, 3, 0, 1, 4)

        add_aug_spin(4, 0, "Rotation (degrees):", "degrees", 0.0, 180.0, 0.0, 1.0, 1,
                     "Max rotation angle in degrees. 0 = no rotation.")
        add_aug_spin(4, 2, "Translate:", "translate", 0.0, 1.0, 0.1, 0.05, 2,
                     "Max translation as fraction of image size.")
        add_aug_spin(5, 0, "Scale:", "scale", 0.0, 2.0, 0.5, 0.05, 2,
                     "Random scale factor range (+/-). 0.5 means 50%-150% zoom.")
        add_aug_spin(5, 2, "Shear (degrees):", "shear", 0.0, 180.0, 0.0, 0.5, 1,
                     "Max shear angle in degrees.")
        add_aug_spin(6, 0, "Perspective:", "perspective", 0.0, 0.001, 0.0, 0.0001, 5,
                     "Perspective distortion factor. Keep very small (0-0.001).")

        # --- Flip ---
        flip_header = QLabel("Flip Augmentations")
        flip_header.setStyleSheet("font-weight: bold; margin-top: 8px;")
        aug_grid.addWidget(flip_header, 7, 0, 1, 4)

        add_aug_spin(8, 0, "Flip Left-Right:", "fliplr", 0.0, 1.0, 0.5, 0.1, 2,
                     "Probability of horizontal flip. 0.5 = 50% chance.")
        add_aug_spin(8, 2, "Flip Up-Down:", "flipud", 0.0, 1.0, 0.0, 0.1, 2,
                     "Probability of vertical flip. Usually 0 unless objects can appear upside-down.")

        # --- Advanced / Mosaic ---
        adv_header = QLabel("Advanced Augmentations")
        adv_header.setStyleSheet("font-weight: bold; margin-top: 8px;")
        aug_grid.addWidget(adv_header, 9, 0, 1, 4)

        add_aug_spin(10, 0, "Mosaic:", "mosaic", 0.0, 1.0, 1.0, 0.1, 2,
                     "Probability of 4-image mosaic. Combines multiple images. Great for small objects.")
        add_aug_spin(10, 2, "Mixup:", "mixup", 0.0, 1.0, 0.0, 0.05, 2,
                     "Probability of blending two images together. Helps with class confusion.")
        add_aug_spin(11, 0, "Copy-Paste:", "copy_paste", 0.0, 1.0, 0.0, 0.05, 2,
                     "Probability of copy-pasting objects from one image to another (segmentation tasks).")
        add_aug_spin(11, 2, "Erasing:", "erasing", 0.0, 1.0, 0.4, 0.05, 2,
                     "Probability of randomly erasing a portion of the image. Helps occlusion robustness.")
        add_aug_spin(12, 0, "Crop Fraction:", "crop_fraction", 0.1, 1.0, 1.0, 0.05, 2,
                     "Fraction of image to keep when cropping. 1.0 = no crop, 0.5 = crop to half.")

        aug_main_layout.addLayout(aug_grid)
        aug_group.setLayout(aug_main_layout)
        layout.addWidget(aug_group)
        self.aug_group = aug_group

        # Connect each spinbox to detect manual edits -> switch to "Custom"
        for spin in self.aug_spinboxes.values():
            spin.valueChanged.connect(self._on_aug_manual_change)

        # Apply the default preset
        self._apply_aug_preset("Moderate")

        action_group = QGroupBox("4. Start Training")
        action_group.setObjectName("contentGroup")
        action_layout = QVBoxLayout()

        start_buttons_layout = QHBoxLayout()
        self.train_button = QPushButton(
            self.get_icon("train_action"), " Start Training"
        )
        self.train_button.clicked.connect(self.start_training_process)
        self.train_button.setEnabled(False)
        start_buttons_layout.addWidget(self.train_button)

        self.resume_train_button = QPushButton(" Resume Previous Run")
        self.resume_train_button.setToolTip(
            "Resume an interrupted training run from its last checkpoint (last.pt).\n"
            "All original training settings are restored from the checkpoint."
        )
        self.resume_train_button.clicked.connect(self._resume_training)
        start_buttons_layout.addWidget(self.resume_train_button)
        action_layout.addLayout(start_buttons_layout)

        # Training progress bar
        self.training_progress_bar = QProgressBar()
        self.training_progress_bar.setRange(0, 100)
        self.training_progress_bar.setValue(0)
        self.training_progress_bar.setTextVisible(True)
        self.training_progress_bar.setFormat("Epoch %v / %m")
        self.training_progress_bar.setVisible(False)
        action_layout.addWidget(self.training_progress_bar)

        # ETA label
        self.training_eta_label = QLabel("")
        self.training_eta_label.setVisible(False)
        action_layout.addWidget(self.training_eta_label)

        # Pause/Resume and Export Latest buttons (hidden until training starts)
        train_controls_layout = QHBoxLayout()
        self.pause_resume_button = QPushButton(self.get_icon("stop_inference"), " Pause Training")
        self.pause_resume_button.setVisible(False)
        self.pause_resume_button.clicked.connect(self._toggle_training_pause)
        train_controls_layout.addWidget(self.pause_resume_button)

        self.export_latest_button = QPushButton(self.get_icon("model_export"), " Export Latest .pt")
        self.export_latest_button.setVisible(False)
        self.export_latest_button.clicked.connect(self._export_latest_checkpoint)
        train_controls_layout.addWidget(self.export_latest_button)

        self.stop_training_button = QPushButton(self.get_icon("webcam_stop"), " Stop Training")
        self.stop_training_button.setVisible(False)
        self.stop_training_button.clicked.connect(self._stop_training)
        train_controls_layout.addWidget(self.stop_training_button)
        action_layout.addLayout(train_controls_layout)

        self.train_status_label = QLabel("Status: Configure data and model first.")
        action_layout.addWidget(self.train_status_label)

        self.trained_model_path_display_label = QLabel(
            "Trained Model: Not yet trained."
        )
        self.trained_model_path_display_label.setWordWrap(True)
        action_layout.addWidget(self.trained_model_path_display_label)

        action_group.setLayout(action_layout)
        layout.addWidget(action_group)

        layout.addStretch()
        return page

    def create_extras_page(self) -> QWidget:
        DBG("create_extras_page() entered")
        page, layout = self.create_page_widget()
        page.setObjectName("ExtrasPage")

        # ── 1. Knowledge Distillation ──────────────────────────────────
        distill_group = QGroupBox("1. Knowledge Distillation")
        distill_group.setObjectName("contentGroup")
        distill_layout = QVBoxLayout()

        distill_desc = QLabel(
            "Train a smaller student model using true knowledge distillation (KD loss) "
            "against a larger teacher model on your original labeled dataset."
        )
        distill_desc.setWordWrap(True)
        distill_layout.addWidget(distill_desc)

        distill_grid = QGridLayout()

        distill_grid.addWidget(QLabel("Teacher Model (.pt):"), 0, 0)
        self.distill_teacher_label = QLabel("No teacher selected")
        self.distill_teacher_label.setWordWrap(True)
        distill_grid.addWidget(self.distill_teacher_label, 0, 1)
        self.distill_teacher_btn = QPushButton(" Browse...")
        self.distill_teacher_btn.clicked.connect(self._select_distill_teacher)
        distill_grid.addWidget(self.distill_teacher_btn, 0, 2)

        distill_grid.addWidget(QLabel("Student Model:"), 1, 0)
        self.distill_student_combo = QComboBox()
        self.distill_student_combo.addItems(get_yolo_models())
        self.distill_student_combo.setCurrentText("yolo11n.pt")
        distill_grid.addWidget(self.distill_student_combo, 1, 1, 1, 2)

        distill_grid.addWidget(QLabel("Dataset YAML:"), 2, 0)
        self.distill_dataset_label = QLabel("Will use Data tab dataset if set")
        self.distill_dataset_label.setWordWrap(True)
        distill_grid.addWidget(self.distill_dataset_label, 2, 1)
        self.distill_dataset_btn = QPushButton(" Browse...")
        self.distill_dataset_btn.clicked.connect(self._select_distill_dataset)
        distill_grid.addWidget(self.distill_dataset_btn, 2, 2)

        distill_grid.addWidget(QLabel("Epochs:"), 3, 0)
        self.distill_epochs_spinbox = QSpinBox()
        self.distill_epochs_spinbox.setRange(1, 1000)
        self.distill_epochs_spinbox.setValue(100)
        distill_grid.addWidget(self.distill_epochs_spinbox, 3, 1, 1, 2)

        distill_grid.addWidget(QLabel("Image Size:"), 4, 0)
        self.distill_imgsz_spinbox = QSpinBox()
        self.distill_imgsz_spinbox.setRange(_IMGSZ_TRAIN_MIN, _IMGSZ_TRAIN_MAX)
        self.distill_imgsz_spinbox.setSingleStep(32)
        self.distill_imgsz_spinbox.setValue(_DEFAULT_IMGSZ)
        distill_grid.addWidget(self.distill_imgsz_spinbox, 4, 1, 1, 2)

        distill_grid.addWidget(QLabel("Batch Size:"), 5, 0)
        _distill_batch_container = QWidget()
        _distill_batch_hbox = QHBoxLayout(_distill_batch_container)
        _distill_batch_hbox.setContentsMargins(0, 0, 0, 0)
        self.distill_batch_spinbox = QSpinBox()
        self.distill_batch_spinbox.setRange(1, 512)
        self.distill_batch_spinbox.setValue(_DEFAULT_BATCH_SIZE)
        self.distill_auto_batch_checkbox = QCheckBox("Auto")
        self.distill_auto_batch_checkbox.setChecked(False)
        self.distill_auto_batch_checkbox.toggled.connect(
            lambda checked: self.distill_batch_spinbox.setEnabled(not checked)
        )
        _distill_batch_hbox.addWidget(self.distill_batch_spinbox)
        _distill_batch_hbox.addWidget(self.distill_auto_batch_checkbox)
        distill_grid.addWidget(_distill_batch_container, 5, 1, 1, 2)

        distill_grid.addWidget(QLabel("KD Temperature:"), 6, 0)
        self.distill_temperature_spinbox = QDoubleSpinBox()
        self.distill_temperature_spinbox.setRange(1.0, 10.0)
        self.distill_temperature_spinbox.setSingleStep(0.5)
        self.distill_temperature_spinbox.setDecimals(1)
        self.distill_temperature_spinbox.setValue(4.0)
        self.distill_temperature_spinbox.setToolTip(
            "Softmax temperature for soft targets. Higher = softer probability distributions "
            "= more knowledge transferred. Recommended: 3.0–6.0."
        )
        distill_grid.addWidget(self.distill_temperature_spinbox, 6, 1, 1, 2)

        distill_grid.addWidget(QLabel("KD Alpha:"), 7, 0)
        self.distill_alpha_spinbox = QDoubleSpinBox()
        self.distill_alpha_spinbox.setRange(0.01, 0.99)
        self.distill_alpha_spinbox.setSingleStep(0.05)
        self.distill_alpha_spinbox.setDecimals(2)
        self.distill_alpha_spinbox.setValue(0.5)
        self.distill_alpha_spinbox.setToolTip(
            "Balance between detection loss and KD loss. "
            "0.0 = pure detection (no distillation), 1.0 = pure KD. Recommended: 0.3–0.7."
        )
        distill_grid.addWidget(self.distill_alpha_spinbox, 7, 1, 1, 2)

        distill_grid.addWidget(QLabel("Output Folder:"), 8, 0)
        self.distill_output_label = QLabel(str(_APP_DIR / "distillation_output"))
        self.distill_output_label.setWordWrap(True)
        distill_grid.addWidget(self.distill_output_label, 8, 1)
        self.distill_output_btn = QPushButton(" Browse...")
        self.distill_output_btn.clicked.connect(self._select_distill_output)
        distill_grid.addWidget(self.distill_output_btn, 8, 2)

        distill_layout.addLayout(distill_grid)

        _distill_btn_hbox = QHBoxLayout()
        self.distill_start_btn = QPushButton(" Start Distillation")
        self.distill_start_btn.clicked.connect(self._start_distillation)
        _distill_btn_hbox.addWidget(self.distill_start_btn)

        self.stop_distill_button = QPushButton(" Stop")
        self.stop_distill_button.setEnabled(False)
        self.stop_distill_button.clicked.connect(self._stop_distillation)
        _distill_btn_hbox.addWidget(self.stop_distill_button)

        distill_layout.addLayout(_distill_btn_hbox)

        self.distill_status_label = QLabel("Status: Ready")
        self.distill_status_label.setWordWrap(True)
        distill_layout.addWidget(self.distill_status_label)

        distill_group.setLayout(distill_layout)
        layout.addWidget(distill_group)

        # ── 2. Model Export ────────────────────────────────────────────
        export_group = QGroupBox("2. Model Export")
        export_group.setObjectName("contentGroup")
        export_layout = QVBoxLayout()

        export_desc = QLabel(
            "Export a trained .pt model to other formats for deployment on various platforms."
        )
        export_desc.setWordWrap(True)
        export_layout.addWidget(export_desc)

        export_grid = QGridLayout()

        export_grid.addWidget(QLabel("Model (.pt):"), 0, 0)
        self.export_model_label = QLabel("No model selected")
        self.export_model_label.setWordWrap(True)
        export_grid.addWidget(self.export_model_label, 0, 1)
        self.export_model_browse_btn = QPushButton(" Browse...")
        self.export_model_browse_btn.clicked.connect(self._select_export_model)
        export_grid.addWidget(self.export_model_browse_btn, 0, 2)

        export_grid.addWidget(QLabel("Export Format:"), 1, 0)
        self.export_format_combo = QComboBox()
        format_descriptions = {
            "onnx": "ONNX (Cross-platform)",
            "torchscript": "TorchScript",
            "engine": "TensorRT (NVIDIA GPU)",
            "coreml": "CoreML (Apple)",
            "openvino": "OpenVINO (Intel)",
            "tflite": "TensorFlow Lite (Mobile/Edge)",
            "edgetpu": "Edge TPU (Google Coral)",
            "tfjs": "TensorFlow.js (Browser)",
            "paddle": "PaddlePaddle",
            "ncnn": "NCNN (Mobile)",
            "saved_model": "TensorFlow SavedModel",
            "pb": "TensorFlow GraphDef",
        }
        for fmt in get_export_formats():
            self.export_format_combo.addItem(format_descriptions.get(fmt, fmt), fmt)
        export_grid.addWidget(self.export_format_combo, 1, 1, 1, 2)

        export_grid.addWidget(QLabel("Image Size (px):"), 2, 0)
        self.export_imgsz_spin = QSpinBox()
        self.export_imgsz_spin.setRange(_IMGSZ_TRAIN_MIN, _IMGSZ_EXPORT_MAX)
        self.export_imgsz_spin.setSingleStep(32)
        self.export_imgsz_spin.setValue(_DEFAULT_IMGSZ)
        export_grid.addWidget(self.export_imgsz_spin, 2, 1, 1, 2)

        export_layout.addLayout(export_grid)

        self.export_start_btn = QPushButton(" Export Model")
        self.export_start_btn.clicked.connect(self._run_export)
        export_layout.addWidget(self.export_start_btn)

        self.export_status_label = QLabel("Status: Ready")
        self.export_status_label.setWordWrap(True)
        export_layout.addWidget(self.export_status_label)

        export_group.setLayout(export_layout)
        layout.addWidget(export_group)

        # ── 3. Model Comparison ────────────────────────────────────────
        compare_group = QGroupBox("3. Model Comparison")
        compare_group.setObjectName("contentGroup")
        compare_layout = QVBoxLayout()

        compare_desc = QLabel(
            "Compare two models side-by-side using validation metrics. "
            "Each model's training dataset is auto-detected from its checkpoint — "
            "select a fallback YAML below for models without embedded dataset info."
        )
        compare_desc.setWordWrap(True)
        compare_layout.addWidget(compare_desc)

        compare_grid = QGridLayout()

        compare_grid.addWidget(QLabel("Model A (.pt):"), 0, 0)
        self.compare_model_a_label = QLabel("No model selected")
        self.compare_model_a_label.setWordWrap(True)
        compare_grid.addWidget(self.compare_model_a_label, 0, 1)
        self.compare_model_a_btn = QPushButton(" Browse...")
        self.compare_model_a_btn.clicked.connect(lambda: self._select_compare_model("A"))
        compare_grid.addWidget(self.compare_model_a_btn, 0, 2)

        compare_grid.addWidget(QLabel("Model B (.pt):"), 1, 0)
        self.compare_model_b_label = QLabel("No model selected")
        self.compare_model_b_label.setWordWrap(True)
        compare_grid.addWidget(self.compare_model_b_label, 1, 1)
        self.compare_model_b_btn = QPushButton(" Browse...")
        self.compare_model_b_btn.clicked.connect(lambda: self._select_compare_model("B"))
        compare_grid.addWidget(self.compare_model_b_btn, 1, 2)

        compare_grid.addWidget(QLabel("Dataset YAML:"), 2, 0)
        self.compare_dataset_label = QLabel("Auto-detect from checkpoint (fallback)")
        self.compare_dataset_label.setWordWrap(True)
        compare_grid.addWidget(self.compare_dataset_label, 2, 1)
        self.compare_dataset_btn = QPushButton(" Browse...")
        self.compare_dataset_btn.clicked.connect(self._select_compare_dataset)
        compare_grid.addWidget(self.compare_dataset_btn, 2, 2)

        compare_grid.addWidget(QLabel("Image Size:"), 3, 0)
        self.compare_imgsz_spin = QSpinBox()
        self.compare_imgsz_spin.setRange(_IMGSZ_TRAIN_MIN, _IMGSZ_EXPORT_MAX)
        self.compare_imgsz_spin.setSingleStep(32)
        self.compare_imgsz_spin.setValue(_DEFAULT_IMGSZ)
        compare_grid.addWidget(self.compare_imgsz_spin, 3, 1, 1, 2)

        compare_layout.addLayout(compare_grid)

        self.compare_start_btn = QPushButton(" Compare Models")
        self.compare_start_btn.clicked.connect(self._start_comparison)
        compare_layout.addWidget(self.compare_start_btn)

        self.compare_status_label = QLabel("Status: Ready")
        self.compare_status_label.setWordWrap(True)
        compare_layout.addWidget(self.compare_status_label)

        # Results table
        self.compare_results_label = QLabel("")
        self.compare_results_label.setWordWrap(True)
        self.compare_results_label.setTextFormat(Qt.RichText)
        self.compare_results_label.setVisible(False)
        compare_layout.addWidget(self.compare_results_label)

        compare_group.setLayout(compare_layout)
        layout.addWidget(compare_group)

        layout.addStretch()
        return page

    def create_settings_page(self) -> QWidget:
        DBG("create_settings_page() entered")
        page, layout = self.create_page_widget()
        page.setObjectName("SettingsPage")

        ultralytics_group = QGroupBox("Ultralytics Dependency Management")
        ultralytics_group.setObjectName("contentGroup")
        ult_layout = QVBoxLayout()
        self.ultralytics_status_label = QLabel("Ultralytics Status: Unknown")
        self.install_ultralytics_button = QPushButton(
            self.get_icon("yolo_icon"), " Install/Verify Ultralytics"
        )
        self.install_ultralytics_button.clicked.connect(
            self.manage_ultralytics_installation
        )
        ult_layout.addWidget(self.ultralytics_status_label)
        ult_layout.addWidget(self.install_ultralytics_button)
        ultralytics_group.setLayout(ult_layout)
        layout.addWidget(ultralytics_group)

        device_group = QGroupBox("Compute Device Configuration")
        device_group.setObjectName("contentGroup")
        device_layout = QHBoxLayout()
        device_layout.addWidget(QLabel("Select Default Compute Device:"))
        self.device_combo = QComboBox()
        self.populate_device_combo()
        device_layout.addWidget(self.device_combo)
        device_group.setLayout(device_layout)
        layout.addWidget(device_group)

        theme_group = QGroupBox("Appearance")
        theme_group.setObjectName("contentGroup")
        theme_layout = QHBoxLayout()
        theme_layout.addWidget(QLabel("UI Theme:"))
        self.theme_combo = QComboBox()
        self.theme_combo.addItems(["Light", "Dark (Dracula)", "SINX"])
        self.theme_combo.setCurrentText("SINX")
        self.theme_combo.currentTextChanged.connect(self.change_theme)
        theme_layout.addWidget(self.theme_combo)
        theme_group.setLayout(theme_layout)
        layout.addWidget(theme_group)

        layout.addStretch()
        return page

    def create_about_page(self) -> QWidget:
        DBG("create_about_page() entered")
        page, layout = self.create_page_widget()
        page.setObjectName("AboutPage")

        # Create a container for better styling
        content_container = QWidget()
        content_container.setObjectName("aboutContentContainer")
        content_container.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)  # Add this line
        content_layout = QVBoxLayout(content_container)
        content_layout.setContentsMargins(20, 20, 20, 20)
        content_layout.setSpacing(15)
        content_layout.setAlignment(Qt.AlignTop)  # Add this line

        # Title with improved styling
        title_label = QLabel("SinX Model Forge")
        title_label.setObjectName("pageTitle")
        title_label.setAlignment(Qt.AlignCenter)
        content_layout.addWidget(title_label)

        # Version with subtle styling
        version_label = QLabel(f"Version {self.APP_VERSION}")
        version_label.setObjectName("versionLabel")
        version_label.setAlignment(Qt.AlignCenter)
        content_layout.addWidget(version_label)

        content_layout.addSpacing(20)

        # Developed by section
        made_with_html = f"""
        <div style='text-align: center;'>
            <p style='font-size: 13pt; margin: 15px 0; line-height: 1.4;'>
                Developed by Sin City Elite Network
            </p>
        </div>
        """
        made_with_label = QLabel(made_with_html)
        made_with_label.setTextFormat(Qt.RichText)
        made_with_label.setAlignment(Qt.AlignCenter)
        content_layout.addWidget(made_with_label)

        content_layout.addSpacing(20)

        # Description with improved styling
        description_html = f"""
        <div style='text-align: center; padding: 0 20px;'>
            <p style='font-size: 11pt; line-height: 1.6; margin: 10px 0;'>
                SINX Model Forge is your all-in-one workbench for building, training,
                and deploying custom YOLO object detection and segmentation models.
            </p>
            <p style='font-size: 11pt; line-height: 1.6; margin: 10px 0;'>
                From raw datasets to production-ready exports &mdash; prepare data, train models,
                distill knowledge, compare performance, and export to any format.
            </p>
        </div>
        """
        description_label = QLabel(description_html)
        description_label.setTextFormat(Qt.RichText)
        description_label.setWordWrap(True)
        description_label.setAlignment(Qt.AlignCenter)
        content_layout.addWidget(description_label)

        # Add the content container to the main layout with stretch
        layout.addWidget(content_container, 1)  # Add stretch factor of 1
        layout.addStretch()

        return page

    def apply_stylesheet(self, theme: str = "light") -> None:
        DBG(f"apply_stylesheet: theme={theme!r}")
        self.current_theme = theme.lower().split(" ")[0]
        DBG(f"apply_stylesheet: resolved current_theme={self.current_theme!r}")

        font = QFont("SF Pro Display", 10)
        if sys.platform == "win32":
            font.setFamily("Segoe UI")
        elif sys.platform == "darwin":
            font.setFamily("SF Pro Display")
        else:
            font.setFamily("Cantarell")
        QApplication.setFont(font)

        match self.current_theme:
            case "light":
                p = self.light_palette
            case "sinx":
                p = self.sinx_palette
            case _:
                p = self.dracula_palette
        self.current_palette_colors = p

        # Add background image styling with theme-specific images
        bg_path = Path("icons") / "sinx_bg.png"

        if bg_path.exists():
            # Convert Windows path to URL format for Qt
            background_image_url = bg_path.as_posix()
            background_style = f"""
                /* Ensure the main container, the page itself, and the content overlay are transparent */
                QWidget#backgroundContainer, QWidget#HomePage {{ 
                    background-color: transparent; 
                    margin: 0;
                    padding: 0;
                }}

                QWidget#backgroundContainer {{
                    border-image: url({background_image_url}) 0 0 0 0 stretch stretch;
                    border-radius: 16px;
                    margin: 10px;
                }}

                QWidget#HomePage {{
                    min-height: 100%;
                }}

                QWidget#contentOverlay {{
                    background-color: rgba(0, 0, 0, 0.7);
                    border-radius: 8px;
                    margin: 8px;
                    padding: 10px;
                }}

                QLabel#pageTitle {{ 
                    color: white;
                    font-size: 28px; 
                    font-weight: bold; 
                    padding: 5px;
                    margin: 5px 0;
                    letter-spacing: 1px;
                }}

                QLabel#introText {{ 
                    color: white;
                    font-size: 10pt; 
                    line-height: 1.3;
                    margin: 5px 0;
                }}

                QGroupBox#statsGroup {{
                    background-color: rgba(0, 0, 0, 0.5);
                    border-radius: 8px;
                    color: white;
                    margin-top: 10px;
                    padding: 5px;
                }}

                QLabel#statsLabel {{
                    color: white;
                    font-size: 10pt;
                }}

                QLabel#statIcon {{
                    color: white;
                }}

                QGroupBox#statsGroup::title {{
                    color: white;
                    font-size: 10pt;
                }}
            """
            self.log(f"Background image loaded from: {background_image_url}")
        else:
            # Fallback style if image not found
            background_style = f"""
                 /* Ensure containers are transparent even without image if needed */
                 QWidget#backgroundContainer, QWidget#HomePage, QWidget#contentOverlay, QGroupBox#statsGroup {{ 
                     background-color: transparent; 
                     border: none; 
                 }}
                 QWidget#backgroundContainer {{
                     border-radius: 10px;
                     margin: 10px;
                 }}
            """
            self.log(f"Background image not found at: {bg_path}")

        qss = f"""
            {background_style}
            QMainWindow, QWidget#central_widget {{ background-color: {p["window_bg"]}; }}
            QWidget#HomePage, QWidget#DataPage, QWidget#TrainPage, QWidget#ExtrasPage, QWidget#SettingsPage, QWidget#AboutPage {{
                background-color: {p["window_bg"]}; 
            }}
            QScrollArea#pageScrollArea {{ background-color: transparent; border: none; }}
            QScrollArea#pageScrollArea > QWidget > QWidget {{ background-color: transparent; }} 
            
            QWidget#backgroundContainer {{
                background-color: transparent;
            }}

            /* About Page Specific Styling */
            QWidget#aboutContentContainer {{
                background-color: {p["group_bg"]};
                border-radius: 10px;
                border: 1px solid {p["border_color"]};
            }}
            QLabel#pageTitle {{ 
                font-size: 24px; 
                font-weight: bold; 
                color: {p["label_header_color"]}; 
                padding: 10px;
                margin: 10px 0;
            }}
            QLabel#versionLabel {{
                font-size: 11pt;
                color: {p["text_color"]};
                opacity: 0.8;
            }}
            QLabel#introText {{ 
                font-size: 11pt; 
                line-height: 1.4;
                color: {p["text_color"]}; 
                margin: 10px 0;
            }}

            QWidget#nav_widget {{ 
                background-color: {p["nav_bar_bg"]}; 
                border-top: 1px solid {p["border_color"]}; 
            }}
            QPushButton.navButton {{
                background-color: {p["nav_button_bg"]}; color: {p["nav_button_text"]};
                border: none; padding: 10px; font-size: 10pt; font-weight: bold;
            }}
            QPushButton.navButton:hover {{ background-color: {p["nav_button_hover_bg"]}; }}
            QPushButton.navButton:checked {{
                background-color: {p["nav_button_checked_bg"]};
                border-bottom: 3px solid {p["label_header_color"]}; 
            }}

            QGroupBox {{
                background-color: {p["group_bg"]}; border: 1px solid {p["border_color"]};
                border-radius: 8px; margin-top: 12px; padding: 10px; 
                font-weight: bold; color: {p["text_color"]};
            }}
            QGroupBox::title {{
                subcontrol-origin: margin; subcontrol-position: top left;
                padding: 8px 8px 5px 8px; top: -11px;
                color: {p["label_header_color"]}; font-size: 11pt;
                font-weight: bold;
            }}

            QLabel, QCheckBox {{ color: {p["text_color"]}; font-size: 9pt; }}
            QLabel#infoLabel {{ font-size: 10pt; font-weight: bold; color: {p["label_header_color"]}; }}
            
            /* Base button styling for all buttons */
            QPushButton {{
                background-color: {p["button_bg"]};
                color: {p["button_text"]};
                border: 1px solid {p["border_color"]};
                border-radius: 8px;
                padding: 8px 16px;
                font-size: 10pt;
                font-weight: 500;
                min-width: 120px;
            }}
            
            QPushButton:hover {{
                background-color: {p["button_hover_bg"]};
            }}
            
            QPushButton:pressed {{
                background-color: {p["button_pressed_bg"]};
            }}
            
            QPushButton:disabled {{
                background-color: {p["disabled_bg"]};
                color: {p["disabled_text"]};
                border-color: {p["disabled_text"]};
            }}

            /* Special button styles */
            QPushButton.navButton {{
                background-color: {p["nav_button_bg"]};
                color: {p["nav_button_text"]};
                border: none;
                padding: 10px;
                font-size: 10pt;
                font-weight: bold;
                min-width: 80px;
            }}
            
            QPushButton.navButton:hover {{
                background-color: {p["nav_button_hover_bg"]};
            }}
            
            QPushButton.navButton:checked {{
                background-color: {p["nav_button_checked_bg"]};
                border-bottom: 3px solid {p["label_header_color"]};
            }}

            QPushButton#consoleToggle {{
                background-color: {p["button_bg"]};
                border: none;
                border-radius: 10px;
                padding: 0px;
                margin: 0px;
                min-width: 36px;
                max-width: 36px;
            }}

            QPushButton#consoleToggle::before {{
                content: '';
                position: absolute;
                width: 16px;
                height: 16px;
                border-radius: 8px;
                background-color: white;
                top: 2px;
                left: 2px;
                transition: left 0.2s ease-in-out;
            }}

            QPushButton#consoleToggle:checked {{
                background-color: {p["label_header_color"]};
            }}

            QPushButton#consoleToggle:checked::before {{
                left: 18px;
            }}

            QPushButton#consoleToggle:hover {{
                background-color: {p["button_hover_bg"]};
            }}

            QPushButton#consoleToggle:checked:hover {{
                background-color: {p["button_hover_bg"]};
            }}

            QComboBox, QSpinBox, QDoubleSpinBox, QLineEdit {{
                background-color: {p["input_bg"]}; color: {p["text_color"]};
                border: 1px solid {p["input_border"]}; padding: 6px; 
                border-radius: 4px; min-height: 22px; 
            }}
            QComboBox::drop-down {{ border: none; subcontrol-origin: padding; subcontrol-position: top right; width: 15px; }}
            QComboBox::down-arrow {{
                image: url(icons/{self.current_theme if self.current_theme != "sinx" else "dark"}/dropdown_arrow.png);
            }}
            QComboBox QAbstractItemView {{ 
                background-color: {p["input_bg"]}; color: {p["text_color"]};
                border: 1px solid {p["input_border"]}; 
                selection-background-color: {p["label_header_color"]}; 
                selection-color: {p["window_bg"] if self.current_theme in ('dark', 'sinx') else p["text_color"]};
            }}

            QProgressBar {{
                border: 1px solid {p["border_color"]}; border-radius: 4px;
                text-align: center; color: {p["text_color"]};
                background-color: {p["input_bg"]}; 
            }}
            QProgressBar::chunk {{ 
                background-color: {p["label_header_color"]}; 
                border-radius: 3px; 
                margin: 1px; 
            }}

            QTextEdit {{ 
                background-color: {p["log_bg"]}; color: {p["log_text"]};
                border: 1px solid {p["border_color"]}; border-radius: 4px;
                font-family: "Monaco", "Consolas", "Courier New", monospace; font-size: 9pt;
            }}
            QWidget#logAreaWidget {{ background-color: {p["window_bg"]}; }} 

            QScrollBar:vertical {{ 
                border: none; background: {p["scroll_bar_bg"]}; 
                width: 12px; margin: 0px; border-radius: 6px;
            }}
            QScrollBar::handle:vertical {{ 
                background: {p["scroll_bar_handle"]}; min-height: 25px; 
                border-radius: 5px;
            }}
            QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {{ 
                border: none; background: none; height: 0px; 
            }}
            QScrollBar::up-arrow:vertical, QScrollBar::down-arrow:vertical {{ background: none; }}
            QScrollBar::add-page:vertical, QScrollBar::sub-page:vertical {{ background: none; }}


            QScrollBar:horizontal {{ 
                border: none; background: {p["scroll_bar_bg"]}; 
                height: 12px; margin: 0px; border-radius: 6px;
            }}
            QScrollBar::handle:horizontal {{ 
                background: {p["scroll_bar_handle"]}; min-width: 25px; 
                border-radius: 5px;
            }}
            QScrollBar::add-line:horizontal, QScrollBar::sub-line:horizontal {{ 
                 border: none; background: none; width: 0px; 
            }}
            QScrollBar::left-arrow:horizontal, QScrollBar::right-arrow:horizontal {{ background: none; }}
            QScrollBar::add-page:horizontal, QScrollBar::sub-page:horizontal {{ background: none; }}

            QWidget#videoContainer {{
                background-color: {p["group_bg"]};
                border: none;
                margin: 0px;
                padding: 0px;
            }}

            QWidget#toggleContainer {{
                background-color: transparent;
                border: none;
                margin: 0px;
                padding: 0px;
            }}
            
            QPushButton#downloadButton {{
                background-color: {p["button_bg"]};
                color: {p["button_text"]};
                border: 1px solid {p["border_color"]};
                border-radius: 8px;
                padding: 8px 16px;
                font-size: 10pt;
                font-weight: 500;
                min-width: 120px;
            }}
            
            QPushButton#downloadButton:hover {{
                background-color: {p["button_hover_bg"]};
            }}
            
            QPushButton#downloadButton:pressed {{
                background-color: {p["button_pressed_bg"]};
            }}
            
            QPushButton#downloadButton:disabled {{
                background-color: {p["disabled_bg"]};
                color: {p["disabled_text"]};
                border-color: {p["disabled_text"]};
            }}

            QWidget#downloadContainer {{
                background-color: transparent;
                border: none;
            }}

            QLabel#downloadSpinner {{
                background-color: transparent;
                border: none;
            }}

            QProgressBar#downloadProgressBar {{
                border: 1px solid {p["border_color"]};
                border-radius: 4px;
                text-align: center;
                color: {p["text_color"]};
                background-color: {p["input_bg"]};
                min-height: 20px;
                max-height: 20px;
            }}
            
            QProgressBar#downloadProgressBar::chunk {{
                background-color: {p["label_header_color"]};
                border-radius: 3px;
                margin: 1px;
            }}

            QWidget#statContainer {{
                padding: 8px;
                margin: 5px;
            }}

            QLabel#statsLabel {{
                font-size: 11pt;
                margin: 2px 0;
            }}

            QLabel#statIcon {{
                margin: 2px 0;
            }}
        """
        self.setStyleSheet(qss)
        self.update_all_icons()

    @pyqtSlot(str)
    def change_theme(self, theme_name_full: str) -> None:
        DBG(f"change_theme called: theme_name_full={theme_name_full!r}, current_theme={self.current_theme!r}")
        new_theme_base = theme_name_full.lower().split(" ")[0]
        if self.current_theme != new_theme_base:
            DBG(f"Theme change: {self.current_theme!r} -> {new_theme_base!r}")
            self.log(f"Changing theme to {theme_name_full}")
            # Update current_theme before applying stylesheet so get_icon uses the new theme
            self.current_theme = new_theme_base
            self.apply_stylesheet(
                self.current_theme
            )  # apply_stylesheet will now use the updated self.current_theme

            # Rebuild About page to reflect new theme colors in HTML links
            # This is a bit heavy, but ensures dynamic HTML content is updated.
            # A more granular update would require storing references to the specific labels.
            if hasattr(self, "stacked_widget") and hasattr(self, "about_page_index"):
                old_about_page = self.stacked_widget.widget(self.about_page_index)
                if old_about_page:
                    self.stacked_widget.removeWidget(old_about_page)
                    old_about_page.deleteLater()
                self.about_page = self.create_about_page()
                self.stacked_widget.insertWidget(self.about_page_index, self.about_page)
                # Ensure current page is maintained if it was the about page
                # self.stacked_widget.setCurrentIndex(self.about_page_index) # Or restore previous index

    @pyqtSlot(str)
    def log(self, message: str) -> None:
        log_message_formatted = f"[{time.strftime('%H:%M:%S')}] {message}"

        if hasattr(self, "log_text") and self.log_text:
            self.log_text.append(log_message_formatted)
            self.log_text.verticalScrollBar().setValue(
                self.log_text.verticalScrollBar().maximum()
            )
        else:
            print(f"LOG_EARLY: {log_message_formatted}")

    def _resolve_dataset_or_warn(self, explicit_path: Optional[str], fallback_label: Optional[QLabel] = None) -> Optional[str]:
        """Resolve a dataset YAML path: try explicit_path, fall back to Data tab, or show warning.
        Returns the resolved path, or None if unavailable (warning already shown)."""
        if explicit_path and Path(explicit_path).is_file():
            return explicit_path
        if self.data_yaml_path and Path(self.data_yaml_path).is_file():
            if fallback_label is not None:
                fallback_label.setText(self.data_yaml_path)
            return self.data_yaml_path
        QMessageBox.warning(self, "Dataset Missing", "Please select a dataset YAML file.")
        return None

    def update_ultralytics_status_display(self) -> None:
        if is_ultralytics_installed():
            self.ultralytics_status_label.setText("Ultralytics Status: Installed ✔️")
            self.install_ultralytics_button.setText(" Verify/Reinstall Ultralytics")
            self.install_ultralytics_button.setEnabled(True)
        else:
            self.ultralytics_status_label.setText(
                "Ultralytics Status: Not Installed ❌"
            )
            self.install_ultralytics_button.setText(" Install Ultralytics")
            self.install_ultralytics_button.setEnabled(True)

        if hasattr(self, "train_button") and self.train_button:
            self.train_button.setEnabled(
                is_ultralytics_installed() and self.data_yaml_path is not None
            )

    def populate_device_combo(self) -> None:
        DBG("populate_device_combo() entered")
        self.device_combo.clear()
        self.device_combo.addItem("cpu")
        if torch.cuda.is_available():
            for i in range(torch.cuda.device_count()):
                self.device_combo.addItem(f"cuda:{i} ({torch.cuda.get_device_name(i)})")
                DBG(f"Added device: cuda:{i} ({torch.cuda.get_device_name(i)})")
            self.device_combo.setCurrentIndex(1 if torch.cuda.device_count() > 0 else 0)
            self.log(f"Detected {torch.cuda.device_count()} CUDA device(s). Default: {self.device_combo.currentText()}")
        else:
            self.device_combo.setCurrentIndex(0)
            DBG("No CUDA; defaulting to CPU")
            self.log("No CUDA devices found. Using CPU.")

    def get_selected_device(self) -> str:
        device_text = self.device_combo.currentText()
        DBG(f"get_selected_device: device_combo text={device_text!r}")
        if device_text == "cpu":
            DBG("Returning device: cpu")
            return "cpu"
        elif "cuda" in device_text:
            result = device_text.split(" ")[0]
            DBG(f"Returning device: {result!r}")
            return result
        DBG("Falling back to device: cpu")
        return "cpu"

    @pyqtSlot()
    def manage_ultralytics_installation(self) -> None:
        self.install_ultralytics_button.setEnabled(False)
        self.log("Starting Ultralytics installation/verification process...")
        self.install_thread = InstallThread()
        self.install_thread.log_message.connect(self.log)
        self.install_thread.finished.connect(self.on_ultralytics_install_finished)
        self.install_thread.start()

    @pyqtSlot(bool, str)
    def on_ultralytics_install_finished(self, success: bool, message: str) -> None:
        self.log(message)
        self.update_ultralytics_status_display()
        self.populate_device_combo()

    @pyqtSlot()
    def select_dataset_zip(self) -> None:
        DBG("select_dataset_zip() entered")
        options = QFileDialog.Options()
        fileName, _ = QFileDialog.getOpenFileName(
            self, "Select Dataset Zip File", "", "Zip Files (*.zip)", options=options
        )
        if fileName:
            DBG(f"ZIP file selected: {fileName!r}")
            self.dataset_zip_path = fileName
            self.data_source_label.setText(f"ZIP: {Path(fileName).name}")
            self.data_info_label.setText("")
            self.log(f"Dataset ZIP selected: {fileName}")
            self._invalidate_scan_preset()
            self.data_yaml_path = None
            self.data_yaml_path_label.setText("Data YAML: Not generated yet.")
            self.train_button.setEnabled(False)
            self.start_data_preparation()
        else:
            self.log("Dataset selection cancelled.")

    @pyqtSlot()
    def select_dataset_yaml(self) -> None:
        DBG("select_dataset_yaml() entered")
        options = QFileDialog.Options()
        fileName, _ = QFileDialog.getOpenFileName(
            self, "Select Data YAML File", "", "YAML Files (*.yaml *.yml)", options=options
        )
        if not fileName:
            DBG("YAML selection cancelled by user")
            self.log("YAML selection cancelled.")
            return

        DBG(f"YAML file selected: {fileName!r}")
        self.log(f"Loading YAML: {fileName}")
        self._invalidate_scan_preset()
        try:
            with open(fileName, "r", encoding="utf-8") as f:
                data = yaml.safe_load(f)

            # Validate required fields
            missing = []
            if "train" not in data:
                missing.append("train")
            if "val" not in data:
                missing.append("val")
            if "names" not in data and "nc" not in data:
                missing.append("names or nc")
            if missing:
                msg = f"YAML is missing required fields: {', '.join(missing)}"
                self.log(f"Error: {msg}")
                QMessageBox.warning(self, "Invalid YAML", msg)
                return

            # Resolve paths - if 'path' key exists, use it; otherwise use the YAML's parent dir
            base_path = resolve_yaml_base_path(fileName)

            # Check that train/val directories actually exist
            train_path = str(Path(base_path, data["train"]))
            val_path = str(Path(base_path, data["val"]))

            warnings: List[str] = []
            if not Path(train_path).exists():
                warnings.append(f"Train path not found: {train_path}")
            if not Path(val_path).exists():
                warnings.append(f"Val path not found: {val_path}")

            if warnings:
                self.log(f"Warning: {'; '.join(warnings)}")

            # Count images if paths exist
            info_parts = []
            names = data.get("names", [])
            nc = data.get("nc", len(names) if isinstance(names, list) else 0)
            info_parts.append(f"{nc} classes")
            if Path(train_path).exists():
                train_count = len([f for f in os.listdir(train_path) if f.lower().endswith(SUPPORTED_IMG_EXTENSIONS)])
                info_parts.append(f"{train_count} train images")
            if Path(val_path).exists():
                val_count = len([f for f in os.listdir(val_path) if f.lower().endswith(SUPPORTED_IMG_EXTENSIONS)])
                info_parts.append(f"{val_count} val images")

            self.data_yaml_path = str(Path(fileName).resolve())
            self.data_source_label.setText(f"YAML: {Path(fileName).name}")
            self.data_yaml_path_label.setText(f"Data YAML: {Path(fileName).name}")
            self.data_info_label.setText(" | ".join(info_parts))
            self.data_prep_status_label.setText("Status: Data Ready \u2714\ufe0f")
            self.data_prep_progress.setValue(100)
            self.log(f"YAML loaded successfully: {self.data_yaml_path} ({', '.join(info_parts)})")

            if hasattr(self, "train_button"):
                self.train_button.setEnabled(is_ultralytics_installed())

            self.run_dataset_analysis()

        except Exception as e:
            self.log(f"Error loading YAML: {e}")
            QMessageBox.warning(self, "YAML Error", f"Failed to load YAML file:\n{e}")

    @pyqtSlot()
    def select_dataset_folder(self) -> None:
        DBG("select_dataset_folder() entered")
        folder = QFileDialog.getExistingDirectory(self, "Select Dataset Folder")
        if not folder:
            DBG("Folder selection cancelled by user")
            self.log("Folder selection cancelled.")
            return

        DBG(f"Dataset folder selected: {folder!r}")
        self.log(f"Dataset folder selected: {folder}")
        self._invalidate_scan_preset()
        self.data_source_label.setText(f"Folder: {Path(folder).name}")
        self.data_info_label.setText("")
        self.data_yaml_path = None
        self.data_yaml_path_label.setText("Data YAML: Not generated yet.")
        if hasattr(self, "train_button"):
            self.train_button.setEnabled(False)

        self.data_prep_status_label.setText("Status: Preparing dataset from folder...")
        self.data_prep_progress.setValue(0)

        data_processing_subdir = str(Path(self.work_dir) / "dataset_processing" / Path(folder).name)
        try:
            if Path(data_processing_subdir).exists():
                shutil.rmtree(data_processing_subdir)
            Path(data_processing_subdir).mkdir(parents=True, exist_ok=True)
        except OSError as e:
            self.log(f"Error managing data processing directory: {e}")
            self.data_prep_status_label.setText("Status: Directory error \u274c")
            return

        self.data_prep_thread = FolderDataPrepThread(folder, data_processing_subdir)
        self.data_prep_thread.log_message.connect(self.log)
        self.data_prep_thread.progress.connect(self.update_data_prep_display)
        self.data_prep_thread.finished.connect(self.on_data_prep_complete)
        self.data_prep_thread.start()

    def start_data_preparation(self) -> None:
        if not self.dataset_zip_path:
            self.log("Error: No dataset ZIP file selected.")
            self.data_prep_status_label.setText("Status: Select a dataset first ❌")
            return

        self.log("Starting data preparation thread...")
        self.data_prep_status_label.setText("Status: Preparing dataset...")
        self.data_prep_progress.setValue(0)

        data_processing_subdir = str(Path(self.work_dir) / "dataset_processing" / Path(self.dataset_zip_path).stem)
        try:
            if Path(data_processing_subdir).exists():
                shutil.rmtree(data_processing_subdir)  # Clean before use
            Path(data_processing_subdir).mkdir(parents=True, exist_ok=True)
        except OSError as e:
            self.log(f"Error managing data processing directory: {e}")
            self.data_prep_status_label.setText(f"Status: Directory error ❌")
            return

        self.data_prep_thread = DataPrepThread(
            self.dataset_zip_path, data_processing_subdir
        )
        self.data_prep_thread.log_message.connect(self.log)
        self.data_prep_thread.progress.connect(self.update_data_prep_display)
        self.data_prep_thread.finished.connect(self.on_data_prep_complete)
        self.data_prep_thread.start()

    @pyqtSlot(str, int)
    def update_data_prep_display(self, message: str, value: int) -> None:
        self.data_prep_status_label.setText(f"Status: {message}")
        self.data_prep_progress.setValue(value)

    @pyqtSlot(bool, str)
    def on_data_prep_complete(self, success: bool, path_or_message: str) -> None:
        if success:
            self.data_yaml_path = path_or_message
            self.log(f"Data preparation successful. YAML config: {self.data_yaml_path}")
            self.data_prep_status_label.setText("Status: Data Ready ✔️")
            self.data_yaml_path_label.setText(
                f"Data YAML: {Path(self.data_yaml_path).name}"
            )
            if hasattr(self, "train_button"):
                self.train_button.setEnabled(is_ultralytics_installed())
            self.run_dataset_analysis()
        else:
            self.log(f"Data preparation failed: {path_or_message}")
            self.data_prep_status_label.setText(
                f"Status: Failed ❌ ({path_or_message})"
            )
            self.data_yaml_path_label.setText("Data YAML: Generation failed.")
            if hasattr(self, "train_button"):
                self.train_button.setEnabled(False)
        self.data_prep_progress.setValue(100 if success else 0)

    def run_dataset_analysis(self) -> None:
        """Launch background analysis of the current dataset."""
        if not self.data_yaml_path:
            return
        self.dataset_stats_label.setText("Analyzing dataset...")
        self.dataset_class_table_label.setText("")
        self.pie_chart_label.clear()
        self.log("Starting dataset analysis...")
        self.analysis_thread = DatasetAnalysisThread(self.data_yaml_path)
        self.analysis_thread.log_message.connect(self.log)
        self.analysis_thread.finished.connect(self.on_dataset_analysis_complete)
        self.analysis_thread.start()

    @pyqtSlot(dict)
    def on_dataset_analysis_complete(self, results: Dict[str, Any]) -> None:
        """Populate the analysis UI with scan results."""
        total_img = results["total_images"]
        total_lbl = results["total_labels"]
        total_bg = results["total_backgrounds"]
        total_obj = results["total_objects"]
        class_counts = results["class_counts"]
        class_names = results["class_names"]
        splits = results["splits"]

        if total_img == 0:
            self.dataset_stats_label.setText("No images found in dataset.")
            self.log("Dataset analysis complete: no images found.")
            return

        # Build summary stats HTML
        p = self.current_palette_colors
        text_color = p.get("text_color", "#f8f8f2")
        header_color = p.get("label_header_color", "#007AFF")

        split_parts = []
        for name, info in splits.items():
            split_parts.append(f"{name}: {info['images']} imgs")

        stats_html = f"""
        <div style="color: {text_color}; font-size: 10pt;">
            <b style="color: {header_color};">Overview</b><br>
            Total Images: <b>{total_img:,}</b> &nbsp;|&nbsp;
            Label Files: <b>{total_lbl:,}</b> &nbsp;|&nbsp;
            Unlabeled/Background: <b>{total_bg:,}</b><br>
            Total Annotations (boxes): <b>{total_obj:,}</b> &nbsp;|&nbsp;
            Classes: <b>{len(class_counts)}</b><br>
            Splits: {" &nbsp;|&nbsp; ".join(split_parts)}
        </div>
        """
        self.dataset_stats_label.setText(stats_html)

        # Build per-class breakdown table
        if class_counts:
            rows = ""
            for cls_id in sorted(class_counts.keys()):
                name = class_names.get(cls_id, f"class_{cls_id}")
                count = class_counts[cls_id]
                pct = (count / total_obj * 100) if total_obj > 0 else 0
                rows += f"<tr><td style='padding: 2px 10px;'>{cls_id}</td><td style='padding: 2px 10px;'>{name}</td><td style='padding: 2px 10px; text-align: right;'>{count:,}</td><td style='padding: 2px 10px; text-align: right;'>{pct:.1f}%</td></tr>"

            table_html = f"""
            <div style="color: {text_color}; font-size: 9pt; margin-top: 6px;">
                <b style="color: {header_color};">Per-Class Breakdown</b>
                <table style="margin-top: 4px;">
                    <tr style="color: {header_color};">
                        <th style="padding: 2px 10px; text-align: left;">ID</th>
                        <th style="padding: 2px 10px; text-align: left;">Class</th>
                        <th style="padding: 2px 10px; text-align: right;">Count</th>
                        <th style="padding: 2px 10px; text-align: right;">%</th>
                    </tr>
                    {rows}
                </table>
            </div>
            """
            self.dataset_class_table_label.setText(table_html)

        # Set pie chart
        if results["pie_chart_pixmap"]:
            self.pie_chart_label.setPixmap(results["pie_chart_pixmap"])

        self.log(f"Dataset analysis complete: {total_img:,} images, {total_obj:,} annotations, {len(class_counts)} classes.")

    @pyqtSlot(str)
    def _apply_aug_preset(self, preset_name: str) -> None:
        """Apply augmentation preset values."""
        DBG(f"_apply_aug_preset: preset_name={preset_name!r}")
        presets = {
            "None (disabled)": {
                "hsv_h": 0, "hsv_s": 0, "hsv_v": 0,
                "degrees": 0, "translate": 0, "scale": 0, "shear": 0, "perspective": 0,
                "fliplr": 0, "flipud": 0,
                "mosaic": 0, "mixup": 0, "copy_paste": 0, "erasing": 0, "crop_fraction": 1.0,
            },
            "Light": {
                "hsv_h": 0.01, "hsv_s": 0.3, "hsv_v": 0.2,
                "degrees": 0, "translate": 0.05, "scale": 0.2, "shear": 0, "perspective": 0,
                "fliplr": 0.5, "flipud": 0,
                "mosaic": 0.5, "mixup": 0, "copy_paste": 0, "erasing": 0.1, "crop_fraction": 1.0,
            },
            "Moderate": {
                "hsv_h": 0.015, "hsv_s": 0.7, "hsv_v": 0.4,
                "degrees": 0, "translate": 0.1, "scale": 0.5, "shear": 0, "perspective": 0,
                "fliplr": 0.5, "flipud": 0,
                "mosaic": 1.0, "mixup": 0, "copy_paste": 0, "erasing": 0.4, "crop_fraction": 1.0,
            },
            "Aggressive": {
                "hsv_h": 0.02, "hsv_s": 0.9, "hsv_v": 0.5,
                "degrees": 10.0, "translate": 0.15, "scale": 0.7, "shear": 3.0, "perspective": 0.0003,
                "fliplr": 0.5, "flipud": 0.1,
                "mosaic": 1.0, "mixup": 0.2, "copy_paste": 0.2, "erasing": 0.5, "crop_fraction": 0.8,
            },
        }
        self._aug_preset_applying = True
        if preset_name == "Suggested from Scan" and self._scan_recommended_settings:
            DBG(f"Applying scan-recommended settings: {self._scan_recommended_settings}")
            for key, val in self._scan_recommended_settings.items():
                if key in self.aug_spinboxes:
                    self.aug_spinboxes[key].setValue(val)
            self.log(f"Augmentation preset applied: {preset_name}")
        elif preset_name in presets:
            DBG(f"Applying preset values for {preset_name!r}: {presets[preset_name]}")
            for key, val in presets[preset_name].items():
                if key in self.aug_spinboxes:
                    self.aug_spinboxes[key].setValue(val)
            self.log(f"Augmentation preset applied: {preset_name}")
        else:
            DBG(f"_apply_aug_preset: preset_name={preset_name!r} not in presets dict and no scan results; no-op")
        self._aug_preset_applying = False

    def _invalidate_scan_preset(self) -> None:
        """Clear saved scan results and disable 'Suggested from Scan' in the combo."""
        self._scan_recommended_settings = {}
        scan_idx = self.aug_preset_combo.findText("Suggested from Scan")
        if scan_idx != -1:
            self.aug_preset_combo.model().item(scan_idx).setEnabled(False)
            # If currently selected, fall back to Moderate
            if self.aug_preset_combo.currentText() == "Suggested from Scan":
                self.aug_preset_combo.setCurrentText("Moderate")

    @pyqtSlot(float)
    def _on_aug_manual_change(self) -> None:
        """When user manually tweaks any aug spinbox, switch preset to Custom."""
        if self._aug_preset_applying:
            return
        current = self.aug_preset_combo.currentText()
        DBG(f"_on_aug_manual_change: current preset={current!r}")
        if current != "Custom":
            DBG(f"Switching aug preset from {current!r} to 'Custom'")
            self.aug_preset_combo.blockSignals(True)
            # Ensure Custom is in the combo
            if self.aug_preset_combo.findText("Custom") == -1:
                self.aug_preset_combo.addItem("Custom")
            self.aug_preset_combo.setCurrentText("Custom")
            self.aug_preset_combo.blockSignals(False)
            self._update_auto_patience()
            self._update_auto_close_mosaic()
            self.log("Augmentation settings manually adjusted (Custom).")

    def _get_aug_params(self) -> Dict[str, Any]:
        """Collect current augmentation values from the UI into a dict."""
        DBG(f"_get_aug_params(): aug_group.isChecked()={self.aug_group.isChecked()}")
        if not self.aug_group.isChecked():
            DBG("Augmentations disabled; returning {}")
            return {}
        # crop_fraction is deprecated in modern Ultralytics for detection tasks
        # and can cause division-by-zero errors — exclude it
        result = {key: spin.value() for key, spin in self.aug_spinboxes.items()
                  if key != "crop_fraction"}
        DBG(f"_get_aug_params() returning: {result}")
        return result

    @pyqtSlot()
    def run_augmentation_scan(self) -> None:
        """Launch deep scan of dataset to recommend augmentation settings."""
        DBG(f"run_augmentation_scan(): data_yaml_path={self.data_yaml_path!r}")
        if not self.data_yaml_path:
            DBGW("run_augmentation_scan: no data_yaml_path; aborting")
            QMessageBox.warning(self, "No Dataset", "Load a dataset on the Data tab first.")
            return

        self.aug_scan_button.setEnabled(False)
        self.aug_scan_status.setText("Scanning...")
        self.aug_scan_progress.show()
        self.aug_scan_progress.setValue(0)
        DBG(f"Starting AugmentationScanThread for yaml: {self.data_yaml_path!r}")
        self.log("Starting augmentation scan on dataset...")

        self.aug_scan_thread = AugmentationScanThread(self.data_yaml_path)
        self.aug_scan_thread.log_message.connect(self.log)
        self.aug_scan_thread.progress.connect(self._on_aug_scan_progress)
        self.aug_scan_thread.finished.connect(self._on_aug_scan_complete)
        self.aug_scan_thread.start()

    @pyqtSlot(str, int)
    def _on_aug_scan_progress(self, msg: str, pct: int) -> None:
        self.aug_scan_status.setText(msg)
        self.aug_scan_progress.setValue(pct)

    @pyqtSlot(dict)
    def _on_aug_scan_complete(self, recommendations: Dict[str, Any]) -> None:
        DBG(f"_on_aug_scan_complete: recommendations keys={list(recommendations.keys())}")
        self.aug_scan_button.setEnabled(True)
        self.aug_scan_progress.hide()

        if not recommendations or "_scan_summary" not in recommendations:
            DBGW("_on_aug_scan_complete: empty/invalid recommendations; scan may have failed")
            self.aug_scan_status.setText("Scan failed or no data.")
            return

        summary = recommendations.pop("_scan_summary")
        DBG(f"Scan summary: {summary}")
        self.aug_scan_status.setText(
            f"Done! Scanned {summary['images_scanned']:,} images. "
            f"Settings applied."
        )

        # Save scan results and apply them
        self._scan_recommended_settings = dict(recommendations)

        # Enable "Suggested from Scan" in the combo
        scan_idx = self.aug_preset_combo.findText("Suggested from Scan")
        self.aug_preset_combo.model().item(scan_idx).setEnabled(True)

        self.aug_preset_combo.blockSignals(True)
        self.aug_preset_combo.setCurrentText("Suggested from Scan")
        self.aug_preset_combo.blockSignals(False)

        self._aug_preset_applying = True
        for key, val in recommendations.items():
            if key in self.aug_spinboxes:
                self.aug_spinboxes[key].setValue(val)
        self._aug_preset_applying = False

        self.log(
            f"Augmentation scan summary: "
            f"brightness={summary['avg_brightness']}, contrast={summary['avg_contrast']}, "
            f"aspect={summary['avg_aspect_ratio']}, objs/img={summary['avg_objects_per_image']}, "
            f"imbalance={summary['class_imbalance_ratio']}x, "
            f"small_obj={summary['small_object_fraction']:.1%}, spatial_bias={summary['spatial_bias']}"
        )

    def _auto_select_cache_mode(self) -> str:
        """Estimate dataset decoded size and pick RAM or Disk cache.

        Uses 87% of available RAM as the threshold. If the estimated decoded
        image size fits, returns 'RAM'; otherwise returns 'Disk'.
        """
        try:
            import psutil

            with open(self.data_yaml_path, "r", encoding="utf-8") as f:
                data = yaml.safe_load(f)

            base_path = resolve_yaml_base_path(self.data_yaml_path)

            train_rel = data.get("train", "").replace("/", os.sep)
            train_dir = str(Path(base_path, train_rel))

            if not Path(train_dir).is_dir():
                self.log("Auto cache: train directory not found, defaulting to Disk.")
                return "Disk"

            # Estimate decoded image size from file sizes
            # JPEG/PNG files decompress to roughly 10-20x their file size as raw BGR
            # We use a conservative 15x multiplier as a middle estimate
            total_file_bytes = 0
            img_count = 0
            for f in os.listdir(train_dir):
                if f.lower().endswith(SUPPORTED_IMG_EXTENSIONS):
                    total_file_bytes += os.path.getsize(str(Path(train_dir) / f))
                    img_count += 1

            if img_count == 0:
                return "Disk"

            estimated_decoded_bytes = total_file_bytes * _DECODED_IMAGE_SIZE_MULTIPLIER
            available_ram = psutil.virtual_memory().available
            threshold = available_ram * _RAM_CACHE_THRESHOLD_FRACTION

            self.log(f"Auto cache: {img_count} images, "
                     f"estimated decoded ~{estimated_decoded_bytes / (1024**3):.1f} GB, "
                     f"available RAM ~{available_ram / (1024**3):.1f} GB "
                     f"(87% threshold = {threshold / (1024**3):.1f} GB).")

            if estimated_decoded_bytes <= threshold:
                return "RAM"
            else:
                return "Disk"

        except Exception as e:
            self.log(f"Auto cache: error estimating ({e}), defaulting to Disk.")
            return "Disk"

    @pyqtSlot()
    def _select_output_dir(self) -> None:
        DBG("_select_output_dir() called")
        folder = QFileDialog.getExistingDirectory(self, "Select Output Folder for Trained Model")
        if folder:
            DBG(f"Output folder selected: {folder!r}")
            self.output_dir_label.setText(folder)
            self.log(f"Output folder set to: {folder}")

    @pyqtSlot()
    def start_training_process(self) -> None:
        DBG("start_training_process() entered")
        DBG(f"  data_yaml_path={self.data_yaml_path!r}")
        DBG(f"  is_ultralytics_installed()={is_ultralytics_installed()}")
        if not self.data_yaml_path or not Path(self.data_yaml_path).is_file():
            DBGW("start_training_process: data_yaml_path is None/missing — aborting")
            self.log("Error: Dataset not prepared or YAML file not found.")
            self.train_status_label.setText("Status: Prepare dataset first ❌")
            QMessageBox.warning(
                self,
                "Dataset Missing",
                "Please prepare a dataset on the 'Data' tab first.\n\n"
                "If you already loaded a YAML, the file may have been moved or deleted.",
            )
            return
        if not is_ultralytics_installed():
            self.log("Error: Ultralytics is not installed. Cannot start training.")
            self.train_status_label.setText(
                "Status: Install Ultralytics from Settings ❌"
            )
            QMessageBox.warning(
                self,
                "Ultralytics Missing",
                "Ultralytics is not installed. Please install it from the 'Settings' tab.",
            )
            return

        self.train_button.setEnabled(False)
        self.resume_train_button.setEnabled(False)
        self.train_status_label.setText("Status: Starting training...")
        self.log("Initiating training...")

        model_to_train = self.train_model_combo.currentText()
        device_to_use = self.get_selected_device()
        project_name = self.train_project_name_input.currentText().strip()
        if not project_name:
            project_name = "yolo_gui_runs"
            DBGW("start_training_process: project name was empty; defaulted to 'yolo_gui_runs'")
            self.log("Project name was empty, defaulting to 'yolo_gui_runs'.")
            self.train_project_name_input.setCurrentText(project_name)

        DBG(f"  model_to_train={model_to_train!r}, device_to_use={device_to_use!r}, project_name={project_name!r}")

        # Collect training parameters
        train_params = {
            "epochs": self.epochs_spinbox.value(),
            "imgsz": self.imgsz_spinbox.value(),
            "batch": -1 if self.auto_batch_checkbox.isChecked() else self.batch_spinbox.value(),
            "workers": self.workers_spinbox.value(),
            "amp": self.amp_checkbox.isChecked(),
            "patience": self.patience_spinbox.value(),
            "close_mosaic": self.close_mosaic_spinbox.value(),
            "cos_lr": self._resolve_cos_lr(),
        }
        DBG(f"  Initial train_params: {train_params}")

        # Validate close_mosaic against epoch count — if ≥ epochs it never fires
        _cm = train_params["close_mosaic"]
        _ep = train_params["epochs"]
        if _cm > 0 and _cm >= _ep:
            reply = QMessageBox.question(
                self, "Close Mosaic Won't Trigger",
                f"close_mosaic ({_cm}) is greater than or equal to the epoch count ({_ep}).\n\n"
                f"Mosaic augmentation will never be disabled during training, which may "
                f"slightly reduce final accuracy. Set close_mosaic below {_ep}, or 0 to disable it.\n\n"
                f"Continue anyway?",
                QMessageBox.Yes | QMessageBox.No,
                QMessageBox.No,
            )
            if reply != QMessageBox.Yes:
                self.train_button.setEnabled(True)
                self.resume_train_button.setEnabled(True)
                self.train_status_label.setText("Status: Ready")
                return

        # Optimizer & learning rate
        if self.auto_lr_checkbox.isChecked():
            train_params["optimizer"] = "auto"
            DBG("  auto_lr: optimizer=auto")
        else:
            train_params["optimizer"] = "SGD"
            train_params["lr0"] = self.lr0_spinbox.value()
            train_params["lrf"] = self.lrf_spinbox.value()
            train_params["warmup_epochs"] = self.warmup_epochs_spinbox.value()
            train_params["warmup_momentum"] = self.warmup_momentum_spinbox.value()
            DBG(f"  manual_lr: optimizer=SGD, lr0={train_params['lr0']}, lrf={train_params['lrf']}, "
                f"warmup_epochs={train_params['warmup_epochs']}, warmup_momentum={train_params['warmup_momentum']}")
        # Dataset caching
        cache_mode = self.cache_combo.currentText()
        DBG(f"  cache_mode from combo: {cache_mode!r}")
        if cache_mode == "Auto":
            cache_mode = self._auto_select_cache_mode()
            DBG(f"  auto_select_cache_mode() returned: {cache_mode!r}")
            self.log(f"Auto cache: selected '{cache_mode}'.")
        match cache_mode:
            case "RAM":
                train_params["cache"] = "ram"
                DBG("  cache=ram")
            case "Disk":
                train_params["cache"] = "disk"
                DBG("  cache=disk")
            case _:
                DBG(f"  cache mode '{cache_mode}' -> no cache param set (off)")

        # Dynamic image size = multi_scale in Ultralytics
        # multi_scale is a float (0.0-1.0) representing ± range around imgsz.
        # Ultralytics formula: randrange(imgsz*(1-ms), imgsz*(1+ms)+stride)
        # So we set imgsz to the midpoint and calculate ms from the user's min/max.
        if self.dynamic_imgsz_checkbox.isChecked():
            dyn_min = self.dynamic_min_spinbox.value()
            dyn_max = self.dynamic_max_spinbox.value()
            DBG(f"  dynamic_imgsz checked: dyn_min={dyn_min}, dyn_max={dyn_max}")
            if dyn_min >= dyn_max:
                DBGW(f"  dynamic imgsz invalid: dyn_min={dyn_min} >= dyn_max={dyn_max}")
                QMessageBox.warning(self, "Invalid Range",
                                    "Dynamic min size must be less than max size.")
                self.train_button.setEnabled(True)
                self.resume_train_button.setEnabled(True)
                self.train_status_label.setText("Status: Ready")
                return
            midpoint = (dyn_min + dyn_max) / 2
            ms = (dyn_max - dyn_min) / (dyn_min + dyn_max)  # e.g. (960-320)/1280 = 0.5
            ms = round(min(ms, 0.9), 3)  # clamp to 0.9 to avoid 0-size images
            train_params["imgsz"] = int(midpoint)
            train_params["multi_scale"] = ms
            DBG(f"  dynamic imgsz: midpoint={midpoint}, ms={ms}, final_imgsz={train_params['imgsz']}")

        # Gradient accumulation via nbs (nominal batch size)
        if self.grad_accum_checkbox.isChecked():
            train_params["nbs"] = self.grad_accum_spinbox.value()
            DBG(f"  grad_accum nbs={train_params['nbs']}")

        aug_params = self._get_aug_params()
        DBG(f"  aug_params collected: {aug_params}")

        output_dir = self.output_dir_label.text()
        DBG(f"  output_dir={output_dir!r}")

        # Log training configuration summary
        batch_str = 'auto' if train_params['batch'] == -1 else train_params['batch']
        accum_str = f", effective_batch(nbs)={train_params['nbs']}" if 'nbs' in train_params else ""
        self.log(f"Training config: model={model_to_train}, device={device_to_use}, "
                 f"epochs={train_params['epochs']}, imgsz={train_params['imgsz']}, "
                 f"batch={batch_str}{accum_str}, optimizer={train_params.get('optimizer', 'auto')}, "
                 f"amp={train_params.get('amp', True)}, "
                 f"cache={train_params.get('cache', 'off')}, "
                 f"multi_scale={train_params.get('multi_scale', False)}")
        if aug_params:
            self.log(f"Augmentation params: {aug_params}")

        self.train_thread = TrainThread(
            model_to_train,
            self.data_yaml_path,
            device_to_use,
            project_name,
            train_params=train_params,
            aug_params=aug_params,
            output_dir=output_dir,
        )
        self.train_thread.progress_update.connect(self.log)
        self.train_thread.epoch_progress.connect(self._on_training_epoch_progress)
        self.train_thread.finished.connect(self.on_training_session_finished)

        # Show and reset progress bar
        total_epochs = train_params.get("epochs", 100)
        self.training_progress_bar.setRange(0, total_epochs)
        self.training_progress_bar.setValue(0)
        self.training_progress_bar.setFormat(f"Epoch 0 / {total_epochs}")
        self.training_progress_bar.setVisible(True)
        self.training_eta_label.setText("ETA: Calculating...")
        self.training_eta_label.setVisible(True)

        # Show pause/resume, export, and stop buttons
        self.pause_resume_button.setText(" Pause Training")
        self.pause_resume_button.setIcon(self.get_icon("stop_inference"))
        self.pause_resume_button.setVisible(True)
        self.export_latest_button.setVisible(True)
        self.stop_training_button.setVisible(True)

        # Start live ETA timer (ticks every second)
        self._start_training_eta_timer()

        self.train_thread.start()

    @staticmethod
    def _fmt_time(seconds: float) -> str:
        """Format seconds as human-readable time string."""
        seconds = max(0, int(seconds))
        h, remainder = divmod(seconds, 3600)
        m, s = divmod(remainder, 60)
        if h > 0:
            return f"{h}h {m:02d}m {s:02d}s"
        elif m > 0:
            return f"{m}m {s:02d}s"
        else:
            return f"{s}s"

    def _start_training_eta_timer(self) -> None:
        """Start a 1-second timer that live-updates elapsed and ETA between epoch callbacks."""
        self._stop_training_eta_timer()  # ensure no orphaned timer from a previous session
        self._eta_snapshot = None  # will be set by epoch callback
        self._eta_timer = QTimer(self)
        self._eta_timer.setInterval(1000)
        self._eta_timer.timeout.connect(self._tick_training_eta)
        self._eta_timer.start()

    def _stop_training_eta_timer(self) -> None:
        """Stop the live ETA timer."""
        if hasattr(self, "_eta_timer") and self._eta_timer is not None:
            self._eta_timer.stop()
            self._eta_timer = None

    @pyqtSlot()
    def _tick_training_eta(self) -> None:
        """Called every second to live-update the elapsed/ETA display."""
        if not hasattr(self, "train_thread") or self.train_thread is None:
            return
        start = self.train_thread._train_start_time
        if start is None:
            return

        now = time.time()
        total_paused = getattr(self.train_thread, '_total_paused', 0)
        elapsed = now - start - total_paused

        snap = self._eta_snapshot
        if snap is not None:
            # Interpolate: ETA decreases by time elapsed since last epoch callback
            time_since_snap = now - snap["timestamp"]
            eta = max(0, snap["eta"] - time_since_snap)
            avg_per_epoch = snap["avg_per_epoch"]
            epoch_current = snap["epoch_current"]
            epoch_total = snap["epoch_total"]
        else:
            # No epoch completed yet — show elapsed only
            eta = 0
            avg_per_epoch = 0
            epoch_current = 0
            epoch_total = 0

        elapsed_str = self._fmt_time(elapsed)
        if snap is not None:
            total_est = elapsed + eta
            pct = (epoch_current / epoch_total * 100) if epoch_total > 0 else 0
            done_at = time.strftime("%I:%M %p", time.localtime(now + eta))
            self.training_eta_label.setText(
                f"{pct:.1f}%  |  Elapsed: {elapsed_str} / ~{self._fmt_time(total_est)} total  |  "
                f"Remaining: {self._fmt_time(eta)} (done ~{done_at})"
            )
        else:
            self.training_eta_label.setText(
                f"Elapsed: {elapsed_str}  |  ETA: Calculating..."
            )

    @pyqtSlot(int, int, float, float)
    def _on_training_epoch_progress(self, epoch_current: int, epoch_total: int, elapsed: float, eta: float) -> None:
        """Update progress bar and snapshot ETA state from TrainThread epoch callback."""
        DBG(f"_on_training_epoch_progress: epoch={epoch_current}/{epoch_total}, "
            f"elapsed={elapsed:.1f}s, eta={eta:.1f}s")
        self.training_progress_bar.setRange(0, epoch_total)
        self.training_progress_bar.setValue(epoch_current)
        self.training_progress_bar.setFormat(f"Epoch {epoch_current} / {epoch_total}")

        remaining = epoch_total - epoch_current
        if remaining > 0 and eta > 0:
            avg_per_epoch = eta / remaining
        elif epoch_current > 0:
            avg_per_epoch = elapsed / epoch_current
        else:
            avg_per_epoch = 0

        # Snapshot for live interpolation by the 1-second timer
        self._eta_snapshot = {
            "timestamp": time.time(),
            "eta": eta,
            "avg_per_epoch": avg_per_epoch,
            "epoch_current": epoch_current,
            "epoch_total": epoch_total,
        }

        # Immediate update (timer will continue from here)
        total_est = elapsed + eta
        pct = (epoch_current / epoch_total * 100) if epoch_total > 0 else 0
        done_at = time.strftime("%I:%M %p", time.localtime(time.time() + eta))
        self.training_eta_label.setText(
            f"{pct:.1f}%  |  Elapsed: {self._fmt_time(elapsed)} / ~{self._fmt_time(total_est)} total  |  "
            f"Remaining: {self._fmt_time(eta)} (done ~{done_at})"
        )
        self.train_status_label.setText(
            f"Status: Training in progress... Epoch {epoch_current}/{epoch_total}"
        )

    @pyqtSlot()
    def _resume_training(self) -> None:
        """Resume an interrupted training run from a last.pt checkpoint."""
        DBG("_resume_training() called")
        if not is_ultralytics_installed():
            QMessageBox.warning(self, "Ultralytics Missing",
                                "Ultralytics is not installed. Please install from Settings.")
            return

        # Let user pick a last.pt file
        checkpoint_path, _ = QFileDialog.getOpenFileName(
            self, "Select Checkpoint to Resume (last.pt)",
            "", "PyTorch Checkpoints (last.pt);;All PT Files (*.pt)"
        )
        if not checkpoint_path:
            return

        if not Path(checkpoint_path).name.startswith("last"):
            reply = QMessageBox.question(
                self, "Not a last.pt",
                "Resume typically uses 'last.pt' checkpoints. The selected file may not "
                "contain optimizer state needed for proper resumption.\n\nContinue anyway?",
                QMessageBox.Yes | QMessageBox.No, QMessageBox.No
            )
            if reply != QMessageBox.Yes:
                return

        self.log(f"Resuming training from: {checkpoint_path}")
        self.train_status_label.setText("Status: Resuming training from checkpoint...")
        self.train_button.setEnabled(False)
        self.resume_train_button.setEnabled(False)

        output_dir = self.output_dir_label.text()

        self.train_thread = TrainThread(
            model_name=Path(checkpoint_path).name,
            data_yaml=None,
            device=self.get_selected_device(),
            project_name=self.train_project_name_input.currentText().strip() or "yolo_gui_runs",
            output_dir=output_dir,
            resume_checkpoint=checkpoint_path,
        )
        self.train_thread.progress_update.connect(self.log)
        self.train_thread.epoch_progress.connect(self._on_training_epoch_progress)
        self.train_thread.finished.connect(self.on_training_session_finished)

        # Show progress UI
        self.training_progress_bar.setRange(0, 100)
        self.training_progress_bar.setValue(0)
        self.training_progress_bar.setFormat("Resuming...")
        self.training_progress_bar.setVisible(True)
        self.training_eta_label.setText("ETA: Calculating...")
        self.training_eta_label.setVisible(True)

        self.pause_resume_button.setText(" Pause Training")
        self.pause_resume_button.setIcon(self.get_icon("stop_inference"))
        self.pause_resume_button.setVisible(True)
        self.export_latest_button.setVisible(True)
        self.stop_training_button.setVisible(True)

        # Start live ETA timer (ticks every second)
        self._start_training_eta_timer()

        self.train_thread.start()

    @pyqtSlot(bool)
    def _toggle_auto_lr(self, checked: bool) -> None:
        """Show/hide manual LR and warmup fields based on auto toggle."""
        DBG(f"_toggle_auto_lr: checked={checked}")
        manual = not checked
        self.lr0_label.setVisible(manual)
        self.lr0_spinbox.setVisible(manual)
        self.lrf_label.setVisible(manual)
        self.lrf_spinbox.setVisible(manual)
        self.warmup_header.setVisible(manual)
        self.warmup_epochs_label.setVisible(manual)
        self.warmup_epochs_spinbox.setVisible(manual)
        self.warmup_momentum_label.setVisible(manual)
        self.warmup_momentum_spinbox.setVisible(manual)
        self.log(f"Auto LR/warmup {'enabled' if checked else 'disabled'} (manual controls {'hidden' if checked else 'shown'}).")

    @pyqtSlot(bool)
    def _toggle_auto_batch(self, checked: bool) -> None:
        """Enable/disable the manual batch size spinbox based on auto-batch toggle."""
        DBG(f"_toggle_auto_batch: checked={checked}")
        self.batch_spinbox.setEnabled(not checked)
        self.batch_label.setEnabled(not checked)

    @pyqtSlot(bool)
    def _toggle_auto_patience(self, checked: bool) -> None:
        """Enable/disable the patience spinbox based on auto-patience toggle."""
        DBG(f"_toggle_auto_patience: checked={checked}")
        self.patience_spinbox.setEnabled(not checked)
        DBG(f"patience_spinbox.setEnabled({not checked})")
        if checked:
            self._update_auto_patience()

    @pyqtSlot(str)
    @pyqtSlot(int)
    def _update_auto_patience(self) -> None:
        """Recompute and display the auto patience value when epochs or aug preset changes."""
        if not self.auto_patience_checkbox.isChecked():
            DBG("_update_auto_patience: auto_patience not checked; no-op")
            return
        epochs = self.epochs_spinbox.value()
        base = max(10, round(epochs * 0.20))
        multipliers = {
            "None (disabled)": 0.8,
            "Light": 1.0,
            "Moderate": 1.2,
            "Aggressive": 1.5,
            "Suggested from Scan": 1.2,
            "Custom": 1.2,
        }
        preset = self.aug_preset_combo.currentText()
        multiplier = multipliers.get(preset, 1.0)
        patience = max(10, round(base * multiplier))
        DBG(f"_update_auto_patience: epochs={epochs}, base={base}, preset={preset!r}, "
            f"multiplier={multiplier}, patience={patience}")
        self.patience_spinbox.setValue(patience)
        DBG(f"patience_spinbox.setValue({patience})")

    @pyqtSlot(bool)
    def _toggle_auto_close_mosaic(self, checked: bool) -> None:
        """Enable/disable the close_mosaic spinbox based on auto toggle."""
        self.close_mosaic_spinbox.setEnabled(not checked)
        if checked:
            self._update_auto_close_mosaic()

    @pyqtSlot(str)
    @pyqtSlot(int)
    def _update_auto_close_mosaic(self) -> None:
        """Recompute close_mosaic from epoch count and augmentation preset."""
        if not self.auto_close_mosaic_checkbox.isChecked():
            return
        preset = self.aug_preset_combo.currentText()
        if preset == "None (disabled)":
            value = 0
        else:
            value = round(self.epochs_spinbox.value() * 0.10)
        DBG(f"_update_auto_close_mosaic: preset={preset!r}, value={value}")
        self.close_mosaic_spinbox.setValue(value)

    def _resolve_cos_lr(self) -> bool:
        """Return the actual cos_lr boolean from the LR Schedule combo's current state."""
        text = self.cos_lr_combo.currentText()
        return text == "Cosine" or (text == "Auto" and self.epochs_spinbox.value() >= 50)

    @pyqtSlot()
    @pyqtSlot(int)
    @pyqtSlot(str)
    def _on_cos_lr_epochs_changed(self) -> None:
        """When Auto is selected, update the combo label to reflect the resolved choice."""
        if self.cos_lr_combo.currentText() != "Auto":
            return
        resolved = "Cosine" if self._resolve_cos_lr() else "Linear"
        DBG(f"_on_cos_lr_epochs_changed: Auto resolved to {resolved} "
            f"(epochs={self.epochs_spinbox.value()})")
        # Tooltip feedback so user can see what Auto will use
        self.cos_lr_combo.setToolTip(
            f"Learning rate decay shape over training.\n"
            f"Linear: drops at a constant rate each epoch.\n"
            f"Cosine: drops slowly at start and end, faster in the middle — better for longer runs.\n"
            f"Auto: picks Cosine for 50+ epoch runs, Linear for shorter ones.\n"
            f"Currently: Auto → {resolved} ({self.epochs_spinbox.value()} epochs)"
        )

    @pyqtSlot(bool)
    def _toggle_grad_accum(self, checked: bool) -> None:
        """Show/hide gradient accumulation steps spinbox."""
        DBG(f"_toggle_grad_accum: checked={checked}")
        self.grad_accum_label.setVisible(checked)
        self.grad_accum_spinbox.setVisible(checked)

    @pyqtSlot(bool)
    def _toggle_dynamic_imgsz(self, checked: bool) -> None:
        """Show/hide the dynamic image-size range spinboxes."""
        DBG(f"_toggle_dynamic_imgsz: checked={checked}")
        self.imgsz_label.setVisible(not checked)
        self.imgsz_spinbox.setVisible(not checked)
        self.dynamic_min_label.setVisible(checked)
        self.dynamic_min_spinbox.setVisible(checked)
        self.dynamic_max_label.setVisible(checked)
        self.dynamic_max_spinbox.setVisible(checked)
        self.log(f"Dynamic image size {'enabled' if checked else 'disabled'}.")

    @pyqtSlot()
    def _toggle_training_pause(self) -> None:
        """Toggle between pausing and resuming training."""
        DBG("_toggle_training_pause() called")
        if not hasattr(self, "train_thread") or self.train_thread is None:
            DBGW("_toggle_training_pause: train_thread not set; no-op")
            return
        DBG(f"_toggle_training_pause: train_thread._paused={self.train_thread._paused}")
        if self.train_thread._paused:
            self.train_thread.resume()
            # Restart live ETA timer
            if hasattr(self, "_eta_timer") and self._eta_timer is not None:
                self._eta_timer.start()
            self.pause_resume_button.setText(" Pause Training")
            self.pause_resume_button.setIcon(self.get_icon("stop_inference"))
            self.train_status_label.setText("Status: Training resumed...")
            self.log("Training resumed.")
        else:
            self.train_thread.pause()
            # Freeze live ETA timer
            if hasattr(self, "_eta_timer") and self._eta_timer is not None:
                self._eta_timer.stop()
            self.pause_resume_button.setText(" Resume Training")
            self.pause_resume_button.setIcon(self.get_icon("train_action"))
            self.train_status_label.setText("Status: Training paused (will pause after current epoch)")
            self.log("Training paused.")

    @pyqtSlot()
    def _stop_training(self) -> None:
        """Stop training after the current epoch finishes, or force-stop if already waiting."""
        DBG("_stop_training() called")
        if not hasattr(self, "train_thread") or self.train_thread is None:
            DBGW("_stop_training: train_thread not set; no-op")
            return

        # If already in graceful-stop mode, offer force-stop
        if getattr(self, "_graceful_stop_pending", False):
            reply = QMessageBox.question(
                self, "Force Stop Training",
                "Training hasn't stopped yet. This can happen if it's stuck "
                "during data loading or caching.\n\n"
                "Force stop immediately?\n"
                "(Any unsaved progress will be lost.)",
                QMessageBox.Yes | QMessageBox.No, QMessageBox.No,
            )
            if reply != QMessageBox.Yes:
                return
            DBG("Force-stopping training thread")
            self.train_thread.force_stop()
            self._graceful_stop_pending = False
            self.stop_training_button.setEnabled(False)
            self.train_status_label.setText("Status: Training force-stopped.")
            self.log("Training force-stopped by user.")
            return

        reply = QMessageBox.question(
            self, "Stop Training",
            "Stop training after the current epoch completes?\n\n"
            "The latest checkpoint (last.pt / best.pt) will still be saved.",
            QMessageBox.Yes | QMessageBox.No, QMessageBox.No
        )
        if reply != QMessageBox.Yes:
            return
        self.train_thread.stop()
        self._graceful_stop_pending = True
        self.pause_resume_button.setEnabled(False)
        self.train_status_label.setText("Status: Stopping after current epoch...")
        self.log("Stop requested. Training will stop after current epoch completes.")
        # Re-enable the stop button after a delay so the user can force-stop if stuck
        QTimer.singleShot(15000, self._enable_force_stop_button)

    def _enable_force_stop_button(self) -> None:
        """Re-enable the stop button so the user can force-stop if graceful stop is stuck."""
        if getattr(self, "_graceful_stop_pending", False):
            self.stop_training_button.setEnabled(True)
            self.stop_training_button.setText(" Force Stop")
            self.train_status_label.setText(
                "Status: Still stopping... Click 'Force Stop' if stuck."
            )
            self.log(
                "Graceful stop is taking a while. "
                "Click 'Force Stop' to terminate immediately."
            )

    @pyqtSlot()
    def _export_latest_checkpoint(self) -> None:
        """Export the latest .pt checkpoint from the current training run."""
        DBG("_export_latest_checkpoint() called")
        if not hasattr(self, "train_thread") or self.train_thread is None:
            QMessageBox.warning(self, "No Training", "No training session is active.")
            return

        run_dir = self.train_thread.train_run_dir
        if not run_dir or not Path(run_dir).is_dir():
            QMessageBox.warning(self, "No Checkpoint", "Training run directory not found yet. Wait for at least one epoch to complete.")
            return

        weights_dir = Path(run_dir) / "weights"
        last_pt = weights_dir / "last.pt"
        best_pt = weights_dir / "best.pt"

        # Prefer last.pt (most recent), fall back to best.pt
        source = None
        if last_pt.is_file():
            source = str(last_pt)
        elif best_pt.is_file():
            source = str(best_pt)

        if not source:
            QMessageBox.warning(self, "No Checkpoint", "No .pt checkpoint found yet. Wait for at least one epoch to complete.")
            return

        # Let user choose where to save
        default_name = f"checkpoint_{time.strftime('%Y%m%d_%H%M%S')}.pt"
        save_path, _ = QFileDialog.getSaveFileName(
            self, "Save Checkpoint", default_name, "PyTorch Model (*.pt);;All Files (*)"
        )
        if save_path:
            shutil.copy(source, save_path)
            self.log(f"Checkpoint exported: {source} → {save_path}")
            self.train_status_label.setText(f"Status: Checkpoint exported to {Path(save_path).name}")

    @pyqtSlot(bool, str)
    def on_training_session_finished(self, success: bool, model_path_or_message: str) -> None:
        DBG(f"on_training_session_finished: success={success}, msg={model_path_or_message!r}")
        # Reset graceful-stop state
        self._graceful_stop_pending = False
        # Stop live ETA timer
        self._stop_training_eta_timer()
        # Update progress bar to complete or leave as-is on failure
        stopped = "stopped by user" in model_path_or_message.lower()
        is_paging_error = "virtual memory" in model_path_or_message.lower()
        if success:
            self.training_progress_bar.setValue(self.training_progress_bar.maximum())
            self.training_progress_bar.setFormat("Training Complete")
            self.training_eta_label.setText("")
            self.training_eta_label.setVisible(False)
        elif stopped:
            self.training_progress_bar.setFormat("Training Stopped")
            self.training_eta_label.setText("")
            self.training_eta_label.setVisible(False)
        else:
            self.training_progress_bar.setFormat("Training Failed")
            self.training_eta_label.setText("")
            self.training_eta_label.setVisible(False)

        # Hide and re-enable training control buttons for next run
        self.pause_resume_button.setVisible(False)
        self.pause_resume_button.setEnabled(True)
        self.export_latest_button.setVisible(False)
        self.stop_training_button.setVisible(False)
        self.stop_training_button.setEnabled(True)
        self.stop_training_button.setText(" Stop Training")  # reset from "Force Stop"

        self.train_button.setEnabled(
            is_ultralytics_installed() and self.data_yaml_path is not None
        )
        self.resume_train_button.setEnabled(True)
        if success:
            self.log(f"Training successful! Model saved at: {model_path_or_message}")
            self.train_status_label.setText(f"Status: Training Complete ✔️")
            self.trained_model_path_display_label.setText(
                f"Latest Trained Model: {Path(model_path_or_message).name}"
            )
        elif stopped:
            self.log("Training stopped by user.")
            self.train_status_label.setText("Status: Training Stopped")
        else:
            self.log(f"Training failed: {model_path_or_message}")
            self.train_status_label.setText(f"Status: Training Failed ❌")
            self.trained_model_path_display_label.setText(
                "Trained Model: Error during training."
            )
            # Show popup for paging file / virtual memory error
            if is_paging_error:
                QMessageBox.warning(
                    self,
                    "Out of Virtual Memory",
                    "Windows ran out of virtual memory while spawning DataLoader workers.\n\n"
                    "Quick fix: Reduce 'Workers' to 2 (or 0) and try again.\n\n"
                    "Permanent fix: Increase your Windows paging file size:\n"
                    "  Win+R \u2192 sysdm.cpl \u2192 Advanced \u2192 Performance Settings \u2192\n"
                    "  Advanced \u2192 Virtual Memory \u2192 Change \u2192 set to 16-32 GB.",
                )

    # ── Extras Tab: Knowledge Distillation ──────────────────────────
    @pyqtSlot()
    def _select_distill_teacher(self) -> None:
        DBG("_select_distill_teacher() called")
        path, _ = QFileDialog.getOpenFileName(self, "Select Teacher Model", "", "Model Files (*.pt);;All Files (*)")
        if path:
            DBG(f"Teacher model selected: {path!r}")
            self.distill_teacher_label.setText(path)
            self.log(f"Distillation teacher model: {path}")

    @pyqtSlot()
    def _select_distill_dataset(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "Select Dataset YAML", "", "YAML Files (*.yaml *.yml);;All Files (*)")
        if path:
            self.distill_dataset_label.setText(path)
            self.log(f"Distillation dataset: {path}")

    @pyqtSlot()
    def _select_distill_output(self) -> None:
        folder = QFileDialog.getExistingDirectory(self, "Select Distillation Output Folder")
        if folder:
            self.distill_output_label.setText(folder)
            self.log(f"Distillation output folder: {folder}")

    @pyqtSlot()
    def _start_distillation(self) -> None:
        DBG("_start_distillation() called")
        teacher_path = self.distill_teacher_label.text()
        DBG(f"teacher_path={teacher_path!r}")
        if not Path(teacher_path).is_file():
            QMessageBox.warning(self, "Teacher Missing", "Please select a valid teacher model (.pt file).")
            return

        student_model = self.distill_student_combo.currentText()

        # Dataset: use explicit selection or fall back to Data tab
        dataset_path = self._resolve_dataset_or_warn(
            self.distill_dataset_label.text(), self.distill_dataset_label
        )
        if not dataset_path:
            return

        if not is_ultralytics_installed():
            QMessageBox.warning(self, "Ultralytics Missing", "Ultralytics is not installed. Please install from Settings.")
            return

        device = self.get_selected_device()
        output_dir = self.distill_output_label.text()

        kd_temperature = self.distill_temperature_spinbox.value()
        kd_alpha = self.distill_alpha_spinbox.value()
        epochs = self.distill_epochs_spinbox.value()
        imgsz = self.distill_imgsz_spinbox.value()
        batch = -1 if self.distill_auto_batch_checkbox.isChecked() else self.distill_batch_spinbox.value()

        self.distill_start_btn.setEnabled(False)
        self.stop_distill_button.setEnabled(True)
        self.distill_status_label.setText("Status: Starting distillation...")
        self.log(
            f"Starting knowledge distillation: teacher={Path(teacher_path).name}, "
            f"student={student_model}, dataset={Path(dataset_path).name}, "
            f"epochs={epochs}, imgsz={imgsz}, batch={batch}, device={device}, "
            f"kd_temperature={kd_temperature}, kd_alpha={kd_alpha}"
        )

        self.distillation_thread = DistillationThread(
            teacher_path=teacher_path,
            student_model=student_model,
            data_yaml=dataset_path,
            device=device,
            output_dir=output_dir,
            kd_temperature=kd_temperature,
            kd_alpha=kd_alpha,
            epochs=epochs,
            imgsz=imgsz,
            batch=batch,
            amp=True,
        )
        self.distillation_thread.progress_update.connect(self._on_distill_progress)
        self.distillation_thread.finished.connect(self._on_distill_finished)
        self.distillation_thread.start()

    @pyqtSlot()
    def _stop_distillation(self) -> None:
        if hasattr(self, 'distillation_thread') and self.distillation_thread and self.distillation_thread.isRunning():
            self.distillation_thread.stop()
            self.log("Distillation stop requested...")
            self.stop_distill_button.setEnabled(False)

    @pyqtSlot(str)
    def _on_distill_progress(self, msg: str) -> None:
        self.distill_status_label.setText(f"Status: {msg}")
        self.log(f"[Distillation] {msg}")

    @pyqtSlot(bool, str)
    def _on_distill_finished(self, success: bool, msg: str) -> None:
        self.distill_start_btn.setEnabled(True)
        self.stop_distill_button.setEnabled(False)
        if success:
            self.distill_status_label.setText(f"Status: Complete - {Path(msg).name}")
            self.log(f"Distillation complete: {msg}")
            QMessageBox.information(
                self, "Distillation Complete",
                f"Knowledge distillation finished successfully.\n\nModel saved to:\n{msg}"
            )
        else:
            self.distill_status_label.setText(f"Status: Failed - {msg}")
            self.log(f"Distillation failed: {msg}")
            if msg != "Stopped by user.":
                QMessageBox.warning(
                    self, "Distillation Failed",
                    f"Knowledge distillation did not complete successfully.\n\nReason:\n{msg}"
                )

    # ── Extras Tab: Model Export ─────────────────────────────────────
    @pyqtSlot()
    def _select_export_model(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "Select Model to Export", "", "Model Files (*.pt);;All Files (*)")
        if path:
            self._export_model_path = path
            self.export_model_label.setText(path)
            self.log(f"Export model selected: {path}")

    @pyqtSlot()
    def _run_export(self) -> None:
        DBG("_run_export() called")
        model_path = getattr(self, "_export_model_path", None)
        DBG(f"_export_model_path={model_path!r}")
        if not model_path or not Path(model_path).is_file():
            QMessageBox.warning(self, "Model Missing", "Please select a valid model (.pt file) to export.")
            return
        if not is_ultralytics_installed():
            QMessageBox.warning(self, "Ultralytics Missing", "Ultralytics is not installed. Please install from Settings.")
            return

        # Get the actual format string from combo data
        export_format = self.export_format_combo.currentData()
        if not export_format:
            export_format = self.export_format_combo.currentText()

        self.export_start_btn.setEnabled(False)
        self.export_status_label.setText(f"Status: Exporting to {export_format}...")
        export_imgsz = self.export_imgsz_spin.value()
        self.log(f"Exporting {Path(model_path).name} to {export_format} (imgsz={export_imgsz})...")

        self.export_thread = ExportThread(model_path, export_format, imgsz=export_imgsz)
        self.export_thread.log_message.connect(self.log)
        self.export_thread.finished.connect(self._on_export_finished)
        self.export_thread.start()

    @pyqtSlot(bool, str)
    def _on_export_finished(self, success: bool, path_or_message: str) -> None:
        self.export_start_btn.setEnabled(True)
        if success:
            self.export_status_label.setText(f"Status: Export Successful - {Path(path_or_message).name}")
            self.log(f"Export successful: {path_or_message}")
        else:
            self.export_status_label.setText(f"Status: Export Failed")
            self.log(f"Export failed: {path_or_message}")

    # ── Extras Tab: Model Comparison ─────────────────────────────────
    def _select_compare_model(self, which: str) -> None:
        path, _ = QFileDialog.getOpenFileName(self, f"Select Model {which}", "", "Model Files (*.pt);;All Files (*)")
        if path:
            if which == "A":
                self._compare_model_a_path = path
                self.compare_model_a_label.setText(path)
            else:
                self._compare_model_b_path = path
                self.compare_model_b_label.setText(path)
            self.log(f"Comparison Model {which}: {path}")

    @pyqtSlot()
    def _select_compare_dataset(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "Select Dataset YAML", "", "YAML Files (*.yaml *.yml);;All Files (*)")
        if path:
            self._compare_dataset_path = path
            self.compare_dataset_label.setText(path)
            self.log(f"Comparison dataset: {path}")

    @pyqtSlot()
    def _start_comparison(self) -> None:
        DBG("_start_comparison() called")
        model_a = getattr(self, "_compare_model_a_path", None)
        model_b = getattr(self, "_compare_model_b_path", None)
        DBG(f"model_a={model_a!r}, model_b={model_b!r}")

        if not model_a or not Path(model_a).is_file():
            QMessageBox.warning(self, "Model A Missing", "Please select a valid Model A (.pt file).")
            return
        if not model_b or not Path(model_b).is_file():
            QMessageBox.warning(self, "Model B Missing", "Please select a valid Model B (.pt file).")
            return
        if Path(model_a).resolve() == Path(model_b).resolve():
            QMessageBox.warning(self, "Same Model Selected",
                                "Model A and Model B point to the same file. "
                                "Please select two different models to compare.")
            return

        dataset_path = self._resolve_dataset_or_warn(
            getattr(self, "_compare_dataset_path", None), self.compare_dataset_label
        )
        if not dataset_path:
            return

        if not is_ultralytics_installed():
            QMessageBox.warning(self, "Ultralytics Missing", "Ultralytics is not installed. Please install from Settings.")
            return

        device = self.get_selected_device()
        imgsz = self.compare_imgsz_spin.value()

        self.compare_start_btn.setEnabled(False)
        self.compare_status_label.setText("Status: Running comparison...")
        self.compare_results_label.setVisible(False)
        self.log(f"Starting model comparison: A={Path(model_a).name}, "
                 f"B={Path(model_b).name}, dataset={Path(dataset_path).name}, "
                 f"device={device}, imgsz={imgsz}")

        self.comparison_thread = ComparisonThread(model_a, model_b, dataset_path, device, imgsz)
        self.comparison_thread.progress_update.connect(self._on_compare_progress)
        self.comparison_thread.finished.connect(self._on_compare_finished)
        self.comparison_thread.start()

    @pyqtSlot(str)
    def _on_compare_progress(self, msg: str) -> None:
        self.compare_status_label.setText(f"Status: {msg}")
        self.log(f"[Comparison] {msg}")

    @pyqtSlot(bool, str, dict, dict)
    def _on_compare_finished(self, success: bool, msg: str, results_a: Dict[str, Any], results_b: Dict[str, Any]) -> None:
        self.compare_start_btn.setEnabled(True)
        if not success:
            self.compare_status_label.setText(f"Status: Failed - {msg}")
            self.log(f"Comparison failed: {msg}")
            return

        self.compare_status_label.setText("Status: Comparison complete")
        self.log("Model comparison complete.")

        # Build HTML results table
        def _fmt_params(n):
            if n >= 1_000_000:
                return f"{n / 1_000_000:.1f}M"
            elif n >= 1_000:
                return f"{n / 1_000:.1f}K"
            return str(n)

        def _winner(a_val, b_val, higher_better=True):
            """Return 'A', 'B', or '' for tie."""
            if a_val == b_val:
                return ""
            if higher_better:
                return "A" if a_val > b_val else "B"
            return "A" if a_val < b_val else "B"

        yaml_a = results_a.get("data_yaml", "?")
        yaml_b = results_b.get("data_yaml", "?")
        datasets_differ = yaml_a != yaml_b

        rows = [
            ("Model", results_a.get("name", "?"), results_b.get("name", "?"), ""),
            ("Dataset", yaml_a, yaml_b, ""),
            ("File Size", f'{results_a.get("file_size_mb", 0)} MB', f'{results_b.get("file_size_mb", 0)} MB',
             _winner(results_a.get("file_size_mb", 0), results_b.get("file_size_mb", 0), higher_better=False)),
            ("Parameters", _fmt_params(results_a.get("parameters", 0)), _fmt_params(results_b.get("parameters", 0)),
             _winner(results_a.get("parameters", 0), results_b.get("parameters", 0), higher_better=False)),
            ("mAP50", f'{results_a.get("map50", 0):.4f}', f'{results_b.get("map50", 0):.4f}',
             "" if datasets_differ else _winner(results_a.get("map50", 0), results_b.get("map50", 0))),
            ("mAP50-95", f'{results_a.get("map50_95", 0):.4f}', f'{results_b.get("map50_95", 0):.4f}',
             "" if datasets_differ else _winner(results_a.get("map50_95", 0), results_b.get("map50_95", 0))),
            ("mAP75", f'{results_a.get("map75", 0):.4f}', f'{results_b.get("map75", 0):.4f}',
             "" if datasets_differ else _winner(results_a.get("map75", 0), results_b.get("map75", 0))),
            ("Inference Speed", f'{results_a.get("inference_ms", 0)} ms', f'{results_b.get("inference_ms", 0)} ms',
             _winner(results_a.get("inference_ms", 0), results_b.get("inference_ms", 0), higher_better=False)),
        ]

        html = "<table style='border-collapse: collapse; width: 100%;'>"
        html += "<tr style='background-color: #333; color: white;'>"
        html += "<th style='padding: 6px 12px; text-align: left;'>Metric</th>"
        html += "<th style='padding: 6px 12px; text-align: center;'>Model A</th>"
        html += "<th style='padding: 6px 12px; text-align: center;'>Model B</th>"
        html += "</tr>"
        for i, (metric, val_a, val_b, winner) in enumerate(rows):
            bg = "#2a2a2a" if i % 2 == 0 else "#1e1e1e"
            style_a = "font-weight: bold; color: #4CAF50;" if winner == "A" else ""
            style_b = "font-weight: bold; color: #4CAF50;" if winner == "B" else ""
            html += f"<tr style='background-color: {bg};'>"
            html += f"<td style='padding: 5px 12px;'>{metric}</td>"
            html += f"<td style='padding: 5px 12px; text-align: center; {style_a}'>{val_a}</td>"
            html += f"<td style='padding: 5px 12px; text-align: center; {style_b}'>{val_b}</td>"
            html += "</tr>"
        html += "</table>"
        if datasets_differ:
            html += ("<p style='color:#FFA500; font-size:11px; margin-top:6px;'>"
                     "&#9888; Models were evaluated on different datasets &mdash; "
                     "mAP values reflect different class sets and are not directly comparable.</p>")

        self.compare_results_label.setText(html)
        self.compare_results_label.setVisible(True)

    def closeEvent(self, event: Any) -> None:
        """Handle application close event"""
        DBG("closeEvent() triggered")
        self.log("Application closing. Stopping active threads...")
        
        # Stop all running threads
        threads_to_stop = [
            "train_thread",
            "data_prep_thread",
            "install_thread",
            "export_thread",
            "distillation_thread",
            "comparison_thread",
            "analysis_thread",
            "aug_scan_thread",
            "download_thread",
        ]
        for thread_attr_name in threads_to_stop:
            thread_instance = getattr(self, thread_attr_name, None)
            if thread_instance and thread_instance.isRunning():
                self.log(f"Stopping {thread_attr_name}...")
                if hasattr(thread_instance, "stop") and callable(
                    getattr(thread_instance, "stop")
                ):
                    thread_instance.stop()  # Custom stop method
                else:
                    thread_instance.quit()  # Standard QThread quit

                if not thread_instance.wait(5000):  # Wait up to 5 seconds
                    DBGW(
                        f"{thread_attr_name} did not stop within 5s on app close; "
                        "using terminate() as last resort during shutdown"
                    )
                    thread_instance.terminate()
                    thread_instance.wait(2000)
                else:
                    self.log(f"{thread_attr_name} stopped.")
            setattr(self, thread_attr_name, None)  # Clear attribute

        # Clean up __pycache__ directories
        self.cleanup_pycache()
        
        self.log("Exiting SinX Model Forge.")
        event.accept()

    def cleanup_pycache(self) -> None:
        """Remove all __pycache__ directories in the project."""
        # Find all __pycache__ directories
        pycache_dirs = glob.glob(str(_APP_DIR / "**" / "__pycache__"), recursive=True)

        # Remove each __pycache__ directory
        for pycache_dir in pycache_dirs:
            try:
                shutil.rmtree(pycache_dir)
                self.log(f"Removed: {pycache_dir}")
            except Exception as e:
                self.log(f"Error removing {pycache_dir}: {e}")

    @pyqtSlot()
    def download_selected_model(self) -> None:
        DBG("download_selected_model() called")
        if not is_ultralytics_installed():
            DBGW("download_selected_model: Ultralytics not installed; aborting")
            self.log("Error: Ultralytics not installed. Please install from Settings.")
            return

        model_name = self.train_model_combo.currentText()
        DBG(f"Model to download: {model_name!r}")
        models_dir = _APP_DIR / "assets" / "models"
        models_dir.mkdir(parents=True, exist_ok=True)
        target_path = str(models_dir / model_name)

        if (models_dir / model_name).exists():
            self.log(f"Model {model_name} already exists in {models_dir}. Downloading again...")

        # Show loading state
        self.download_model_button.setEnabled(False)
        self.download_model_button.setText(" Downloading...")
        self.download_spinner.show()
        self.download_spinner.setStyleSheet("""
            QLabel {
                border: 2px solid #ccc;
                border-top: 2px solid #007AFF;
                border-radius: 50%;
            }
        """)

        # Create progress bar if it doesn't exist
        if not hasattr(self, 'download_progress_bar'):
            self.download_progress_bar = QProgressBar()
            self.download_progress_bar.setObjectName("downloadProgressBar")
            self.download_progress_bar.setRange(0, 100)
            self.download_progress_bar.setTextVisible(True)
            self.download_progress_bar.setFormat("%p% (%v/%m)")
            # Add it to the layout after the download button
            self.train_model_combo.parent().layout().addWidget(self.download_progress_bar)

        self.download_progress_bar.setValue(0)
        self.download_progress_bar.show()

        # Create and start download thread
        self.log(f"Downloading model: {model_name} → {target_path}")
        self.download_thread = ModelDownloadThread(model_name, target_path)
        self.download_thread.log_message.connect(self.log)
        self.download_thread.progress.connect(self.update_download_progress)
        self.download_thread.finished.connect(self.on_model_download_finished)
        self.download_thread.start()

    @pyqtSlot(str, int)
    def update_download_progress(self, message: str, value: int) -> None:
        if hasattr(self, 'download_progress_bar'):
            self.download_progress_bar.setValue(value)
            self.download_progress_bar.setFormat(f"{message} %p%")

    @pyqtSlot(bool, str)
    def on_model_download_finished(self, success: bool, path_or_error: str) -> None:
        DBG(f"on_model_download_finished: success={success}, path_or_error={path_or_error!r}")
        # Reset button state
        self.download_model_button.setEnabled(True)
        self.download_model_button.setText(" Download Selected Model")
        self.download_spinner.hide()
        
        if hasattr(self, 'download_progress_bar'):
            self.download_progress_bar.hide()
        
        if not success:
            self.log(f"✗ Download failed: {path_or_error}")
        else:
            self.log(f"✓ Model downloaded successfully to {path_or_error}")


# --- Icon Creation (Placeholder - User should provide actual icons) ---
def create_dummy_icons_if_needed() -> None:
    icon_base_dir = _APP_DIR / "icons"
    themes = ["light", "dark"]
    dummy_icon_list = [
        "home",
        "data",
        "train",
        "deploy",
        "settings",
        "about",
        "app_icon",
        "console_show",
        "console_hide",
        "dropdown_arrow",
        "dataset_load",
        "train_action",
        "model_export",
        "yolo_icon",
        "model_download",  # Added new icon
    ]

    for theme in themes:
        theme_dir = icon_base_dir / theme
        if not theme_dir.exists():
            try:
                theme_dir.mkdir(parents=True, exist_ok=True)
                print(f"Created dummy icon directory: {theme_dir}")
            except OSError as e:
                print(f"Error creating directory {theme_dir}: {e}")
                continue  # Skip this theme if dir creation fails

        for icon_name_base in dummy_icon_list:
            icon_file = theme_dir / (icon_name_base + ".png")
            if not icon_file.exists():
                try:
                    img = QImage(24, 24, QImage.Format_ARGB32)
                    img.fill(
                        Qt.transparent
                        if icon_name_base != "app_icon"
                        else (Qt.blue if theme == "light" else Qt.darkGray)
                    )

                    # Simple visual cue for dummy icons
                    # painter = QPainter(img)
                    # painter.setPen(Qt.black if theme == "light" else Qt.white)
                    # painter.drawText(img.rect(), Qt.AlignCenter, icon_name_base[:1]) # Draw first letter
                    # painter.end()

                    if img.save(str(icon_file)):
                        pass  # print(f"Created dummy icon: {icon_file}")
                    else:
                        print(f"Failed to save dummy icon: {icon_file}")
                except Exception as e:
                    print(f"Could not create dummy icon {icon_file}: {e}")

    generic_app_icon = icon_base_dir / "app_icon.png"
    if not generic_app_icon.exists():
        try:
            img = QImage(32, 32, QImage.Format_ARGB32)
            img.fill(Qt.darkCyan)
            if not img.save(str(generic_app_icon)):
                print(f"Failed to save dummy generic app_icon.png")
        except Exception as e:
            print(f"Error creating generic app_icon: {e}")


if __name__ == "__main__":
    app = QApplication(sys.argv)
    create_dummy_icons_if_needed()
    window = ModernYoloGUI()
    window.show()
    sys.exit(app.exec_())