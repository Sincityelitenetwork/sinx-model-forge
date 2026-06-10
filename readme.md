# SinX Model Forge

**Desktop GUI for training, testing, and exporting custom YOLO models. No code required.**

SinX Model Forge takes you from a zipped dataset to a deployed object detection or segmentation model in one PyQt5 application: import YOLO-format data, train against any YOLOv8/v9/v11/v26 backbone, watch live inference through your webcam, and export to a dozen runtime formats.

<p align="center">
  <img src="icons/Demo/Demo.gif" alt="SinX Model Forge demo" width="700"/>
</p>

## Features

- **Dataset management:** load custom datasets from `.zip` files (images + YOLO `.txt` labels), automatic train/val splitting, automatic `data.yaml` generation
- **Training:** detection and segmentation training on selectable pre-trained backbones, with configurable epochs, image size, and CPU/GPU device
- **Inference:** real-time webcam inference plus local video and image files, with adjustable confidence thresholds, FPS readout, and detection counts
- **Export:** convert trained `.pt` models to ONNX, TorchScript, CoreML, TensorFlow Lite, OpenVINO, and more
- **Dependency assist:** in-app install and verification for Ultralytics and model-specific backends
- **Theming:** Light and Dark (Dracula) themes, configurable default compute device

## Screenshots

<p align="center">
  <b>Data preparation</b><br>
  <img src="icons/Demo/Data.png" alt="Data page" width="600"/><br><br>
  <b>Training configuration</b><br>
  <img src="icons/Demo/Train.png" alt="Train page" width="600"/><br><br>
  <b>Deployment and live inference</b><br>
  <img src="icons/Demo/Deploy1.png" alt="Deploy page" width="600"/>
</p>

## Install

```bash
git clone https://github.com/Sincityelitenetwork/sinx-model-forge.git
cd sinx-model-forge
python -m venv venv
venv\Scripts\activate          # Windows
pip install -r requirements.txt
python sinxmodelforge.py
```

Python 3.7+. The app guides you through installing Ultralytics and any model backends it needs.

## Pairs with

[SinX Hitbox Studio](https://github.com/Sincityelitenetwork/sinx-hitbox-studio), the labeling side of this pipeline: label or auto-label your images there, export as YOLO (.txt), zip the result, and feed it straight into Model Forge.

## Credits

Based on [vcstudio](https://github.com/memidhun/vcstudio) by Midhun Mathew (MIT). The original license is retained in [LICENSE-MIT](LICENSE-MIT).

## License

[Mozilla Public License 2.0](LICENSE) for this fork''s modifications and additions; original portions remain available under [MIT](LICENSE-MIT).