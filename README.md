# Pothole detection (YOLOv8)

This repository contains a small wrapper to train YOLOv8 on a pothole dataset and run detection.

Quick start (Windows PowerShell)

1) Create and activate your Python environment (recommended)

    python -m venv venv
    .\venv\Scripts\Activate.ps1

2) Install dependencies

    pip install -r requirements.txt

If you need PyTorch, install it per the official instructions for your platform and CUDA version.

3) Train

    python train.py --model yolov8n.pt --epochs 30 --imgsz 640 --batch 16

By default the script reads the dataset YAML at `pothole_dataset/data.yaml`.

Trained weights will be saved to `runs/train/<name>/weights/` (e.g. `runs/train/pothole/weights/best.pt`).

4) Detect
    python detect.py --weights runs/train/pothole/weights/best.pt --source pothole_dataset/test/images

   Live camera (webcam) example:
python detect.py --weights runs/train/pothole/weights/best.pt --source 0 --stream
    


Results (annotated images and optional .txt predictions) are saved to `runs/detect/<name>/`.

Notes
- The scripts use Ultralytics YOLOv8. See https://docs.ultralytics.com/ for more options.
- If you need GPU acceleration, ensure you have a compatible PyTorch installation with CUDA.
