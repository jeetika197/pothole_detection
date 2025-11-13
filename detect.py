"""Run detection with a trained YOLOv8 model.

Example (PowerShell):
    python detect.py --weights runs/train/pothole/weights/best.pt --source test/images

Supported sources: image file, folder, video file, webcam (0 or '0').
Results are saved under `--output/--name` (default: runs/detect/pothole_det).
"""
import argparse
from pathlib import Path


def parse_args():
    p = argparse.ArgumentParser(description="YOLOv8 detection for potholes")
    p.add_argument("--weights", default="runs/train/pothole/weights/best.pt", help="Path to weights file")
    p.add_argument("--source", default="test/images", help="Source: image, folder, video, or webcam (0)")
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--conf", type=float, default=0.25, help="Confidence threshold")
    p.add_argument("--output", default="runs/detect", help="Output project folder")
    p.add_argument("--name", default="pothole_det", help="Name for this detection run")
    p.add_argument("--save-txt", action="store_true", help="Save detections to YOLO format .txt files")
    p.add_argument("--stream", action="store_true", help="Stream from webcam/video and show live window (use with webcam index or video file)")
    return p.parse_args()


def main():
    args = parse_args()

    try:
        from ultralytics import YOLO
    except Exception:
        print("Missing dependency 'ultralytics'. Install it with: pip install ultralytics")
        raise

    weights_path = Path(args.weights)
    if not weights_path.exists():
        raise FileNotFoundError(
            f"Weights not found at {weights_path}. Train a model first or provide --weights path to a .pt file."
        )

    model = YOLO(str(weights_path))

    print(f"Running detection: source={args.source} weights={weights_path} conf={args.conf}")

    # The predict() method handles images, folders, videos and webcam identifiers.
    # `--stream` will run continuous inference (stream=True) and show a live window.
    src = args.source
    # If the user passed a numeric webcam index like '0', convert to int
    try:
        if str(args.source).isdigit():
            src = int(args.source)
    except Exception:
        src = args.source

    if args.stream:
        print("Starting streaming detection. Press Ctrl-C to stop.")
        try:
            for _result in model.predict(
                source=src,
                imgsz=args.imgsz,
                conf=args.conf,
                save=True,
                save_txt=args.save_txt,
                project=args.output,
                name=args.name,
                stream=True,
                show=True,
            ):
                # results are handled and optionally saved/shown by ultralytics
                # iterate to keep the stream running
                continue
        except KeyboardInterrupt:
            print("Streaming stopped by user.")
    else:
        # Single-shot detection (images, folder, or video)
        results = model.predict(
            source=src,
            imgsz=args.imgsz,
            conf=args.conf,
            save=True,
            save_txt=args.save_txt,
            project=args.output,
            name=args.name,
        )

    out_dir = Path(args.output) / args.name
    print(f"Detection finished. Results saved to: {out_dir.resolve()}")


if __name__ == '__main__':
    main()
