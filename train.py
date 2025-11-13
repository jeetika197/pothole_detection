"""Simple training wrapper for YOLOv8 (Ultralytics).

Usage (PowerShell):
	python train.py --model yolov8n.pt --epochs 30 --imgsz 640 --batch 16

This script expects the dataset YAML at: pothole_dataset/data.yaml
"""
import argparse
from pathlib import Path

def parse_args():
	p = argparse.ArgumentParser(description="Train YOLOv8 on pothole dataset")
	p.add_argument("--model", default="yolov8n.pt", help="YOLOv8 pretrained model or local weights")
	p.add_argument("--data", default="pothole_dataset/data.yaml", help="Path to data.yaml")
	p.add_argument("--epochs", type=int, default=30)
	p.add_argument("--imgsz", type=int, default=640, help="Image size for training")
	p.add_argument("--batch", type=int, default=16, help="Batch size")
	p.add_argument("--workers", type=int, default=8, help="Number of dataloader workers")
	p.add_argument("--project", default="runs/train", help="Project directory for outputs")
	p.add_argument("--name", default="pothole", help="Name of this training run")
	return p.parse_args()


def main():
	args = parse_args()

	try:
		from ultralytics import YOLO
	except Exception as e:
		print("Missing dependency 'ultralytics'. Install it with: pip install ultralytics")
		raise

	# ensure data file exists
	data_path = Path(args.data)
	if not data_path.exists():
		raise FileNotFoundError(f"Dataset YAML not found at: {data_path.resolve()}")

	print(f"Starting training: model={args.model} data={data_path} epochs={args.epochs} imgsz={args.imgsz}")

	model = YOLO(args.model)

	# Train. ultralytics handles saving weights under project/name/weights
	model.train(
		data=str(data_path),
		epochs=args.epochs,
		imgsz=args.imgsz,
		batch=args.batch,
		workers=args.workers,
		project=args.project,
		name=args.name,
	)

	print("Training finished. Check the runs/train/ folder for results.")


if __name__ == '__main__':
	main()
