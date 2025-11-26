"""
Train a YOLOv8 face detector using Ultralytics.

Example:
    python train_yolo.py --data_yaml /mnt/data/final_dataset/data.yaml --model yolov8s.pt
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
from ultralytics import YOLO


def parse_args() -> argparse.Namespace:
    script_dir = Path(__file__).resolve().parent
    default_data_yaml = script_dir / "final_dataset" / "data.yaml"

    parser = argparse.ArgumentParser(description="Train YOLOv8 on face dataset.")
    parser.add_argument("--data_yaml", type=Path, default=default_data_yaml, help="Path to YOLO data.yaml.")
    parser.add_argument("--model", type=str, default="yolov8n.pt", help="Base YOLO checkpoint.")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--project", type=str, default="runs/face_train")
    parser.add_argument("--name", type=str, default="yolov8_face")
    return parser.parse_args()


def main():
    args = parse_args()
    if not args.data_yaml.exists():
        raise FileNotFoundError(f"data.yaml not found at {args.data_yaml}")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[INFO] Using device: {device}")
    model = YOLO(args.model)
    train_results = model.train(
        data=str(args.data_yaml),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=device,
        project=args.project,
        name=args.name,
        exist_ok=True,
    )
    print(train_results)
    print(f"[DONE] Best model stored at {model.ckpt_path}")


if __name__ == "__main__":
    main()

