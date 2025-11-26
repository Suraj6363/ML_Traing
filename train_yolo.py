"""
Train a YOLOv8 face detector using Ultralytics.

This script trains YOLO specifically for face detection, which can then be used
by train_face_recognition.py and realtime_face_recognition.py for better face detection.

Example:
    python train_yolo.py --data_yaml final_dataset/data.yaml --model yolov8n.pt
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
    parser.add_argument("--device", type=str, default="cuda", help="Device: 'cuda', 'cpu', or GPU index like '0'.")
    parser.add_argument("--optimizer", type=str, default="AdamW", help="Optimizer: SGD, Adam, AdamW.")
    parser.add_argument("--lr0", type=float, default=0.001, help="Initial learning rate.")
    parser.add_argument("--lrf", type=float, default=0.01, help="Final OneCycleLR learning rate factor.")
    parser.add_argument("--patience", type=int, default=10, help="Early stopping patience.")
    parser.add_argument("--resume", action="store_true", help="Resume training from last checkpoint.")
    parser.add_argument("--amp", action="store_true", help="Enable Automatic Mixed Precision (AMP) training.")
    
    # Data augmentation parameters
    parser.add_argument("--augment", action="store_true", help="Enable data augmentation.")
    parser.add_argument("--fliplr", type=float, default=0.5, help="Left-right flip probability.")
    parser.add_argument("--flipud", type=float, default=0.2, help="Up-down flip probability.")
    parser.add_argument("--degrees", type=float, default=15.0, help="Image rotation (+/- degrees).")
    parser.add_argument("--translate", type=float, default=0.1, help="Image translation fraction.")
    parser.add_argument("--scale", type=float, default=0.5, help="Image scale gain.")
    parser.add_argument("--shear", type=float, default=2.0, help="Shear angle.")
    parser.add_argument("--perspective", type=float, default=0.0005, help="Perspective transform fraction.")
    parser.add_argument("--erasing", type=float, default=0.4, help="Random erasing probability.")
    parser.add_argument("--blur", type=float, default=0.3, help="Gaussian blur probability.")
    parser.add_argument("--gray", type=float, default=0.3, help="Grayscale augmentation probability.")
    
    parser.add_argument("--project", type=str, default="runs/face_train_advanced")
    parser.add_argument("--name", type=str, default="yolov8_face_augmented")
    return parser.parse_args()


def main():
    args = parse_args()
    if not args.data_yaml.exists():
        raise FileNotFoundError(f"data.yaml not found at {args.data_yaml}")

    if args.device.lower() == "cpu":
        device = "cpu"
    else:
        device = args.device
        if not torch.cuda.is_available():
            print("[WARN] CUDA not available, falling back to CPU.")
            device = "cpu"

    print(f"[INFO] Using device: {device}")
    model = YOLO(args.model)
    
    train_kwargs = {
        "data": str(args.data_yaml),
        "epochs": args.epochs,
        "imgsz": args.imgsz,
        "batch": args.batch,
        "device": device,
        "project": args.project,
        "name": args.name,
        "exist_ok": True,
    }
    
    # Optimization parameters
    if args.optimizer:
        train_kwargs["optimizer"] = args.optimizer
    if args.lr0:
        train_kwargs["lr0"] = args.lr0
    if args.lrf:
        train_kwargs["lrf"] = args.lrf
    if args.patience:
        train_kwargs["patience"] = args.patience
    if args.resume:
        train_kwargs["resume"] = True
    if args.amp:
        train_kwargs["amp"] = True
    
    # Data augmentation parameters
    if args.augment:
        train_kwargs["augment"] = True
    train_kwargs["fliplr"] = args.fliplr
    train_kwargs["flipud"] = args.flipud
    train_kwargs["degrees"] = args.degrees
    train_kwargs["translate"] = args.translate
    train_kwargs["scale"] = args.scale
    train_kwargs["shear"] = args.shear
    train_kwargs["perspective"] = args.perspective
    train_kwargs["erasing"] = args.erasing
    train_kwargs["blur"] = args.blur
    train_kwargs["gray"] = args.gray
    
    train_results = model.train(**train_kwargs)
    print(train_results)
    print(f"[DONE] Best model stored at {model.ckpt_path}")
    print(f"[INFO] Use this model in train_face_recognition.py with: --yolo_model {model.ckpt_path}")


if __name__ == "__main__":
    main()

