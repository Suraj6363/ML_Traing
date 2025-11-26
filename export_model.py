"""
Export trained YOLOv8 model to ONNX and TFLite.

Example:
    python export_model.py --weights runs/face_train/yolov8_face/weights/best.pt --output_dir exports
"""

from __future__ import annotations

import argparse
from pathlib import Path

from ultralytics import YOLO


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export YOLOv8 weights.")
    parser.add_argument("--weights", type=Path, required=True, help="Path to best.pt.")
    parser.add_argument("--output_dir", type=Path, default=Path("exports"))
    parser.add_argument("--imgsz", type=int, default=640)
    return parser.parse_args()


def main():
    args = parse_args()
    model = YOLO(str(args.weights))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    print("[INFO] Exporting ONNX...")
    model.export(format="onnx", imgsz=args.imgsz, opset=12, dynamic=True, half=False, project=str(args.output_dir), name="onnx")
    print("[INFO] Exporting TFLite...")
    model.export(format="tflite", imgsz=args.imgsz, project=str(args.output_dir), name="tflite")
    print(f"[DONE] Files saved under {args.output_dir}")


if __name__ == "__main__":
    main()

