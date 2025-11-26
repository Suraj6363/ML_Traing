"""
Run inference on a single image using a trained YOLOv8 face model.

Example:
    python test_image.py --weights runs/face_train/yolov8_face/weights/best.pt --image sample.jpg
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
from ultralytics import YOLO


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Test YOLOv8 model on an image.")
    parser.add_argument("--weights", type=Path, required=True, help="Path to best.pt.")
    parser.add_argument("--image", type=Path, required=True, help="Image to run inference on.")
    parser.add_argument("--conf", type=float, default=0.25, help="Confidence threshold.")
    parser.add_argument("--show", action="store_true", help="Display result window.")
    parser.add_argument("--save", type=Path, help="Optional path to save annotated image.")
    return parser.parse_args()


def draw_boxes(image, boxes, scores):
    for box, score in zip(boxes, scores):
        x1, y1, x2, y2 = map(int, box)
        cv2.rectangle(image, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(image, f"face {score:.2f}", (x1, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
    return image


def main():
    args = parse_args()
    model = YOLO(str(args.weights))
    results = model.predict(source=str(args.image), conf=args.conf, save=False, device="cuda" if model.device.type != "cpu" else "cpu")
    image = cv2.imread(str(args.image))
    if image is None:
        raise FileNotFoundError(args.image)
    for result in results:
        boxes = result.boxes.xyxy.cpu().numpy()
        scores = result.boxes.conf.cpu().numpy()
        draw_boxes(image, boxes, scores)
    if args.save:
        cv2.imwrite(str(args.save), image)
        print(f"[INFO] Saved output to {args.save}")
    if args.show:
        cv2.imshow("YOLO Face Detection", image)
        cv2.waitKey(0)
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()

