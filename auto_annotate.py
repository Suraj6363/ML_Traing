"""
Auto-annotate face images using YOLO or RetinaFace (InsightFace) or MTCNN.

This script creates YOLO-format annotation files (.txt) for face detection training.
Use this if you need to create annotations for training a custom YOLO face detector.

Example:
    python auto_annotate.py --dataset_root Student_Dataset/Student_images --detector retinaface
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Iterable, List, Tuple

import cv2
import numpy as np

try:
    from insightface.app import FaceAnalysis
except ImportError:
    FaceAnalysis = None

try:
    from facenet_pytorch import MTCNN
except ImportError:
    MTCNN = None

try:
    from ultralytics import YOLO
except ImportError:
    YOLO = None


IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Auto-annotate faces with bounding boxes.")
    parser.add_argument(
        "--dataset_root",
        type=Path,
        required=True,
        help="Path to dataset root containing images.",
    )
    parser.add_argument(
        "--detector",
        choices=("yolo", "retinaface", "mtcnn"),
        default="retinaface",
        help="Detector backend to use.",
    )
    parser.add_argument(
        "--yolo_model",
        type=str,
        default="yolov8n.pt",
        help="YOLO model path (only used if --detector yolo).",
    )
    parser.add_argument(
        "--min_score",
        type=float,
        default=0.8,
        help="Minimum detection confidence to keep a box.",
    )
    parser.add_argument(
        "--max_faces",
        type=int,
        default=5,
        help="Maximum faces per image.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing annotation txt files.",
    )
    parser.add_argument(
        "--save_debug",
        action="store_true",
        help="Save debug image overlays.",
    )
    return parser.parse_args()


def collect_images(root: Path) -> List[Path]:
    return sorted([p for p in root.rglob("*") if p.suffix.lower() in IMAGE_EXTS])


def ensure_detector(detector_name: str, yolo_model: str = None):
    if detector_name == "yolo":
        if YOLO is None:
            raise ImportError("ultralytics not installed. Run `pip install ultralytics`.")
        return YOLO(yolo_model or "yolov8n.pt")
    if detector_name == "retinaface":
        if FaceAnalysis is None:
            raise ImportError("insightface not installed. Run `pip install insightface`.")
        app = FaceAnalysis(name="buffalo_l")
        app.prepare(ctx_id=0 if cv2.cuda.getCudaEnabledDeviceCount() > 0 else -1)
        return app
    if detector_name == "mtcnn":
        if MTCNN is None:
            raise ImportError("facenet-pytorch not installed. Run `pip install facenet-pytorch`.")
        return MTCNN(keep_all=True, device="cuda" if cv2.cuda.getCudaEnabledDeviceCount() > 0 else "cpu")
    raise ValueError(f"Unsupported detector {detector_name}")


def detect_faces_yolo(detector, image: np.ndarray, min_score: float, max_faces: int) -> Iterable[Tuple[float, float, float, float, float]]:
    results = detector.predict(image, conf=min_score, verbose=False)
    if not results or len(results) == 0:
        return
    boxes = results[0].boxes
    if len(boxes) == 0:
        return
    for i, box in enumerate(boxes[:max_faces]):
        x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
        conf = float(box.conf[0].cpu().numpy())
        yield float(x1), float(y1), float(x2), float(y2), conf


def detect_faces_retinaface(detector, image: np.ndarray, min_score: float, max_faces: int) -> Iterable[Tuple[float, float, float, float, float]]:
    detections = detector.get(image)
    
    def _score(det) -> float:
        s = getattr(det, "det_score", None)
        if s is None:
            s = getattr(det, "score", None)
        if s is None:
            bbox = getattr(det, "bbox", None)
            if bbox is not None and len(bbox) > 4:
                s = float(bbox[4])
        if s is None:
            s = 1.0
        return float(s)
    
    for det in sorted(detections, key=_score, reverse=True)[:max_faces]:
        score = _score(det)
        if score < min_score:
            continue
        x1, y1, x2, y2 = map(float, det.bbox[:4])
        yield x1, y1, x2, y2, score


def detect_faces_mtcnn(detector, image: np.ndarray, min_score: float, max_faces: int) -> Iterable[Tuple[float, float, float, float, float]]:
    boxes, probs = detector.detect(image)
    if boxes is None:
        return
    pairs = sorted(zip(boxes, probs), key=lambda bp: float(bp[1]), reverse=True)[:max_faces]
    for box, score in pairs:
        if score < min_score:
            continue
        x1, y1, x2, y2 = map(float, box)
        yield x1, y1, x2, y2, float(score)


def save_yolo_label(label_path: Path, image_shape: Tuple[int, int], boxes: List[Tuple[float, float, float, float]]):
    h, w = image_shape
    lines = []
    for x1, y1, x2, y2 in boxes:
        x_c = ((x1 + x2) / 2) / w
        y_c = ((y1 + y2) / 2) / h
        bw = (x2 - x1) / w
        bh = (y2 - y1) / h
        x_c = np.clip(x_c, 0, 1)
        y_c = np.clip(y_c, 0, 1)
        bw = np.clip(bw, 0, 1)
        bh = np.clip(bh, 0, 1)
        lines.append(f"0 {x_c:.6f} {y_c:.6f} {bw:.6f} {bh:.6f}")
    if lines:
        label_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    else:
        label_path.write_text("", encoding="utf-8")


def maybe_save_debug(image: np.ndarray, boxes: List[Tuple[float, float, float, float]], out_path: Path):
    debug = image.copy()
    for x1, y1, x2, y2 in boxes:
        cv2.rectangle(debug, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 0), 2)
    cv2.imwrite(str(out_path), debug)


def main():
    args = parse_args()
    dataset_root: Path = args.dataset_root
    if not dataset_root.exists():
        sys.exit(f"Dataset root {dataset_root} does not exist.")

    detector = ensure_detector(args.detector, args.yolo_model)
    images = collect_images(dataset_root)
    print(f"[INFO] Found {len(images)} images under {dataset_root}.")

    stats = {"annotated": 0, "skipped": 0}
    for img_path in images:
        label_path = img_path.with_suffix(".txt")
        if label_path.exists() and not args.overwrite:
            stats["skipped"] += 1
            continue

        image = cv2.imread(str(img_path))
        if image is None:
            print(f"[WARN] Failed to read {img_path}, skipping.")
            continue

        if args.detector == "yolo":
            detections = list(detect_faces_yolo(detector, image, args.min_score, args.max_faces))
        elif args.detector == "retinaface":
            detections = list(detect_faces_retinaface(detector, image, args.min_score, args.max_faces))
        else:  # mtcnn
            detections = list(detect_faces_mtcnn(detector, image[:, :, ::-1], args.min_score, args.max_faces))

        boxes = [(x1, y1, x2, y2) for x1, y1, x2, y2, _ in detections]
        save_yolo_label(label_path, image.shape[:2], boxes)
        if args.save_debug and boxes:
            debug_path = img_path.with_name(img_path.stem + "_debug.jpg")
            maybe_save_debug(image, boxes, debug_path)

        stats["annotated"] += 1

    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()

