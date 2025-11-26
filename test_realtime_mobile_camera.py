"""
Real-time inference using YOLOv8 face model on a mobile IP camera stream.

Example:
    python test_realtime_mobile_camera.py \
        --weights runs/face_train/yolov8_face/weights/best.pt \
        --stream_url http://192.168.1.x:8080/video
"""

from __future__ import annotations

import argparse
import time

import cv2
from ultralytics import YOLO


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Test YOLOv8 face model on IP webcam.")
    parser.add_argument("--weights", required=True, help="Path to trained YOLO weight file (best.pt).")
    parser.add_argument("--stream_url", default="http://192.168.1.x:8080/video")
    parser.add_argument("--conf", type=float, default=0.3)
    parser.add_argument("--show_fps", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    model = YOLO(args.weights)
    device = "cuda" if model.device.type != "cpu" else "cpu"
    cap = cv2.VideoCapture(args.stream_url)
    if not cap.isOpened():
        raise RuntimeError(f"Unable to open stream {args.stream_url}")
    prev_time = time.time()
    while True:
        ret, frame = cap.read()
        if not ret:
            print("[WARN] Failed to grab frame, retrying...")
            time.sleep(0.05)
            continue
        results = model.predict(source=frame, conf=args.conf, device=device, verbose=False)
        annotated = frame.copy()
        for result in results:
            boxes = result.boxes.xyxy.cpu().numpy()
            scores = result.boxes.conf.cpu().numpy()
            for (x1, y1, x2, y2), score in zip(boxes, scores):
                cv2.rectangle(annotated, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 0), 2)
                cv2.putText(annotated, f"{score:.2f}", (int(x1), int(y1) - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
        if args.show_fps:
            curr = time.time()
            fps = 1.0 / (curr - prev_time)
            prev_time = curr
            cv2.putText(annotated, f"FPS: {fps:.1f}", (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
        cv2.imshow("YOLOv8 Face - Mobile Stream", annotated)
        if cv2.waitKey(1) & 0xFF == 27:
            break
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()

