"""
Real-time face recognition using webcam with YOLO + FaceNet + SVM.

Pipeline:
  - Load face_usn_model.pkl  (SVM + label encoder over FaceNet embeddings)
  - Load student_details.json (USN -> details)
  - Open default webcam (id=0)
  - For each frame:
      * Detect faces using YOLO
      * Compute embeddings with FaceNet
      * Predict USN with SVM
      * Look up details
      * Draw bounding box + Name, USN, SEM, Roll_no, BloodGroup

Example:
    python realtime_face_recognition.py --camera 0
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, Tuple

import cv2
import numpy as np
import torch
from facenet_pytorch import InceptionResnetV1
from ultralytics import YOLO
import joblib
from PIL import Image


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Real-time face recognition (USN lookup).")
    parser.add_argument("--model", type=Path, default=Path("face_usn_model.pkl"), help="Trained classifier file.")
    parser.add_argument(
        "--details_json",
        type=Path,
        default=Path("student_details.json"),
        help="JSON with student details.",
    )
    parser.add_argument("--camera", type=int, default=0, help="Webcam index (0 is default).")
    parser.add_argument("--yolo_model", type=str, default="yolov8n.pt", help="YOLO model for face detection.")
    parser.add_argument("--conf_threshold", type=float, default=0.25, help="YOLO confidence threshold for face detection.")
    parser.add_argument("--score_threshold", type=float, default=0.50, help="Minimum classifier confidence to show ID.")
    return parser.parse_args()


def load_student_details(path: Path) -> Dict[str, Dict[str, str]]:
    if not path.exists():
        raise FileNotFoundError(f"Student details JSON not found: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def main():
    args = parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[INFO] Using device: {device}")

    if not args.model.exists():
        raise FileNotFoundError(f"Model file not found: {args.model}")
    model_obj = joblib.load(args.model)
    clf = model_obj["classifier"]
    le = model_obj["label_encoder"]

    student_details = load_student_details(args.details_json)

    # Face detector (YOLO) + embedder (FaceNet)
    yolo = YOLO(args.yolo_model)
    resnet = InceptionResnetV1(pretrained="vggface2").eval().to(device)
    face_size = 160  # FaceNet expects 160x160

    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        raise RuntimeError(f"Unable to open camera index {args.camera}")

    print("[INFO] Press ESC to quit.")
    while True:
        ret, frame_bgr = cap.read()
        if not ret:
            print("[WARN] Failed to grab frame, retrying...")
            continue

        # Convert frame to RGB for YOLO
        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        annotated = frame_bgr.copy()

        # Detect faces using YOLO
        results = yolo.predict(frame_rgb, conf=args.conf_threshold, verbose=False, device=device)
        
        if results and len(results) > 0:
            boxes_yolo = results[0].boxes
            if len(boxes_yolo) > 0:
                # Process all detected faces
                embeddings_list = []
                boxes_list = []
                confidences_list = []
                
                for box in boxes_yolo:
                    x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                    conf = float(box.conf[0].cpu().numpy())
                    x1, y1, x2, y2 = map(int, [x1, y1, x2, y2])
                    
                    # Crop face with margin
                    h, w = frame_rgb.shape[:2]
                    margin = 20
                    x1_crop = max(0, x1 - margin)
                    y1_crop = max(0, y1 - margin)
                    x2_crop = min(w, x2 + margin)
                    y2_crop = min(h, y2 + margin)
                    
                    face_crop = frame_rgb[y1_crop:y2_crop, x1_crop:x2_crop]
                    if face_crop.size == 0:
                        continue
                    
                    # Resize to 160x160 for FaceNet
                    face_pil = Image.fromarray(face_crop).resize((face_size, face_size), Image.LANCZOS)
                    face_tensor = torch.from_numpy(np.array(face_pil)).permute(2, 0, 1).float() / 255.0
                    face_tensor = (face_tensor - 0.5) / 0.5  # Normalize to [-1, 1]
                    
                    with torch.no_grad():
                        face_batch = face_tensor.unsqueeze(0).to(device)
                        emb = resnet(face_batch).cpu().numpy()[0]
                    
                    embeddings_list.append(emb)
                    boxes_list.append([x1, y1, x2, y2])
                    confidences_list.append(conf)
                
                # Predict USN for each detected face
                for emb, box_coords, yolo_conf in zip(embeddings_list, boxes_list, confidences_list):
                    # Classifier prediction
                    emb_2d = emb.reshape(1, -1)
                    proba = clf.predict_proba(emb_2d)[0]
                    top_idx = int(np.argmax(proba))
                    top_score = float(proba[top_idx])
                    
                    x1, y1, x2, y2 = box_coords
                    
                    if top_score < args.score_threshold:
                        label_text = "Unknown"
                        usn = None
                    else:
                        usn = le.inverse_transform([top_idx])[0]
                        info = student_details.get(usn, {})
                        name = info.get("Name", "Unknown")
                        sem = info.get("SEM", "")
                        roll = info.get("Roll_no", "")
                        bg = info.get("BloodGroup", "")
                        label_text = f"{name} | {usn} | SEM:{sem} | Roll:{roll} | BG:{bg}"
                    
                    cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 255, 0), 2)
                    cv2.putText(
                        annotated,
                        label_text,
                        (x1, max(0, y1 - 10)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.5,
                        (0, 255, 0),
                        1,
                        cv2.LINE_AA,
                    )

        cv2.imshow("Face Recognition - USN", annotated)
        key = cv2.waitKey(1) & 0xFF
        if key == 27:  # ESC
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()


