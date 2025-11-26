"""
Train a face recognition model that maps faces to student USNs using YOLO + FaceNet + SVM.

Dataset layout (already in your project):
  - Student_Dataset/Student_images/Suraj_1.jpg, Suraj_2.jpg, ...
  - Student_Dataset/Student_text/Suraj_1.txt, Suraj_2.txt, ...

Each .txt file contains lines like:
  Name : Suraj
  USN:2VD22EC018
  Roll_no:18
  SEM:7th
  BloodGroup : AB+

This script will:
  1. Read all images and their matching metadata files.
  2. Extract USN as the classification label.
  3. Detect faces using YOLOv8 (face detection).
  4. Compute face embeddings with FaceNet (InceptionResnetV1).
  5. Train an SVM classifier over embeddings.
  6. Save:
       - face_usn_model.pkl      (embeddings classifier + label encoder)
       - student_details.json    (USN -> details dict)
       - student_details.csv     (tabular export of all students)

Example:
    python train_face_recognition.py
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np
import torch
from facenet_pytorch import InceptionResnetV1
from ultralytics import YOLO
from PIL import Image
from sklearn.preprocessing import LabelEncoder
from sklearn.svm import SVC
import joblib


def parse_args() -> argparse.Namespace:
    script_dir = Path(__file__).resolve().parent
    default_images_dir = script_dir / "Student_Dataset" / "Student_images"
    default_text_dir = script_dir / "Student_Dataset" / "Student_text"

    parser = argparse.ArgumentParser(description="Train face recognition model (USN classification).")
    parser.add_argument("--images_dir", type=Path, default=default_images_dir)
    parser.add_argument("--text_dir", type=Path, default=default_text_dir)
    parser.add_argument("--model_out", type=Path, default=Path("face_usn_model.pkl"))
    parser.add_argument("--json_out", type=Path, default=Path("student_details.json"))
    parser.add_argument("--csv_out", type=Path, default=Path("student_details.csv"))
    parser.add_argument("--yolo_model", type=str, default="yolov8n.pt", help="YOLO model for face detection.")
    parser.add_argument("--conf_threshold", type=float, default=0.25, help="YOLO confidence threshold for face detection.")
    return parser.parse_args()


def parse_metadata(txt_path: Path) -> Dict[str, str]:
    """
    Parse a metadata .txt file into a dict with keys:
      Name, USN, Roll_no, SEM, BloodGroup
    The file may have spaces around ':' so we normalize carefully.
    """
    fields = {}
    if not txt_path.exists():
        raise FileNotFoundError(f"Metadata not found for {txt_path}")
    for line in txt_path.read_text(encoding="utf-8").splitlines():
        if ":" not in line:
            continue
        key, value = line.split(":", 1)
        key = key.strip().replace(" ", "").lower()
        value = value.strip()
        if key in ("name",):
            fields["Name"] = value
        elif key in ("usn",):
            fields["USN"] = value
        elif key in ("roll_no", "rollno", "roll"):
            fields["Roll_no"] = value
        elif key in ("sem", "semester"):
            fields["SEM"] = value
        elif key in ("bloodgroup", "blood_group"):
            fields["BloodGroup"] = value
    # Basic validation
    required = ["Name", "USN", "Roll_no", "SEM", "BloodGroup"]
    missing = [k for k in required if k not in fields]
    if missing:
        raise ValueError(f"Missing keys {missing} in {txt_path}")
    return fields


def collect_image_metadata_pairs(images_dir: Path, text_dir: Path) -> List[Tuple[Path, Path]]:
    pairs: List[Tuple[Path, Path]] = []
    for img_path in sorted(images_dir.glob("*.jpg")):
        meta_path = text_dir / (img_path.stem + ".txt")
        if not meta_path.exists():
            print(f"[WARN] Missing metadata for {img_path.name}, skipping.")
            continue
        pairs.append((img_path, meta_path))
    return pairs


def main():
    args = parse_args()
    if not args.images_dir.exists():
        raise FileNotFoundError(f"Images directory not found: {args.images_dir}")
    if not args.text_dir.exists():
        raise FileNotFoundError(f"Text directory not found: {args.text_dir}")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[INFO] Using device: {device}")

    # Face detector (YOLO) + embedding model (FaceNet)
    yolo = YOLO(args.yolo_model)
    resnet = InceptionResnetV1(pretrained="vggface2").eval().to(device)
    
    # FaceNet expects 160x160 RGB images
    face_size = 160

    pairs = collect_image_metadata_pairs(args.images_dir, args.text_dir)
    print(f"[INFO] Found {len(pairs)} image/metadata pairs.")

    embeddings: List[np.ndarray] = []
    labels: List[str] = []
    student_details: Dict[str, Dict[str, str]] = {}

    for idx, (img_path, meta_path) in enumerate(pairs, start=1):
        if idx % 100 == 0:
            print(f"[INFO] Processing {idx}/{len(pairs)}")

        meta = parse_metadata(meta_path)
        usn = meta["USN"]
        # Merge/update student details (same USN appears many times)
        student_details[usn] = meta

        # Read image with OpenCV
        bgr = cv2.imread(str(img_path))
        if bgr is None:
            print(f"[WARN] Failed to read {img_path}, skipping.")
            continue
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

        # Detect faces using YOLO
        results = yolo.predict(rgb, conf=args.conf_threshold, verbose=False, device=device)
        if not results or len(results) == 0:
            print(f"[WARN] No faces detected in {img_path}, skipping.")
            continue
        
        # Get first detected face (highest confidence)
        boxes = results[0].boxes
        if len(boxes) == 0:
            print(f"[WARN] No faces detected in {img_path}, skipping.")
            continue
        
        # Get the box with highest confidence
        confidences = boxes.conf.cpu().numpy()
        best_idx = int(np.argmax(confidences))
        box = boxes.xyxy[best_idx].cpu().numpy()  # [x1, y1, x2, y2]
        x1, y1, x2, y2 = map(int, box)
        
        # Crop face region with margin
        h, w = rgb.shape[:2]
        margin = 20
        x1 = max(0, x1 - margin)
        y1 = max(0, y1 - margin)
        x2 = min(w, x2 + margin)
        y2 = min(h, y2 + margin)
        
        face_crop = rgb[y1:y2, x1:x2]
        if face_crop.size == 0:
            print(f"[WARN] Invalid face crop in {img_path}, skipping.")
            continue
        
        # Resize to 160x160 for FaceNet
        face_pil = Image.fromarray(face_crop).resize((face_size, face_size), Image.LANCZOS)
        face_tensor = torch.from_numpy(np.array(face_pil)).permute(2, 0, 1).float() / 255.0  # (3,160,160)
        face_tensor = (face_tensor - 0.5) / 0.5  # Normalize to [-1, 1] for FaceNet
        
        # Get embedding
        with torch.no_grad():
            face_batch = face_tensor.unsqueeze(0).to(device)  # (1,3,160,160)
            emb = resnet(face_batch).cpu().numpy()[0]  # (512,)

        embeddings.append(emb)
        labels.append(usn)

    if not embeddings:
        raise RuntimeError("No valid face embeddings were extracted. Check your dataset.")

    X = np.stack(embeddings)  # (N, D)
    y = np.array(labels)
    print(f"[INFO] Collected {X.shape[0]} embeddings of dimension {X.shape[1]}.")

    # Encode USN labels to integers for SVM
    le = LabelEncoder()
    y_enc = le.fit_transform(y)

    print("[INFO] Training SVM classifier...")
    clf = SVC(kernel="linear", probability=True)
    clf.fit(X, y_enc)
    print("[DONE] Classifier trained.")

    # Save model + encoder
    model_obj = {
        "classifier": clf,
        "label_encoder": le,
        "embedding_dim": X.shape[1],
    }
    joblib.dump(model_obj, args.model_out)
    print(f"[DONE] Saved model to {args.model_out}")

    # Save JSON of student details
    args.json_out.write_text(json.dumps(student_details, indent=2), encoding="utf-8")
    print(f"[DONE] Saved student details JSON to {args.json_out}")

    # Save CSV export
    with args.csv_out.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["USN", "Name", "Roll_no", "SEM", "BloodGroup"])
        for usn, meta in sorted(student_details.items()):
            writer.writerow(
                [
                    usn,
                    meta.get("Name", ""),
                    meta.get("Roll_no", ""),
                    meta.get("SEM", ""),
                    meta.get("BloodGroup", ""),
                ]
            )
    print(f"[DONE] Saved student details CSV to {args.csv_out}")


if __name__ == "__main__":
    main()


