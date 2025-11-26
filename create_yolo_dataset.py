"""
Create YOLO-format dataset splits (train/val/test) from annotated images.

Assumes each image already has a matching `.txt` file with YOLO bbox labels.
Defaults point to the provided `Student_Dataset/Student_images` and
`Student_Dataset/Student_text` folders that live beside this script.

Example:
    python create_yolo_dataset.py \
        --train_ratio 0.7 --val_ratio 0.2 --test_ratio 0.1
"""

from __future__ import annotations

import argparse
import random
import shutil
from pathlib import Path
from typing import List, Tuple


IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def parse_args() -> argparse.Namespace:
    script_dir = Path(__file__).resolve().parent
    default_dataset_root = script_dir / "Student_Dataset"
    default_images_dir = default_dataset_root / "Student_images"
    default_labels_dir = default_dataset_root / "Student_text"
    default_output_root = script_dir / "final_dataset"

    parser = argparse.ArgumentParser(description="Create YOLO dataset splits.")
    parser.add_argument("--images_dir", type=Path, default=default_images_dir, help="Path containing student images.")
    parser.add_argument("--labels_dir", type=Path, default=default_labels_dir, help="Path containing YOLO txt labels.")
    parser.add_argument("--output_root", type=Path, default=default_output_root, help="Destination for YOLO dataset.")
    parser.add_argument("--train_ratio", type=float, default=0.7)
    parser.add_argument("--val_ratio", type=float, default=0.2)
    parser.add_argument("--test_ratio", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--class_name", type=str, default="face")
    return parser.parse_args()


def collect_pairs(images_dir: Path, labels_dir: Path) -> List[Tuple[Path, Path]]:
    pairs = []
    for img_path in images_dir.rglob("*"):
        if img_path.suffix.lower() not in IMAGE_EXTS:
            continue
        label_path = labels_dir / f"{img_path.stem}.txt"
        if not label_path.exists():
            raise FileNotFoundError(f"Missing label for {img_path.name} in {labels_dir}")
        pairs.append((img_path, label_path))
    return sorted(pairs)


def split_dataset(pairs: List[Tuple[Path, Path]], train_ratio: float, val_ratio: float, test_ratio: float, seed: int):
    if not abs(train_ratio + val_ratio + test_ratio - 1.0) < 1e-6:
        raise ValueError("train/val/test ratios must sum to 1.")
    random.seed(seed)
    random.shuffle(pairs)
    n = len(pairs)
    n_train = int(n * train_ratio)
    n_val = int(n * val_ratio)
    train = pairs[:n_train]
    val = pairs[n_train : n_train + n_val]
    test = pairs[n_train + n_val :]
    return {"train": train, "val": val, "test": test}


def setup_dirs(output_root: Path):
    for split in ("train", "val", "test"):
        (output_root / "images" / split).mkdir(parents=True, exist_ok=True)
        (output_root / "labels" / split).mkdir(parents=True, exist_ok=True)


def copy_pairs(split_name: str, pairs: List[Tuple[Path, Path]], output_root: Path):
    for img_src, lbl_src in pairs:
        img_dst = output_root / "images" / split_name / img_src.name
        lbl_dst = output_root / "labels" / split_name / lbl_src.name
        shutil.copy2(img_src, img_dst)
        shutil.copy2(lbl_src, lbl_dst)


def write_data_yaml(output_root: Path, class_name: str):
    yaml_path = output_root / "data.yaml"
    yaml_content = f"""path: {output_root.as_posix()}
train: images/train
val: images/val
test: images/test
names:
  0: {class_name}
"""
    yaml_path.write_text(yaml_content, encoding="utf-8")


def main():
    args = parse_args()
    if not args.images_dir.exists():
        raise FileNotFoundError(f"Images directory not found: {args.images_dir}")
    if not args.labels_dir.exists():
        raise FileNotFoundError(f"Labels directory not found: {args.labels_dir}")
    pairs = collect_pairs(args.images_dir, args.labels_dir)
    print(f"[INFO] Found {len(pairs)} annotated images.")
    splits = split_dataset(pairs, args.train_ratio, args.val_ratio, args.test_ratio, args.seed)
    setup_dirs(args.output_root)
    for split_name, split_pairs in splits.items():
        copy_pairs(split_name, split_pairs, args.output_root)
        print(f"[INFO] Copied {len(split_pairs)} samples to {split_name}.")
    write_data_yaml(args.output_root, args.class_name)
    print(f"[DONE] YOLO dataset ready at {args.output_root}")


if __name__ == "__main__":
    main()

