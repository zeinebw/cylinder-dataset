
#!/usr/bin/env python3
"""
validate_dataset.py
--------------------
Standalone QA script for YOLO-format object detection datasets.
Checks: image/label pairing, bbox validity, tiny boxes, duplicates,
corrupt images, and prints a summary report.

Usage:
    python validate_dataset.py --root ./cylinder-dataset --yaml dataset.yaml
"""

import argparse
import sys
from pathlib import Path
from collections import defaultdict

try:
    from PIL import Image
except ImportError:
    print("Pillow is required. Install with: pip install -r requirements.txt")
    sys.exit(1)

try:
    import yaml
except ImportError:
    yaml = None

# ---------- Config thresholds ----------
MIN_BOX_AREA_FRAC = 0.0005   # flag boxes smaller than 0.05% of image area
VALID_IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".avif"}
DUPLICATE_DECIMALS = 4        # rounding precision for duplicate detection


class Issue:
    def __init__(self, level, image, message):
        self.level = level  # "ERROR" | "WARNING"
        self.image = image
        self.message = message

    def __str__(self):
        return f"[{self.level}] {self.image}: {self.message}"


def load_classes(yaml_path: Path):
    if yaml_path and yaml_path.exists() and yaml is not None:
        with open(yaml_path, "r") as f:
            data = yaml.safe_load(f)
        names = data.get("names", {})
        if isinstance(names, dict):
            return {int(k): v for k, v in names.items()}
        elif isinstance(names, list):
            return {i: n for i, n in enumerate(names)}
    return {0: "gas_cylinder"}


def find_pairs(root, split):
    """
    Retourne (pairs, missing_labels, orphan_labels) pour un split donné.
    - pairs : liste de tuples (image, label) de chemins
    - missing_labels : images sans fichier .txt correspondant
    - orphan_labels : fichiers .txt sans image correspondante
    """
    images_dir = root / "images" / split
    labels_dir = root / "labels" / split

    image_exts = {".jpg", ".jpeg", ".png", ".webp", ".avif"}
    images = {
        f.stem: f for f in images_dir.glob("*")
        if f.suffix.lower() in image_exts
    }
    labels = {
        f.stem: f for f in labels_dir.glob("*.txt")
    }

    missing_labels = [images[n] for n in sorted(images.keys() - labels.keys())]
    orphan_labels = [labels[n] for n in sorted(labels.keys() - images.keys())]

    pairs = [(images[n], labels[n]) for n in sorted(images.keys() & labels.keys())]

    return pairs, missing_labels, orphan_labels


def check_image_integrity(img_path: Path):
    """Returns (is_valid, width, height)"""
    try:
        with Image.open(img_path) as im:
            im.verify()  # checks structure without full decode
        with Image.open(img_path) as im:  # re-open after verify()
            width, height = im.size
        return True, width, height
    except Exception as e:
        return False, None, None


def parse_label_file(lbl_path: Path, num_classes_known, issues, img_name):
    """Parse YOLO label file, return list of boxes [(cls, x,y,w,h)]"""
    boxes = []
    if lbl_path.stat().st_size == 0:
        return boxes  # valid empty (negative image)

    with open(lbl_path, "r") as f:
        lines = [l.strip() for l in f if l.strip()]

    for i, line in enumerate(lines):
        parts = line.split()
        if len(parts) != 5:
            issues.append(Issue("ERROR", img_name,
                          f"Line {i+1} malformed (expected 5 values): '{line}'"))
            continue
        try:
            cls_id = int(parts[0])
            x, y, w, h = map(float, parts[1:])
        except ValueError:
            issues.append(Issue("ERROR", img_name, f"Line {i+1} non-numeric values"))
            continue

        if cls_id not in num_classes_known:
            issues.append(Issue("WARNING", img_name,
                          f"Line {i+1} unknown class_id {cls_id}"))

        for name, val in [("x_center", x), ("y_center", y), ("width", w), ("height", h)]:
            if not (0.0 <= val <= 1.0):
                issues.append(Issue("ERROR", img_name,
                              f"Line {i+1} {name}={val} outside [0.0, 1.0]"))

        if w <= 0 or h <= 0:
            issues.append(Issue("ERROR", img_name, f"Line {i+1} non-positive width/height"))

        # bbox must stay within image after denormalization sanity check
        x_min, x_max = x - w / 2, x + w / 2
        y_min, y_max = y - h / 2, y + h / 2
        if x_min < -0.01 or x_max > 1.01 or y_min < -0.01 or y_max > 1.01:
            issues.append(Issue("WARNING", img_name,
                          f"Line {i+1} box extends beyond image bounds"))

        boxes.append((cls_id, x, y, w, h))

    return boxes


def flag_tiny_and_duplicates(boxes, img_name, issues):
    seen = set()
    for (cls_id, x, y, w, h) in boxes:
        area = w * h
        if area < MIN_BOX_AREA_FRAC:
            issues.append(Issue("WARNING", img_name,
                          f"Tiny bounding box detected (area={area:.6f} of image) "
                          f"cls={cls_id}"))

        key = (cls_id, round(x, DUPLICATE_DECIMALS), round(y, DUPLICATE_DECIMALS),
               round(w, DUPLICATE_DECIMALS), round(h, DUPLICATE_DECIMALS))
        if key in seen:
            issues.append(Issue("WARNING", img_name, f"Duplicate box coordinates: {key}"))
        seen.add(key)


def run_validation(root: Path, yaml_path: Path):
    classes = load_classes(yaml_path)
    issues = []
    stats = {
        "train": {"images": 0, "boxes": 0, "pos": 0, "neg": 0},
        "val":   {"images": 0, "boxes": 0, "pos": 0, "neg": 0},
    }
    total_boxes = 0
    total_images = 0

    for split in ["train", "val"]:
        pairs, missing_labels, orphan_labels = find_pairs(root, split)

        for img_path in missing_labels:
            issues.append(Issue("ERROR", img_path.name, "Missing corresponding label file"))

        for lbl_path in orphan_labels:
            issues.append(Issue("ERROR", lbl_path.name, "Label file has no matching image"))

        for img_path, lbl_path in pairs:
            valid, w, h = check_image_integrity(img_path)
            if not valid:
                issues.append(Issue("ERROR", img_path.name, "Corrupt or unreadable image file"))
                continue

            boxes = parse_label_file(lbl_path, classes.keys(), issues, img_path.name)
            flag_tiny_and_duplicates(boxes, img_path.name, issues)

            stats[split]["images"] += 1
            stats[split]["boxes"] += len(boxes)
            if len(boxes) == 0:
                stats[split]["neg"] += 1
            else:
                stats[split]["pos"] += 1

            total_boxes += len(boxes)
            total_images += 1

    return issues, stats, total_images, total_boxes, classes


def print_report(issues, stats, total_images, total_boxes, classes):
    print("\n" + "=" * 60)
    print("📊  DATASET VALIDATION REPORT")
    print("=" * 60)
    print(f"Classes: {classes}")
    print(f"\nTotal images checked : {total_images}")
    print(f"Total bounding boxes  : {total_boxes}\n")

    for split, s in stats.items():
        print(f"-- {split.upper()} --")
        print(f"   images : {s['images']}  (positive: {s['pos']}, negative: {s['neg']})")
        print(f"   boxes  : {s['boxes']}")

    errors = [i for i in issues if i.level == "ERROR"]
    warnings = [i for i in issues if i.level == "WARNING"]

    print(f"\n🔴 Errors   : {len(errors)}")
    print(f"🟡 Warnings : {len(warnings)}")

    if issues:
        print("\n--- Details ---")
        for i in issues:
            print(str(i))
    else:
        print("\n✅ No issues found. Dataset looks clean!")

    print("=" * 60)
    return len(errors)


def main():
    parser = argparse.ArgumentParser(description="Validate a YOLO-format dataset.")
    parser.add_argument("--root", type=str, default=".", help="Dataset root directory")
    parser.add_argument("--yaml", type=str, default="dataset.yaml", help="Path to dataset.yaml")
    args = parser.parse_args()

    root = Path(args.root)
    yaml_path = root / args.yaml

    issues, stats, total_images, total_boxes, classes = run_validation(root, yaml_path)
    n_errors = print_report(issues, stats, total_images, total_boxes, classes)

    sys.exit(1 if n_errors > 0 else 0)


if __name__ == "__main__":
    main()