"""
Fine-tune YOLO-seg for pancake segmentation.

Takes an `images/` + `labels/` folder annotated in YOLO-seg format
(normalized polygons, class 0 = pancake) and produces `best.pt` plus an
evaluation on the test split. The split is grouped by source video
(inferred from the file name) to avoid leakage between splits.

Usage:
    python 1_train_segmentation.py --help
    python 1_train_segmentation.py --data-in seg_data --out output/segmentation
"""
from __future__ import annotations

import argparse
import json
import random
import re
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np

from utils import assign_splits, pick_device

# Base configuration (tuned hyperparameters)
SCRIPT_DIR = Path(__file__).resolve().parent

CONFIG = {
    "model": "yolo11s-seg.pt",        # Ultralytics base weights (downloaded automatically)
    "imgsz": 960,
    "epochs": 100,
    "batch": -1,                       # -1 = auto-batch (CUDA only; on CPU cpu_batch is used)
    "cpu_batch": 8,                    # fixed batch size when training on CPU
    "patience": 30,
    "workers": 4,
    "class_names": {0: "pancake"},
    "splits": {"train": 0.70, "val": 0.15, "test": 0.15, "seed": 42},
    "augmentation": {"enabled": True, "per_image": 3, "jpeg_quality": 92},
    "image_exts": (".jpg", ".jpeg", ".png", ".bmp"),
}

IMG_EXTS = CONFIG["image_exts"]
# Source-video prefix = file name without the trailing frame index.
# Matches names such as "pancake1_top_f000123" or "pancake1_top-000123" and extracts "pancake1_top".
_GROUP_RE = re.compile(r"^(.*?)[_-](?:f|frame)?\d{1,7}$", re.IGNORECASE)

# Reading / writing YOLO-seg labels (polygons)
def load_polys(label_path: Path) -> list[np.ndarray]:
    """Return the list of Nx2 polygons normalized to [0, 1]; one line per object."""
    polys: list[np.ndarray] = []
    if not label_path.exists():
        return polys
    txt = label_path.read_text(encoding="utf-8").strip()
    if not txt:
        return polys
    for line in txt.splitlines():
        parts = line.split()
        # class + xy pairs: at least 3 vertices -> >= 7 tokens, odd count
        if len(parts) < 7 or len(parts) % 2 != 1:
            continue
        try:
            nums = [float(x) for x in parts[1:]]
            polys.append(np.asarray(nums, dtype=np.float32).reshape(-1, 2))
        except ValueError:
            continue
    return polys

def save_polys(label_path: Path, polys: list[np.ndarray], cls: int = 0) -> None:
    """Write polygons to a YOLO-seg label file (empty file if there are none)."""
    label_path.parent.mkdir(parents=True, exist_ok=True)
    lines = [f"{cls} " + " ".join(f"{v:.6f}" for v in p.flatten()) for p in polys]
    label_path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")

def polys_to_mask(polys: list[np.ndarray], h: int, w: int) -> np.ndarray:
    """Rasterize normalized polygons into a binary HxW mask."""
    mask = np.zeros((h, w), dtype=np.uint8)
    for poly in polys:
        pts = (poly * np.array([w, h], dtype=np.float32)).astype(np.int32)
        cv2.fillPoly(mask, [pts], 1)
    return mask

def mask_to_polys(mask: np.ndarray, w: int, h: int) -> list[np.ndarray]:
    """Contours of the binary mask, simplified and renormalized to [0, 1]."""
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    out: list[np.ndarray] = []
    for cnt in contours:
        if cv2.contourArea(cnt) < 10:
            continue
        # approxPolyDP: tolerance proportional to the perimeter (0.5%) but never
        # below 1.5 px, so that a large polygon is not over-simplified
        peri = cv2.arcLength(cnt, True)
        eps = max(1.5, 0.005 * peri)
        approx = cv2.approxPolyDP(cnt, eps, True).reshape(-1, 2)
        if approx.shape[0] < 3:
            continue
        norm = np.clip(approx.astype(np.float32) / np.array([w, h], dtype=np.float32), 0.0, 1.0)
        out.append(norm)
    return out

def collect_pairs(images_dir: Path, labels_dir: Path) -> list[dict]:
    """Return a list of {image, label, positive, group}. Images without a
    label (or with an empty label) are treated as background (negatives)."""
    if not images_dir.exists():
        sys.exit(2)
    pairs: list[dict] = []
    images = sorted(p for p in images_dir.iterdir() if p.suffix.lower() in IMG_EXTS)
    for img in images:
        lbl = labels_dir / f"{img.stem}.txt"
        polys = load_polys(lbl)
        valid = []
        for poly in polys:
            if (poly < 0).any() or (poly > 1).any():
                continue
            if len(poly) < 3:
                continue
            valid.append(poly)
        positive = len(valid) > 0
        m = _GROUP_RE.match(img.stem)
        group = m.group(1) if m else img.stem
        pairs.append({"image": img, "label": lbl, "positive": positive, "group": group})
    if not pairs:
        sys.exit(2)
    return pairs

def build_yolo_tree(pairs: list[dict], split_of_group: dict[str, str],
                    out_root: Path) -> Path:
    """Copy images and labels into the Ultralytics images/{split} + labels/{split} layout."""
    yolo_root = out_root / "dataset"
    for split in ("train", "val", "test"):
        (yolo_root / "images" / split).mkdir(parents=True, exist_ok=True)
        (yolo_root / "labels" / split).mkdir(parents=True, exist_ok=True)
    for p in pairs:
        split = split_of_group[p["group"]]
        dst_img = yolo_root / "images" / split / p["image"].name
        dst_lbl = yolo_root / "labels" / split / f"{p['image'].stem}.txt"
        shutil.copy2(p["image"], dst_img)
        polys = load_polys(p["label"]) if p["positive"] else []
        save_polys(dst_lbl, polys, cls=0)
    return yolo_root

def write_dataset_yaml(yolo_root: Path, class_names: dict) -> Path:
    """Write the Ultralytics dataset.yaml for the materialized dataset."""
    import yaml
    data = {
        "path": str(yolo_root.resolve()).replace("\\", "/"),
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "names": {int(k): v for k, v in class_names.items()},
    }
    out = yolo_root / "dataset.yaml"
    with open(out, "w", encoding="utf-8") as f:
        yaml.safe_dump(data, f, sort_keys=False, allow_unicode=True)
    return out

def offline_augment(yolo_root: Path, n_per_image: int, seed: int,
                    jpeg_quality: int) -> None:
    """Write `n_per_image` augmented copies of every training image (skipped if
    albumentations is not installed)."""
    try:
        import albumentations as A
    except Exception:
        return
    from tqdm import tqdm

    def _gauss_noise():
        # newer albumentations versions use std_range, older ones use var_limit
        try:
            return A.GaussNoise(std_range=(0.02, 0.08), p=0.3)
        except TypeError:
            return A.GaussNoise(var_limit=(5.0, 20.0), p=0.3)

    def _compression():
        # newer albumentations versions use quality_range, older ones use quality_lower/upper
        try:
            return A.ImageCompression(quality_range=(70, 95), p=0.4)
        except TypeError:
            return A.ImageCompression(quality_lower=70, quality_upper=95, p=0.4)

    transform = A.Compose([
        A.RandomBrightnessContrast(brightness_limit=0.2, contrast_limit=0.2, p=0.7),
        A.RandomGamma(gamma_limit=(80, 120), p=0.5),
        A.HueSaturationValue(hue_shift_limit=8, sat_shift_limit=12, val_shift_limit=8, p=0.5),
        A.OneOf([A.GaussianBlur(blur_limit=(3, 5), p=1.0),
                 A.MotionBlur(blur_limit=(3, 5), p=1.0)], p=0.3),
        _gauss_noise(),
        _compression(),
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.2),
        A.Affine(scale=(0.9, 1.1), translate_percent=(-0.05, 0.05),
                 rotate=(-15, 15), shear=0, p=0.7, keep_ratio=False),
        A.Perspective(scale=(0.02, 0.05), p=0.2),
    ])

    img_dir = yolo_root / "images" / "train"
    lbl_dir = yolo_root / "labels" / "train"
    images = [p for p in sorted(img_dir.glob("*")) if p.suffix.lower() in IMG_EXTS and "_aug" not in p.stem]
    rng = random.Random(seed)
    for img_p in tqdm(images, desc="aug"):
        lbl = lbl_dir / f"{img_p.stem}.txt"
        img = cv2.imread(str(img_p), cv2.IMREAD_COLOR)
        if img is None:
            continue
        h, w = img.shape[:2]
        polys = load_polys(lbl)
        mask = polys_to_mask(polys, h, w) if polys else None
        for i in range(n_per_image):
            seed_i = rng.randint(0, 2 ** 31 - 1)
            random.seed(seed_i)
            np.random.seed(seed_i % (2 ** 32))
            if mask is not None:
                aug = transform(image=img, mask=mask)
                new_polys = mask_to_polys(aug["mask"], aug["image"].shape[1], aug["image"].shape[0])
            else:
                aug = transform(image=img)
                new_polys = []
            out_img = img_dir / f"{img_p.stem}_aug{i:02d}.jpg"
            out_lbl = lbl_dir / f"{img_p.stem}_aug{i:02d}.txt"
            cv2.imwrite(str(out_img), aug["image"], [int(cv2.IMWRITE_JPEG_QUALITY), jpeg_quality])
            save_polys(out_lbl, new_polys, cls=0)

def train_and_eval(dataset_yaml: Path, out_root: Path, device, args) -> None:
    """Train YOLO-seg, copy best.pt to `out_root` and write eval_test.json."""
    try:
        from ultralytics import YOLO
    except ImportError:
        sys.exit(2)

    batch = int(args.batch)
    if device == "cpu" and batch == -1:
        batch = int(CONFIG["cpu_batch"])

    runs_dir = out_root / "runs"
    runs_dir.mkdir(parents=True, exist_ok=True)

    model = YOLO(args.model)
    results = model.train(
        data=str(dataset_yaml),
        imgsz=int(args.imgsz),
        epochs=int(args.epochs),
        batch=batch,
        device=device,
        patience=int(CONFIG["patience"]),
        workers=int(CONFIG["workers"]),
        project=str(runs_dir),
        name="train",
        exist_ok=True,
    )

    save_dir = Path(getattr(results, "save_dir", runs_dir / "train"))
    best = save_dir / "weights" / "best.pt"
    if best.exists():
        dst = out_root / "best.pt"
        shutil.copy2(best, dst)
    else:
        return

    eval_model = YOLO(str(out_root / "best.pt"))
    metrics = eval_model.val(
        data=str(dataset_yaml),
        split="test",
        imgsz=int(args.imgsz),
        device=device,
        project=str(runs_dir),
        name="test_eval",
        exist_ok=True,
    )
    report = {}
    rd = getattr(metrics, "results_dict", None)
    if isinstance(rd, dict):
        report = {str(k): float(v) for k, v in rd.items()}
    else:
        for name, obj in (("box", getattr(metrics, "box", None)), ("seg", getattr(metrics, "seg", None))):
            if obj is not None:
                for attr in ("map", "map50", "map75", "mp", "mr"):
                    val = getattr(obj, attr, None)
                    if val is not None:
                        report[f"{name}_{attr}"] = float(val)
    out_json = out_root / "eval_test.json"
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")

def main():
    parser = argparse.ArgumentParser(description="Fine-tune YOLO-seg for pancake segmentation")
    parser.add_argument("--data-in", default=str(SCRIPT_DIR / "seg_data"),
                        help="Folder with annotated images/ + labels/ (YOLO-seg format)")
    parser.add_argument("--out", default=str(SCRIPT_DIR / "output" / "segmentation"),
                        help="Output folder (model + dataset + runs)")
    parser.add_argument("--model", default=CONFIG["model"])
    parser.add_argument("--imgsz", type=int, default=CONFIG["imgsz"])
    parser.add_argument("--epochs", type=int, default=CONFIG["epochs"])
    parser.add_argument("--batch", type=int, default=CONFIG["batch"])
    parser.add_argument("--device", default="auto", help="auto | cpu | cuda | <gpu index>")
    parser.add_argument("--no-aug", action="store_true", help="Disable offline augmentation")
    parser.add_argument("--seed", type=int, default=CONFIG["splits"]["seed"])
    args = parser.parse_args()

    out_root = Path(args.out)
    device = pick_device(args.device)

    data_in = Path(args.data_in)
    images_dir = data_in / "images"
    labels_dir = data_in / "labels"
    CONFIG["splits"]["seed"] = int(args.seed)

    # 1) collect and validate the image/label pairs
    pairs = collect_pairs(images_dir, labels_dir)
    # 2) split by group (so frames of the same video never end up in different splits)
    groups = [p["group"] for p in pairs]
    split_of_group = assign_splits(groups, CONFIG)
    # 3) materialize the dataset on disk
    yolo_root = build_yolo_tree(pairs, split_of_group, out_root)
    dataset_yaml = write_dataset_yaml(yolo_root, CONFIG["class_names"])
    # 4) offline augmentation, train split only (unless disabled)
    if not args.no_aug and CONFIG["augmentation"]["enabled"]:
        offline_augment(yolo_root, int(CONFIG["augmentation"]["per_image"]),
                        int(args.seed), int(CONFIG["augmentation"]["jpeg_quality"]))
    # 5) training + evaluation
    train_and_eval(dataset_yaml, out_root, device, args)

if __name__ == "__main__":
    main()
