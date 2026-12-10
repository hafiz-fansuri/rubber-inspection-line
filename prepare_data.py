"""Step 1: turn a detection dataset into small, labelled pictures for a classifier.

Detection datasets draw boxes around each item/fault. Our model answers "which class
is this whole picture?", so we cut pictures out and sort them into class folders:

    data/crops/train/<class>/....jpg   data/crops/val/...   data/crops/test/...

Two ways to cut:
  * Crop mode (default, e.g. Roboflow O-rings): every box becomes one picture.
  * Tile mode (--tile 160, e.g. IRuDD): each photo is cut into a grid of tiles, like a
    camera inspecting one patch of surface at a time. A tile is "defect" if it holds at
    least half of a defect box, "good" if no box touches it, and skipped otherwise.
    Blank tiles (mostly white background or one flat colour) are dropped from both classes.
    Per photo we keep as many good tiles as defect tiles, so the classes stay balanced.

Supported inputs (--raw):
  * YOLO, split:  [data.yaml] + {train,valid,test}/images + .../labels
  * YOLO, flat:   images/ + labels/              (IRuDD; we make the split ourselves)
  * Folders:      {train,valid,test}/<class name>/*.jpg   (crop mode only)

Usage:  python prepare_data.py
        python prepare_data.py --raw data/raw/IRuDD --tile 160 --max-images 2000
"""
import argparse
import random
import shutil
from collections import Counter
from pathlib import Path

import yaml
from PIL import Image, ImageStat

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp"}
SPLITS = {"train": "train", "valid": "val", "val": "val", "test": "test"}
PAD = 0.10  # crop mode: keep 10% extra border around each box so the edge of the part is visible


def yolo_images(raw: Path, max_images: int):
    """Yield (split, source name, PIL image, boxes) with boxes as (class, x0, y0, x1, y1) in pixels."""
    if (raw / "images").is_dir():
        dirs = [("all", raw)]
    else:
        dirs = [(SPLITS[d.name], d) for d in raw.iterdir() if d.name in SPLITS and (d / "images").is_dir()]
    pairs = [(split, img, d / "labels" / (img.stem + ".txt"))
             for split, d in dirs for img in sorted((d / "images").iterdir())
             if img.suffix.lower() in IMG_EXT]
    pairs = [p for p in pairs if p[2].exists()]
    if max_images and len(pairs) > max_images:
        pairs = random.Random(42).sample(pairs, max_images)
    for split, img_path, label_path in pairs:
        img = Image.open(img_path).convert("RGB")
        w, h = img.size
        boxes = []
        for line in label_path.read_text().splitlines():
            parts = line.split()
            if len(parts) < 5:
                continue
            coords = list(map(float, parts[1:]))
            if len(coords) == 4:  # box: centre x, centre y, width, height (0..1)
                cx, cy, bw, bh = coords
                xs, ys = (cx - bw / 2, cx + bw / 2), (cy - bh / 2, cy + bh / 2)
            else:  # polygon: x1 y1 x2 y2 ... -> take its bounding box
                xs, ys = coords[0::2], coords[1::2]
            boxes.append((int(parts[0]), min(xs) * w, min(ys) * h, max(xs) * w, max(ys) * h))
        yield split, img_path.stem, img, boxes


def yolo_crops(raw: Path, max_images: int):
    """Crop mode: every labelled box becomes one picture of its class."""
    names = yaml.safe_load((raw / "data.yaml").read_text())["names"]
    if isinstance(names, dict):  # newer exports use {0: 'name', ...}
        names = [names[k] for k in sorted(names)]
    for split, src, img, boxes in yolo_images(raw, max_images):
        w, h = img.size
        for cls, x0, y0, x1, y1 in boxes:
            px, py = (x1 - x0) * PAD, (y1 - y0) * PAD
            box = (max(0, x0 - px), max(0, y0 - py), min(w, x1 + px), min(h, y1 + py))
            if box[2] - box[0] >= 8 and box[3] - box[1] >= 8:  # smaller is too small to be useful
                yield split, names[cls], img.crop(box), src


def tile_label(tile_box, boxes):
    """'defect' if a box is >= half inside the tile, 'good' if no box touches it, else None (unclear)."""
    tx0, ty0, tx1, ty1 = tile_box
    best = touched = 0.0
    for _, x0, y0, x1, y1 in boxes:
        inter = max(0, min(x1, tx1) - max(x0, tx0)) * max(0, min(y1, ty1) - max(y0, ty0))
        area = max((x1 - x0) * (y1 - y0), 1e-9)
        touched = max(touched, inter)
        best = max(best, inter / area)
    return "defect" if best >= 0.5 else "good" if touched == 0 else None


def is_blank(tile_img):
    """True if the tile is mostly background (>50% near-white pixels) or one flat colour (std < 5)."""
    g = tile_img.convert("L")
    hist = g.histogram()
    return sum(hist[231:]) > 0.5 * sum(hist) or ImageStat.Stat(g).stddev[0] < 5


def yolo_tiles(raw: Path, tile: int, max_images: int):
    """Tile mode: grid tiles labelled defect/good, balanced per photo."""
    for split, src, img, boxes in yolo_images(raw, max_images):
        w, h = img.size
        found = {"defect": [], "good": []}
        for y in range(0, h - tile + 1, tile):
            for x in range(0, w - tile + 1, tile):
                label = tile_label((x, y, x + tile, y + tile), boxes)
                crop = img.crop((x, y, x + tile, y + tile))
                # Both classes: otherwise "white background = good" becomes a shortcut the model learns.
                if label and not is_blank(crop):
                    found[label].append(crop)
        rng = random.Random(src)
        found["good"] = rng.sample(found["good"], min(len(found["good"]), len(found["defect"])))
        for label, crops in found.items():
            for crop in crops:
                yield split, label, crop, src


def folder_images(raw: Path):
    """Yield items from a dataset that is already one picture per item."""
    for split_dir in raw.iterdir():
        split = SPLITS.get(split_dir.name)
        if not split or not split_dir.is_dir():
            continue
        for cls_dir in split_dir.iterdir():
            if cls_dir.is_dir():
                for p in cls_dir.iterdir():
                    if p.suffix.lower() in IMG_EXT:
                        yield split, cls_dir.name, Image.open(p).convert("RGB"), p.stem


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default="data/raw")
    ap.add_argument("--out", default="data/crops")
    ap.add_argument("--tile", type=int, default=0, help="tile size in px (0 = crop each box instead)")
    ap.add_argument("--max-images", type=int, default=0, help="use a random subset of N photos (0 = all)")
    args = ap.parse_args()
    raw, out = Path(args.raw), Path(args.out)

    if args.tile:
        print(f"Tile mode: {args.tile}px tiles...")
        items = yolo_tiles(raw, args.tile, args.max_images)
    elif (raw / "data.yaml").exists():
        print("Found YOLO-format dataset, cropping boxes...")
        items = yolo_crops(raw, args.max_images)
    else:
        print("No data.yaml, reading class folders...")
        items = folder_images(raw)

    # If the download has no train/valid/test folders, make our own 70/15/15 split by
    # source photo, so pieces of one photo never land in both train and test.
    has_splits = {SPLITS[d.name] for d in raw.iterdir() if d.is_dir() and d.name in SPLITS} == {"train", "val", "test"}
    if not has_splits:
        print("No train/valid/test folders - making a 70/15/15 split by photo.")

    def pick_split(split, src):
        if has_splits:
            return split
        r = random.Random(src).random()
        return "train" if r < 0.7 else "val" if r < 0.85 else "test"

    if out.exists():
        shutil.rmtree(out)
    counts = Counter()
    for i, (split, cls, im, src) in enumerate(items):  # saved one by one: tile mode makes too many to hold in memory
        split = pick_split(split, src)
        d = out / split / cls
        d.mkdir(parents=True, exist_ok=True)
        im.save(d / f"{src}_{i}.jpg", quality=95)
        counts[(split, cls)] += 1
    if not counts:
        raise SystemExit(f"No labelled images found in {raw}. Did you unzip the download there?")

    classes = sorted({c for _, c in counts})
    print(f"\n{'class':<20}" + "".join(f"{s:>8}" for s in ("train", "val", "test")))
    for c in classes:
        print(f"{c:<20}" + "".join(f"{counts[(s, c)]:>8}" for s in ("train", "val", "test")))
    print(f"\nTotal {sum(counts.values())} images -> {out}")

    # Contact sheet: 8 random samples per class, so a person can eyeball the quality.
    rng, thumb = random.Random(0), 128
    sheet = Image.new("RGB", (thumb * 8, thumb * len(classes)), "white")
    for row, c in enumerate(classes):
        files = list((out / "train" / c).glob("*.jpg")) or list(out.glob(f"*/{c}/*.jpg"))
        for col, f in enumerate(rng.sample(files, min(8, len(files)))):
            sheet.paste(Image.open(f).resize((thumb, thumb)), (col * thumb, row * thumb))
    sheet.save(out / "samples.jpg")
    print(f"Sample sheet (one row per class, order {classes}) -> {out / 'samples.jpg'}")


if __name__ == "__main__":
    main()
