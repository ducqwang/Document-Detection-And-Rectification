"""
Download dataset from Google Drive and organise into data/raw/train|val|test.

The shared folder link is:
    https://drive.google.com/drive/folders/1wV1dtxfY7BT89JnTgSiHK97ePn66y_Sy

Usage:
    python scripts/download_from_drive.py [--split 0.7 0.15 0.15] [--seed 42]

Requires:
    pip install gdown

What this script does:
    1. Downloads all images from the Drive folder into data/raw/all/
    2. Shuffles and splits them into train / val / test
    3. Copies (or moves) them to data/raw/train/, data/raw/val/, data/raw/test/
"""

import argparse
import logging
import os
import random
import shutil
from pathlib import Path

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

DRIVE_FOLDER_ID = "1wV1dtxfY7BT89JnTgSiHK97ePn66y_Sy"
IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tiff"}

ROOT = Path(__file__).parent.parent
DATA_DIR = ROOT / "data"
RAW_ALL = DATA_DIR / "raw" / "all"
RAW_TRAIN = DATA_DIR / "raw" / "train"
RAW_VAL = DATA_DIR / "raw" / "val"
RAW_TEST = DATA_DIR / "raw" / "test"


def download_folder(folder_id: str, dest: Path):
    try:
        import gdown
    except ImportError:
        raise RuntimeError("gdown not installed. Run: pip install gdown")

    dest.mkdir(parents=True, exist_ok=True)
    url = f"https://drive.google.com/drive/folders/{folder_id}"
    logger.info("Downloading from Google Drive folder: %s", url)
    gdown.download_folder(url=url, output=str(dest), quiet=False, use_cookies=False)


def split_dataset(all_dir: Path, train_r: float, val_r: float, test_r: float,
                  seed: int):
    images = sorted(p for p in all_dir.iterdir() if p.suffix.lower() in IMG_EXTS)
    if not images:
        logger.error("No images found in %s", all_dir)
        return

    random.seed(seed)
    random.shuffle(images)

    n = len(images)
    n_train = int(n * train_r)
    n_val = int(n * val_r)
    # remainder goes to test
    splits = {
        RAW_TRAIN: images[:n_train],
        RAW_VAL: images[n_train:n_train + n_val],
        RAW_TEST: images[n_train + n_val:],
    }

    for dest_dir, files in splits.items():
        dest_dir.mkdir(parents=True, exist_ok=True)
        for src in files:
            dst = dest_dir / src.name
            if not dst.exists():
                shutil.copy2(src, dst)
        logger.info("%s: %d images", dest_dir.name, len(files))

    logger.info("Split complete: train=%d  val=%d  test=%d",
                len(splits[RAW_TRAIN]), len(splits[RAW_VAL]), len(splits[RAW_TEST]))


def run(args):
    split = args.split
    assert len(split) == 3 and abs(sum(split) - 1.0) < 1e-6, \
        "--split must be 3 numbers that sum to 1.0"

    # Step 1: download
    if not RAW_ALL.exists() or not any(RAW_ALL.iterdir()):
        download_folder(DRIVE_FOLDER_ID, RAW_ALL)
    else:
        logger.info("data/raw/all/ already populated, skipping download")

    # Step 2: split
    split_dataset(RAW_ALL, split[0], split[1], split[2], seed=args.seed)

    # Print summary
    for split_name, d in [("train", RAW_TRAIN), ("val", RAW_VAL), ("test", RAW_TEST)]:
        n = sum(1 for p in d.iterdir() if p.suffix.lower() in IMG_EXTS) if d.exists() else 0
        print(f"  {split_name:6s}: {n:4d} images  →  {d}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Download & split dataset from Google Drive")
    parser.add_argument(
        "--split", nargs=3, type=float, default=[0.70, 0.15, 0.15],
        metavar=("TRAIN", "VAL", "TEST"),
        help="Train/val/test fractions (must sum to 1.0). Default: 0.70 0.15 0.15",
    )
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed for shuffling. Default: 42")
    run(parser.parse_args())
