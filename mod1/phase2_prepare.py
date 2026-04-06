import os
import shutil
import random
from pathlib import Path
from PIL import Image
import numpy as np
from tqdm import tqdm

random.seed(42)

SOURCE_DIR = Path("data/processed/train")
OUTPUT_DIR = Path("data/processed")

TRAIN_RATIO = 0.70
VAL_RATIO   = 0.15
TEST_RATIO  = 0.15

def split_dataset():
    for label in ["normal", "tumor"]:
        all_images = list((SOURCE_DIR / label).glob("*.png"))
        random.shuffle(all_images)

        total = len(all_images)
        train_end = int(total * TRAIN_RATIO)
        val_end   = int(total * (TRAIN_RATIO + VAL_RATIO))

        splits = {
            "train": all_images[:train_end],
            "val":   all_images[train_end:val_end],
            "test":  all_images[val_end:]
        }

        print(f"\n{label.upper()}:")
        for split_name, files in splits.items():
            dest = OUTPUT_DIR / split_name / label
            dest.mkdir(parents=True, exist_ok=True)
            print(f"  {split_name}: {len(files)} images")
            if split_name != "train":
                for f in tqdm(files, desc=f"  Moving to {split_name}"):
                    shutil.move(str(f), dest / f.name)

print("Splitting dataset into train / val / test...")
split_dataset()
print("\nSplit complete!")
