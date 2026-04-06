import h5py
import numpy as np
from PIL import Image
from pathlib import Path
import tqdm

PCAM_H5  = "data/raw/pcam/pcam/training_split.h5"
LABEL_H5 = "data/raw/pcam/Labels/Labels/camelyonpatch_level_2_split_train_y.h5"
OUTPUT_DIR = Path("data/processed/train")

print("Opening PCam h5 files...")
with h5py.File(PCAM_H5, "r") as images_file, \
     h5py.File(LABEL_H5, "r") as labels_file:

    images = images_file["x"]
    labels = labels_file["y"]

    print(f"Total images found: {len(images)}")

    for i in tqdm.tqdm(range(len(images)), desc="Extracting"):
        img_array = images[i]
        label = int(labels[i].squeeze())
        folder = "tumor" if label == 1 else "normal"
        dest = OUTPUT_DIR / folder
        dest.mkdir(parents=True, exist_ok=True)
        img = Image.fromarray(img_array.astype(np.uint8))
        img.save(dest / f"pcam_{folder}_{i:06d}.png")

print("\nDone! All PCam images extracted.")
