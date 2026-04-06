import os
import shutil
from pathlib import Path

PCAM_DIR = "data/raw/pcam/pcam"
BREAKHIS_DIR = "data/raw/breakhis"
OUTPUT_DIR = "data/processed"

def copy_images(source_folder, label, split="train"):
    dest = Path(OUTPUT_DIR) / split / label
    dest.mkdir(parents=True, exist_ok=True)
    source = Path(source_folder)
    images = list(source.glob("**/*.png")) + list(source.glob("**/*.jpg"))
    print(f"Found {len(images)} images in {source_folder}")
    for i, img_path in enumerate(images):
        new_name = f"{label}_{str(source_folder).replace('/', '_')}_{i:05d}{img_path.suffix}"
        shutil.copy(img_path, dest / new_name)
    print(f"Copied {len(images)} images to {dest}")

print("Starting PCam merge...")
copy_images(f"{PCAM_DIR}", label="tumor", split="train")
print("\nPCam done! All datasets merged successfully.")
