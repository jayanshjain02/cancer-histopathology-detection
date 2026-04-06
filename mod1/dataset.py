import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
from pathlib import Path

# -------------------------------------------------------
# These are the magic numbers for normalization.
# Think of it like adjusting the brightness and contrast
# of every image so they all look consistent to the model.
# These specific numbers come from ImageNet — the world's
# biggest image dataset — and work great as a starting point.
# -------------------------------------------------------
MEAN = [0.485, 0.456, 0.406]
STD  = [0.229, 0.224, 0.225]

def get_transforms(split="train"):
    if split == "train":
        return transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomVerticalFlip(),
            transforms.ColorJitter(brightness=0.2, contrast=0.2),
            transforms.ToTensor(),
            transforms.Normalize(MEAN, STD)
        ])
    else:
        return transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(MEAN, STD)
        ])

class PathologyDataset(Dataset):
    def __init__(self, data_dir, split="train"):
        self.data_dir  = Path(data_dir) / split
        self.split     = split
        self.transform = get_transforms(split)
        self.classes   = ["normal", "tumor"]

        self.image_paths = []
        self.labels      = []

        for label_idx, label_name in enumerate(self.classes):
            folder = self.data_dir / label_name
            images = list(folder.glob("*.png")) + list(folder.glob("*.jpg"))
            self.image_paths.extend(images)
            self.labels.extend([label_idx] * len(images))

        print(f"[{split}] Loaded {len(self.image_paths)} images "
              f"({self.labels.count(0)} normal, {self.labels.count(1)} tumor)")

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        img   = Image.open(self.image_paths[idx]).convert("RGB")
        label = self.labels[idx]
        img   = self.transform(img)
        return img, label


if __name__ == "__main__":
    print("Testing dataset...\n")

    train_ds = PathologyDataset("data/processed", split="train")
    val_ds   = PathologyDataset("data/processed", split="val")
    test_ds  = PathologyDataset("data/processed", split="test")

    train_loader = DataLoader(train_ds, batch_size=32, shuffle=True,  num_workers=0)
    val_loader   = DataLoader(val_ds,   batch_size=32, shuffle=False, num_workers=0)

    print("\nLoading one batch to verify...")
    images, labels = next(iter(train_loader))
    print(f"Batch image shape : {images.shape}")
    print(f"Batch label shape : {labels.shape}")
    print(f"Label values      : {labels.tolist()[:10]}")
    print(f"Image min/max     : {images.min():.2f} / {images.max():.2f}")
    print("\nPhase 2 complete! Dataset is ready for the model.")
