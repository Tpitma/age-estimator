"""UTKFace dataset loading, train/val/test splitting and image transforms.

UTKFace file names look like:  [age]_[gender]_[race]_[datetime].jpg.chip.jpg
We only use the age label.
"""

import random
from pathlib import Path

from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def parse_age(filename: str):
    """Return the age encoded at the start of a UTKFace file name, or None."""
    try:
        return int(Path(filename).name.split("_")[0])
    except ValueError:
        return None


def list_utkface(root, min_age=1, max_age=100):
    """Find every labelled image under `root`.

    Duplicate file names are dropped: some Kaggle mirrors ship the same
    images in several sub-folders, and duplicates landing in both the train
    and test split would make the test score look better than it really is.
    """
    root = Path(root)
    if not root.exists():
        raise FileNotFoundError(f"Dataset folder not found: {root}")

    seen, items = set(), []
    for path in sorted(root.rglob("*.jpg")):
        if path.name in seen:
            continue
        age = parse_age(path.name)
        if age is None or not (min_age <= age <= max_age):
            continue
        seen.add(path.name)
        items.append((str(path), age))

    if not items:
        raise RuntimeError(f"No UTKFace-style images found under {root}")
    return items


def split_items(items, val_frac=0.1, test_frac=0.1, seed=42):
    """Shuffle with a fixed seed and split into train / val / test lists."""
    items = list(items)
    random.Random(seed).shuffle(items)
    n_test = int(len(items) * test_frac)
    n_val = int(len(items) * val_frac)
    test = items[:n_test]
    val = items[n_test:n_test + n_val]
    train = items[n_test + n_val:]
    return train, val, test


def train_transform(img_size=224):
    return transforms.Compose([
        transforms.RandomResizedCrop(img_size, scale=(0.8, 1.0), ratio=(0.9, 1.1)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(10),
        transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.2, hue=0.02),
        transforms.RandomGrayscale(p=0.05),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])


def eval_transform(img_size=224):
    return transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])


class AgeDataset(Dataset):
    def __init__(self, items, transform):
        self.items = items
        self.transform = transform

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        path, age = self.items[idx]
        img = Image.open(path).convert("RGB")
        return self.transform(img), float(age)
