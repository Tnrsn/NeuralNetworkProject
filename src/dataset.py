"""
Dataset, transforms and train/val split for Track A.

Reads labeled CSVs, validates every row against taxonomy.py,
and returns (image, category_id, sleeve_idx, length_idx) per sample.
"""

import os
from pathlib import Path

import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms

from src.taxonomy import (
    CATEGORIES, SLEEVE_TO_IDX, LENGTH_TO_IDX, HAS_SLEEVE,
)

# Map category name -> category_id
_NAME_TO_ID = {name: cid for cid, (name, _, _) in CATEGORIES.items()}

# ImageNet mean/std — used because the backbone was pretrained on ImageNet
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


# ---------------------------------------------------------------------------
# Data loading and validation
# ---------------------------------------------------------------------------

def load_labels(csv_paths, image_dir):
    """Load one or more label CSVs, merge, drop unlabeled rows, validate.

    Args:
        csv_paths: list of paths to CSV files (labels_p1.csv, labels_p2.csv, etc.)
        image_dir: path to data/cropped/

    Returns:
        DataFrame with columns: image_id, category_id, sleeve_idx, length_idx
    """
    frames = []
    for p in csv_paths:
        # keep_default_na=False so "N/A" stays a string, encoding handles BOM
        df = pd.read_csv(p, dtype=str, keep_default_na=False, encoding="utf-8-sig")
        frames.append(df)
    df = pd.concat(frames, ignore_index=True)

    # Drop rows where garment_length is empty (not labeled yet)
    before = len(df)
    df = df[df["garment_length"].str.strip() != ""].copy()
    skipped = before - len(df)
    if skipped > 0:
        print(f"Skipped {skipped} unlabeled rows ({before} total, {len(df)} usable)")

    # Convert df2_class -> category_id
    df["category_id"] = df["df2_class"].map(_NAME_TO_ID)

    # Validate
    _validate(df, image_dir)

    # Encode labels to indices
    df["sleeve_idx"] = df.apply(_encode_sleeve, axis=1)
    df["length_idx"] = df["garment_length"].map(LENGTH_TO_IDX)

    # Print summary
    _print_summary(df)

    return df[["image_id", "category_id", "sleeve_idx", "length_idx"]].copy()


def _encode_sleeve(row):
    """Encode sleeve_length to index. N/A or empty for no-sleeve categories -> -100."""
    cid = row["category_id"]
    sl = row["sleeve_length"].strip()
    if not HAS_SLEEVE[cid]:
        # Categories 7-9 have no sleeve; -100 tells CrossEntropyLoss to ignore
        return -100
    if sl == "N/A" or sl == "":
        return -100
    return SLEEVE_TO_IDX[sl]


def _validate(df, image_dir):
    """Check every row. Raises ValueError on the first problem found."""
    errors = []

    for _, row in df.iterrows():
        img_id = row["image_id"]
        cls_name = row["df2_class"]
        cid = row["category_id"]

        # Unknown category
        if pd.isna(cid):
            errors.append(f"{img_id}: unknown df2_class '{cls_name}'")
            continue
        cid = int(cid)

        # Image file exists
        img_path = Path(image_dir) / f"{img_id}.jpg"
        if not img_path.exists():
            errors.append(f"{img_id}: image not found at {img_path}")

        _, allowed_sleeves, allowed_lengths = CATEGORIES[cid]

        # Validate garment_length
        gl = row["garment_length"].strip()
        if gl not in allowed_lengths:
            errors.append(f"{img_id}: garment_length '{gl}' not allowed for {cls_name}")

        # Validate sleeve_length
        sl = row["sleeve_length"].strip()
        if HAS_SLEEVE[cid]:
            if sl not in ("", "N/A") and sl not in allowed_sleeves:
                errors.append(f"{img_id}: sleeve_length '{sl}' not allowed for {cls_name}")
        else:
            if sl not in ("", "N/A"):
                errors.append(f"{img_id}: sleeve_length should be empty/N/A for {cls_name}, got '{sl}'")

    if errors:
        msg = f"{len(errors)} validation error(s):\n" + "\n".join(errors[:20])
        raise ValueError(msg)


def _print_summary(df):
    """Print usable counts per category and per label value."""
    print(f"\n--- Dataset summary: {len(df)} labeled images ---")
    print("\nPer category:")
    for cid in sorted(df["category_id"].unique()):
        name = CATEGORIES[int(cid)][0]
        count = (df["category_id"] == cid).sum()
        print(f"  {cid:2d} {name}: {count}")

    print("\nGarment length distribution:")
    print(df["length_idx"].value_counts().sort_index().to_string())

    sleeve_valid = df[df["sleeve_idx"] != -100]
    if len(sleeve_valid) > 0:
        print("\nSleeve length distribution (excl. N/A):")
        print(sleeve_valid["sleeve_idx"].value_counts().sort_index().to_string())


# ---------------------------------------------------------------------------
# Transforms
# ---------------------------------------------------------------------------

def build_transforms(train, image_size=224):
    """Build image transforms.

    Both: resize to image_size x image_size, convert to tensor, ImageNet normalize.
    Train only: horizontal flip, mild color jitter, small rotation.
    No random crops — they could cut off the hem or cuffs, changing the true label.
    """
    if train:
        return transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.05),
            transforms.RandomRotation(degrees=10),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ])
    else:
        return transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ])


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------

class TrackADataset(Dataset):
    """PyTorch Dataset for Track A.

    Each item returns:
        image:       float tensor [3, 224, 224]
        category_id: long tensor (scalar, 1-13)
        sleeve_idx:  long tensor (scalar, 0-4 or -100 if no sleeve)
        length_idx:  long tensor (scalar, 0-8)
    """

    def __init__(self, df, image_dir, transform=None):
        self.df = df.reset_index(drop=True)
        self.image_dir = Path(image_dir)
        self.transform = transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img_path = self.image_dir / f"{row['image_id']}.jpg"
        image = Image.open(img_path).convert("RGB")

        if self.transform:
            image = self.transform(image)

        category_id = torch.tensor(row["category_id"], dtype=torch.long)
        sleeve_idx = torch.tensor(row["sleeve_idx"], dtype=torch.long)
        length_idx = torch.tensor(row["length_idx"], dtype=torch.long)

        return image, category_id, sleeve_idx, length_idx


# ---------------------------------------------------------------------------
# Train/val split
# ---------------------------------------------------------------------------

def make_split(df, val_frac=0.2, seed=42):
    """Split into train/val, stratified by garment_length.

    If a class has fewer than 2 samples, it goes entirely into train
    (can't stratify with only 1 sample).
    """
    from sklearn.model_selection import train_test_split

    # Count samples per length class
    class_counts = df["length_idx"].value_counts()
    rare_classes = class_counts[class_counts < 2].index.tolist()

    if rare_classes:
        # Pull out rare-class rows — they all go to train
        rare_mask = df["length_idx"].isin(rare_classes)
        df_rare = df[rare_mask]
        df_rest = df[~rare_mask]
        print(f"Note: {len(df_rare)} images in rare classes moved to train (too few to stratify)")
    else:
        df_rare = pd.DataFrame(columns=df.columns)
        df_rest = df

    train_rest, val_df = train_test_split(
        df_rest,
        test_size=val_frac,
        random_state=seed,
        stratify=df_rest["length_idx"],
    )

    train_df = pd.concat([train_rest, df_rare], ignore_index=True)

    print(f"Split: {len(train_df)} train, {len(val_df)} val")
    return train_df, val_df


# ---------------------------------------------------------------------------
# DataLoader helper
# ---------------------------------------------------------------------------

def build_dataloaders(csv_paths, image_dir, batch_size=32, val_frac=0.2,
                      seed=42, image_size=224, num_workers=0):
    """End-to-end: load CSVs -> validate -> split -> DataLoaders."""
    df = load_labels(csv_paths, image_dir)
    train_df, val_df = make_split(df, val_frac=val_frac, seed=seed)

    train_ds = TrackADataset(train_df, image_dir, build_transforms(train=True, image_size=image_size))
    val_ds = TrackADataset(val_df, image_dir, build_transforms(train=False, image_size=image_size))

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)

    return train_loader, val_loader
