
import argparse
import os
from pathlib import Path

import numpy as np
import torch
import yaml
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import confusion_matrix

from dataset import build_dataloaders
from masking import apply_mask
from model import TrackAModel
from taxonomy import LENGTH_VALUES, LENGTH_MASK


def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def plot_confusion_matrix(preds, targets, run_dir):
    mask = targets != -100
    preds = preds[mask]
    targets = targets[mask]

    cm = confusion_matrix(targets, preds, labels=range(len(LENGTH_VALUES)), normalize="true")

    plt.figure(figsize=(12, 9))

    sns.heatmap(cm, annot=True, fmt=".2f", cmap="Blues", xticklabels=LENGTH_VALUES, yticklabels=LENGTH_VALUES, vmin=0, vmax=1)

    plt.title("Garment-Length Confusion Matrix (Validation, Row-Normalized)")
    plt.xlabel("Predicted Garment Length")
    plt.ylabel("Actual Garment Length")

    plt.xticks(rotation=45, ha="right")
    plt.yticks(rotation=0)

    plt.tight_layout()

    path = os.path.join(run_dir, "garment_length_confusion_matrix.png")
    plt.savefig(path, dpi=300, bbox_inches="tight")
    plt.close()

    print(f"\nConfusion matrix saved to:\n{path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--run-name", default="default")
    args = parser.parse_args()

    project_root = Path(__file__).resolve().parent.parent
    run_dir = project_root / "outputs" / args.run_name

    config_path = project_root / args.config
    checkpoint_path = run_dir / "best.pt"

    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    with open(config_path) as f:
        cfg = yaml.safe_load(f)

    device = get_device()
    print(f"Device: {device}")

    # Rebuild the same train/validation split.
    _, val_loader = build_dataloaders(
        project_root / "data" / "labels_template.csv",
        project_root / "data" / "cropped",
        batch_size=cfg["batch_size"],
        val_frac=cfg["val_frac"],
        seed=cfg["seed"],
        image_size=cfg["image_size"],
    )

    # Load existing trained model.
    model = TrackAModel(
        backbone=cfg["backbone"],
        pretrained=False,
        dropout=cfg["dropout"],
    ).to(device)

    state_dict = torch.load(checkpoint_path, map_location=device, weights_only=True)
    model.load_state_dict(state_dict)
    model.eval()

    all_preds = []
    all_targets = []

    print("\nEvaluating validation dataset...")

    with torch.no_grad():
        for images, cat_ids, sleeve_idx, length_idx in val_loader:
            images = images.to(device)
            cat_ids = cat_ids.to(device)

            _, length_logits = model(images)

            masked_length = apply_mask(length_logits, cat_ids, LENGTH_MASK)
            preds = masked_length.argmax(dim=1)

            all_preds.append(preds.cpu())
            all_targets.append(length_idx.cpu())

    all_preds = torch.cat(all_preds).numpy()
    all_targets = torch.cat(all_targets).numpy()

    valid = all_targets != -100

    accuracy = np.mean(all_preds[valid] == all_targets[valid])

    print(f"Validation samples: {len(all_targets)}")
    print(f"Valid garment-length samples: {valid.sum()}")
    print(f"Garment-length accuracy: {accuracy:.4f}")

    plot_confusion_matrix(all_preds, all_targets, run_dir)


if __name__ == "__main__":
    main()
