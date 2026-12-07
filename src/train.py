
"""
Training entry point for Track A.

Two-stage training:
  Stage A: backbone frozen, train only the two heads.
  Stage B: everything unfrozen, lower learning rate for backbone.

Usage:
  python -m src.train --config configs/default.yaml
  python -m src.train --config configs/default.yaml --overfit 32
"""

import argparse
import csv
import os
import random
from pathlib import Path

import numpy as np
import torch
import yaml
from sklearn.metrics import f1_score
from tqdm import tqdm

from src.dataset import build_dataloaders, load_labels, TrackADataset, build_transforms
from src.losses import track_a_loss
from src.masking import apply_mask
from src.model import TrackAModel, set_backbone_trainable
from src.taxonomy import LENGTH_VALUES, SLEEVE_MASK, LENGTH_MASK


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _get_device():
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def _set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _calculate_length_weights(train_loader, device):
    """Calculate inverse-frequency garment-length weights from training data."""

    dataset = train_loader.dataset

    if not hasattr(dataset, "df") or "length_idx" not in dataset.df.columns:
        raise AttributeError(
            "TrackADataset must expose its dataframe as dataset.df "
            "with a 'length_idx' column to calculate class weights."
        )

    targets = torch.tensor(np.asarray(dataset.df["length_idx"].tolist(), dtype=np.int64), dtype=torch.long)

    counts = torch.bincount(targets, minlength=len(LENGTH_VALUES)).float()
    total = counts.sum()
    num_classes = len(LENGTH_VALUES)

    weights = torch.zeros(num_classes, dtype=torch.float32)
    present = counts > 0
    weights[present] = total / (num_classes * counts[present])

    weights = weights.to(device)

    print("\nGarment-length class distribution:")
    for i, name in enumerate(LENGTH_VALUES):
        print(f"  {name:12s}: {int(counts[i])}")

    print("Length weights:", weights.detach().cpu().numpy().round(4))

    return weights


def _accuracy(preds, targets, ignore=-100):
    """Accuracy, ignoring samples with target == ignore."""

    mask = targets != ignore

    if mask.sum() == 0:
        return 0.0

    return (preds[mask] == targets[mask]).float().mean().item()


def _macro_f1(preds, targets, ignore=-100):
    """Macro F1, ignoring samples with target == ignore."""

    mask = targets != ignore

    if mask.sum() == 0:
        return 0.0

    p = preds[mask].cpu().numpy()
    t = targets[mask].cpu().numpy()

    return f1_score(t, p, average="macro", zero_division=0)


# ---------------------------------------------------------------------------
# One epoch
# ---------------------------------------------------------------------------

def _run_epoch(model, loader, optimizer, device, length_weights, train=True, label_smoothing=0.0):
    """Run one epoch (train or validation). Returns metrics."""

    if train:
        model.train()

        # Keep frozen backbone BatchNorm layers from updating their statistics.
        if not any(p.requires_grad for p in model.backbone.parameters()):
            model.backbone.eval()
    else:
        model.eval()

    total_loss = 0.0
    total_sleeve_loss = 0.0
    total_length_loss = 0.0
    n_batches = 0

    all_sleeve_preds = []
    all_sleeve_targets = []
    all_length_preds = []
    all_length_targets = []

    ctx = torch.no_grad() if not train else _nullcontext()

    with ctx:
        for images, cat_ids, sleeve_idx, length_idx in tqdm(loader, leave=False):
            images = images.to(device)
            cat_ids = cat_ids.to(device)
            sleeve_idx = sleeve_idx.to(device)
            length_idx = length_idx.to(device)

            sleeve_logits, length_logits = model(images)

            loss, s_loss, l_loss = track_a_loss(
                sleeve_logits, length_logits,
                sleeve_idx, length_idx, cat_ids,
                length_weights=length_weights,
                label_smoothing=label_smoothing,
            )

            if train:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

            total_loss += loss.item()
            total_sleeve_loss += s_loss.item()
            total_length_loss += l_loss.item()
            n_batches += 1

            # Apply category masks before calculating predictions.
            masked_sleeve = apply_mask(sleeve_logits, cat_ids, SLEEVE_MASK)
            masked_length = apply_mask(length_logits, cat_ids, LENGTH_MASK)

            all_sleeve_preds.append(masked_sleeve.argmax(dim=1))
            all_sleeve_targets.append(sleeve_idx)
            all_length_preds.append(masked_length.argmax(dim=1))
            all_length_targets.append(length_idx)

    if n_batches == 0:
        raise ValueError("The data loader is empty.")

    all_sleeve_preds = torch.cat(all_sleeve_preds)
    all_sleeve_targets = torch.cat(all_sleeve_targets)
    all_length_preds = torch.cat(all_length_preds)
    all_length_targets = torch.cat(all_length_targets)

    return {
        "loss": total_loss / n_batches,
        "sleeve_loss": total_sleeve_loss / n_batches,
        "length_loss": total_length_loss / n_batches,
        "sleeve_acc": _accuracy(all_sleeve_preds, all_sleeve_targets),
        "length_acc": _accuracy(all_length_preds, all_length_targets),
        "sleeve_f1": _macro_f1(all_sleeve_preds, all_sleeve_targets),
        "length_f1": _macro_f1(all_length_preds, all_length_targets),
    }


class _nullcontext:
    """Minimal no-op context manager."""

    def __enter__(self):
        return self

    def __exit__(self, *args):
        pass


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

def train(cfg, csv_path, image_dir, run_dir, overfit_n=None):
    """Full training run: Stage A (frozen) then Stage B (unfrozen)."""

    device = _get_device()
    print(f"Device: {device}")

    _set_seed(cfg["seed"])

    if cfg.get("label_smoothing", 0.0) != 0.0:
        raise ValueError(
            "Set label_smoothing to 0.0 in the config. "
            "The current category-masked loss does not support label smoothing."
        )

    # -----------------------------------------------------------------------
    # Data
    # -----------------------------------------------------------------------

    if overfit_n:
        df = load_labels(csv_path, image_dir)
        df = df.head(overfit_n)

        print(f"\n=== OVERFIT MODE: {len(df)} images, no val split ===\n")

        train_ds = TrackADataset(
            df, image_dir,
            build_transforms(train=True, image_size=cfg["image_size"]),
        )

        from torch.utils.data import DataLoader

        train_loader = DataLoader(
            train_ds,
            batch_size=min(cfg["batch_size"], len(train_ds)),
            shuffle=True,
            num_workers=0,
        )

        val_loader = None

    else:
        train_loader, val_loader = build_dataloaders(
            csv_path,
            image_dir,
            batch_size=cfg["batch_size"],
            val_frac=cfg["val_frac"],
            seed=cfg["seed"],
            image_size=cfg["image_size"],
        )

    # Calculate weights from training data only.
    length_weights = _calculate_length_weights(train_loader, device)

    # -----------------------------------------------------------------------
    # Model
    # -----------------------------------------------------------------------

    model = TrackAModel(
        backbone=cfg["backbone"],
        pretrained=True,
        dropout=cfg["dropout"],
    ).to(device)

    # -----------------------------------------------------------------------
    # Output directory
    # -----------------------------------------------------------------------

    os.makedirs(run_dir, exist_ok=True)

    with open(os.path.join(run_dir, "config.yaml"), "w") as f:
        yaml.dump(cfg, f, default_flow_style=False)

    # -----------------------------------------------------------------------
    # CSV logging
    # -----------------------------------------------------------------------

    log_path = os.path.join(run_dir, "log.csv")

    log_fields = [
        "epoch", "stage",
        "train_loss", "train_sleeve_loss", "train_length_loss",
        "val_loss", "val_sleeve_loss", "val_length_loss",
        "val_sleeve_acc", "val_length_acc",
        "val_sleeve_f1", "val_length_f1",
    ]

    log_file = open(log_path, "w", newline="")
    log_writer = csv.DictWriter(log_file, fieldnames=log_fields)
    log_writer.writeheader()

    best_length_f1 = -1.0

    # -----------------------------------------------------------------------
    # Stage A: Frozen backbone
    # -----------------------------------------------------------------------

    if not overfit_n:
        print("\n── Stage A: backbone frozen, training heads only ──")

        set_backbone_trainable(model, False)

        optimizer_a = torch.optim.AdamW(
            filter(lambda p: p.requires_grad, model.parameters()),
            lr=cfg["lr_heads"],
            weight_decay=cfg["weight_decay"],
        )

        for epoch in range(1, cfg["epochs_frozen"] + 1):
            train_m = _run_epoch(
                model, train_loader, optimizer_a, device, length_weights,
                train=True,
                label_smoothing=0.0,
            )

            val_m = _run_epoch(
                model, val_loader, None, device, length_weights,
                train=False,
                label_smoothing=0.0,
            )

            row = {
                "epoch": epoch,
                "stage": "A",
                "train_loss": f"{train_m['loss']:.4f}",
                "train_sleeve_loss": f"{train_m['sleeve_loss']:.4f}",
                "train_length_loss": f"{train_m['length_loss']:.4f}",
                "val_loss": f"{val_m['loss']:.4f}",
                "val_sleeve_loss": f"{val_m['sleeve_loss']:.4f}",
                "val_length_loss": f"{val_m['length_loss']:.4f}",
                "val_sleeve_acc": f"{val_m['sleeve_acc']:.4f}",
                "val_length_acc": f"{val_m['length_acc']:.4f}",
                "val_sleeve_f1": f"{val_m['sleeve_f1']:.4f}",
                "val_length_f1": f"{val_m['length_f1']:.4f}",
            }

            log_writer.writerow(row)
            log_file.flush()

            print(
                f"  Epoch {epoch}/{cfg['epochs_frozen']}  "
                f"train_loss={train_m['loss']:.4f}  "
                f"val_loss={val_m['loss']:.4f}  "
                f"val_length_f1={val_m['length_f1']:.4f}"
            )

            if val_m["length_f1"] > best_length_f1:
                best_length_f1 = val_m["length_f1"]
                torch.save(model.state_dict(), os.path.join(run_dir, "best.pt"))
                print(f"    -> New best (length F1 = {best_length_f1:.4f})")

    # -----------------------------------------------------------------------
    # Stage B: Unfreeze backbone
    # -----------------------------------------------------------------------

    if overfit_n:
        print("── Overfit mode: backbone unfrozen, training everything ──")

        set_backbone_trainable(model, True)
        n_epochs = 50

        optimizer_b = torch.optim.AdamW(
            model.parameters(),
            lr=cfg["lr_heads"],
            weight_decay=cfg["weight_decay"],
        )

    else:
        print("\n── Stage B: backbone unfrozen, fine-tuning everything ──")

        set_backbone_trainable(model, True)
        n_epochs = cfg["epochs_finetune"]

        optimizer_b = torch.optim.AdamW(
            [
                {"params": model.backbone.parameters(), "lr": cfg["lr_backbone"]},
                {"params": model.sleeve_head.parameters(), "lr": cfg["lr_heads"]},
                {"params": model.length_head.parameters(), "lr": cfg["lr_heads"]},
                {"params": model.drop.parameters(), "lr": cfg["lr_heads"]},
            ],
            weight_decay=cfg["weight_decay"],
        )

    for epoch in range(1, n_epochs + 1):
        train_m = _run_epoch(
            model, train_loader, optimizer_b, device, length_weights,
            train=True,
            label_smoothing=0.0,
        )

        if overfit_n:
            print(
                f"  Step {epoch}/{n_epochs}  "
                f"loss={train_m['loss']:.4f}  "
                f"sleeve_acc={train_m['sleeve_acc']:.4f}  "
                f"length_acc={train_m['length_acc']:.4f}"
            )

            if train_m["sleeve_acc"] >= 0.95 and train_m["length_acc"] >= 0.95:
                print("  -> Near-perfect train accuracy, overfit test passed!")
                break

        else:
            val_m = _run_epoch(
                model, val_loader, None, device, length_weights,
                train=False,
                label_smoothing=0.0,
            )

            stage_epoch = cfg["epochs_frozen"] + epoch

            row = {
                "epoch": stage_epoch,
                "stage": "B",
                "train_loss": f"{train_m['loss']:.4f}",
                "train_sleeve_loss": f"{train_m['sleeve_loss']:.4f}",
                "train_length_loss": f"{train_m['length_loss']:.4f}",
                "val_loss": f"{val_m['loss']:.4f}",
                "val_sleeve_loss": f"{val_m['sleeve_loss']:.4f}",
                "val_length_loss": f"{val_m['length_loss']:.4f}",
                "val_sleeve_acc": f"{val_m['sleeve_acc']:.4f}",
                "val_length_acc": f"{val_m['length_acc']:.4f}",
                "val_sleeve_f1": f"{val_m['sleeve_f1']:.4f}",
                "val_length_f1": f"{val_m['length_f1']:.4f}",
            }

            log_writer.writerow(row)
            log_file.flush()

            print(
                f"  Epoch {epoch}/{n_epochs}  "
                f"train_loss={train_m['loss']:.4f}  "
                f"val_loss={val_m['loss']:.4f}  "
                f"val_length_f1={val_m['length_f1']:.4f}"
            )

            if val_m["length_f1"] > best_length_f1:
                best_length_f1 = val_m["length_f1"]
                torch.save(model.state_dict(), os.path.join(run_dir, "best.pt"))
                print(f"    -> New best (length F1 = {best_length_f1:.4f})")

    log_file.close()

    # -----------------------------------------------------------------------
    # Final summary
    # -----------------------------------------------------------------------

    if overfit_n:
        print(
            f"\nOverfit test done. Final: "
            f"sleeve_acc={train_m['sleeve_acc']:.4f}, "
            f"length_acc={train_m['length_acc']:.4f}"
        )

    else:
        print(f"\nTraining done. Best val length F1: {best_length_f1:.4f}")
        print(f"Checkpoint: {os.path.join(run_dir, 'best.pt')}")
        print(f"Log: {log_path}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Train Track A model")

    parser.add_argument("--config", required=True, help="Path to YAML config")
    parser.add_argument("--overfit", type=int, default=None, help="Overfit on N images (pipeline sanity check)")
    parser.add_argument("--run-name", default="default", help="Name for the output directory")

    args = parser.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    project_root = Path(__file__).resolve().parent.parent
    image_dir = project_root / "data" / "cropped"
    csv_path = project_root / "data" / "labels_template.csv"

    run_name = "overfit_test" if args.overfit else args.run_name
    run_dir = project_root / "outputs" / run_name

    train(cfg, csv_path, image_dir, run_dir, overfit_n=args.overfit)


if __name__ == "__main__":
    main()
