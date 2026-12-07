"""
Inference: test images + category file -> submission JSON.

Usage:
  python -m src.predict \
      --checkpoint outputs/default/best.pt \
      --config outputs/default/config.yaml \
      --images <test_dir> \
      --categories <category_file> \
      --group G03 \
      --out G03_A_submission.json
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

import torch
from PIL import Image
from tqdm import tqdm
import yaml

from src.dataset import build_transforms
from src.masking import apply_mask
from src.model import TrackAModel
from src.taxonomy import (
    CATEGORIES, SLEEVE_VALUES, LENGTH_VALUES,
    SLEEVE_MASK, LENGTH_MASK, HAS_SLEEVE,
)


# ── Device ───────────────────────────────────────────────────────────────────

def _get_device():
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


# ── Category file parsing ────────────────────────────────────────────────────
# The test-set category format is unknown until release.
# ALL parsing lives in this one function. Edit HERE if the format differs.

def read_categories(path):
    """Parse category file -> {image_id: category_id (int)}.

    Supported formats:
      1. CSV with columns image_id, category_id (integers 1-13)
      2. CSV with columns image_id, category (name string like "short sleeve top")
      3. JSON list of {"image_id": ..., "category_id": ...}
      4. JSON dict {"image_id": category_id, ...}
    """
    import pandas as pd

    path = str(path)
    # Map category name -> id for format 2
    name_to_id = {name: cid for cid, (name, _, _) in CATEGORIES.items()}

    if path.endswith(".json"):
        with open(path, encoding="utf-8") as f:
            data = json.load(f)

        if isinstance(data, list):
            # List of dicts: [{"image_id": ..., "category_id": ...}, ...]
            result = {}
            for item in data:
                img_id = str(item["image_id"])
                if "category_id" in item:
                    result[img_id] = int(item["category_id"])
                elif "category" in item:
                    result[img_id] = name_to_id[item["category"]]
                else:
                    raise ValueError(f"Unknown keys in JSON item: {list(item.keys())}")
            return result

        elif isinstance(data, dict):
            # Dict: {"image_id": category_id, ...}
            if "predictions" in data:
                # Might be a submission-like format
                return {str(p["image_id"]): int(p["category_id"]) for p in data["predictions"]}
            return {str(k): int(v) for k, v in data.items()}

        raise ValueError(f"Unexpected JSON structure: {type(data)}")

    else:
        # CSV
        df = pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8-sig")
        cols = [c.strip().lower() for c in df.columns]
        df.columns = cols

        if "category_id" in cols:
            return {row["image_id"].strip(): int(row["category_id"])
                    for _, row in df.iterrows()}
        elif "category" in cols:
            return {row["image_id"].strip(): name_to_id[row["category"].strip()]
                    for _, row in df.iterrows()}
        else:
            raise ValueError(
                f"CSV must have 'category_id' or 'category' column. "
                f"Found: {list(df.columns)}\n"
                f">>> EDIT read_categories() in src/predict.py to handle this format <<<"
            )


# ── Prediction ───────────────────────────────────────────────────────────────

def predict(checkpoint_path, config_path, image_dir, category_file, group_id):
    """Run inference and return the submission dict."""
    device = _get_device()
    print(f"Device: {device}")

    # Load config and model
    with open(config_path) as f:
        cfg = yaml.safe_load(f)

    model = TrackAModel(
        backbone=cfg["backbone"],
        pretrained=False,  # we load our own weights
        dropout=cfg.get("dropout", 0.2),
    )
    model.load_state_dict(torch.load(checkpoint_path, map_location=device, weights_only=True))
    model.to(device)
    model.eval()

    # Same transforms as validation — no augmentation
    transform = build_transforms(train=False, image_size=cfg.get("image_size", 224))

    # Read categories
    categories = read_categories(category_file)
    print(f"Loaded {len(categories)} image-category pairs")

    # Predict each image
    image_dir = Path(image_dir)
    predictions = []

    with torch.no_grad():
        for img_id, cat_id in tqdm(sorted(categories.items()), desc="Predicting"):
            # Load and preprocess
            img_path = image_dir / img_id
            if not img_path.exists():
                # Try adding .jpg
                img_path = image_dir / f"{img_id}.jpg"
            image = Image.open(img_path).convert("RGB")
            image = transform(image).unsqueeze(0).to(device)  # [1, 3, 224, 224]

            cat_tensor = torch.tensor([cat_id], dtype=torch.long, device=device)

            # Forward pass
            sleeve_logits, length_logits = model(image)

            # Mask and argmax
            masked_sleeve = apply_mask(sleeve_logits, cat_tensor, SLEEVE_MASK)
            masked_length = apply_mask(length_logits, cat_tensor, LENGTH_MASK)

            sleeve_pred = masked_sleeve.argmax(dim=1).item()
            length_pred = masked_length.argmax(dim=1).item()

            # Map indices to strings via taxonomy.py
            length_str = LENGTH_VALUES[length_pred]
            attributes = {"garment_length": length_str}

            # Omit sleeve_length for categories 7, 8, 9
            if HAS_SLEEVE[cat_id]:
                sleeve_str = SLEEVE_VALUES[sleeve_pred]
                attributes["sleeve_length"] = sleeve_str

            predictions.append({
                "image_id": img_id,
                "category_id": cat_id,
                "attributes": attributes,
            })

    submission = {
        "group_id": group_id,
        "track": "A",
        "predictions": predictions,
    }

    return submission


# ── CLI ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Generate Track A submission JSON")
    parser.add_argument("--checkpoint", required=True, help="Path to best.pt")
    parser.add_argument("--config", required=True, help="Path to config.yaml used for training")
    parser.add_argument("--images", required=True, help="Directory with test images")
    parser.add_argument("--categories", required=True, help="Category file (CSV or JSON)")
    parser.add_argument("--group", required=True, help="Group ID, e.g. G03")
    parser.add_argument("--out", required=True, help="Output JSON path")
    args = parser.parse_args()

    start = time.time()

    submission = predict(
        args.checkpoint, args.config,
        args.images, args.categories, args.group,
    )

    # Write JSON with UTF-8 so ¾ is not escaped
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(submission, f, indent=2, ensure_ascii=False)

    elapsed = time.time() - start
    print(f"\nWrote {len(submission['predictions'])} predictions to {args.out}")
    print(f"Time: {elapsed:.1f}s")

    # Auto-validate
    print("\n── Running validator ──")
    from src.validate_submission import validate
    ok = validate(args.out, args.images)
    if ok:
        print("\n>>> SUCCESS — submission is valid <<<")
    else:
        print("\n>>> FAILED — fix errors above before submitting <<<")
        sys.exit(1)


if __name__ == "__main__":
    main()
