"""
Validate a Track A submission JSON against DESIGN.md §2, §3, §6.8.

Usage:
  python -m src.validate_submission submission.json --images <test_dir>

Exits non-zero on any error. Lists every problem found.
"""

import argparse
import json
import os
import re
import sys
from pathlib import Path

from src.taxonomy import (
    CATEGORIES, SLEEVE_VALUES, LENGTH_VALUES, HAS_SLEEVE,
)


def validate(json_path, image_dir):
    """Validate a submission JSON. Returns True if valid, False otherwise."""
    errors = []

    # ── Load JSON ────────────────────────────────────────────────────────
    try:
        with open(json_path, encoding="utf-8") as f:
            data = json.load(f)
    except (json.JSONDecodeError, FileNotFoundError) as e:
        print(f"ERROR: Cannot read JSON: {e}")
        return False

    # ── Top-level keys ───────────────────────────────────────────────────
    required_keys = {"group_id", "track", "predictions"}
    missing = required_keys - set(data.keys())
    if missing:
        errors.append(f"Missing top-level keys: {missing}")

    if data.get("track") != "A":
        errors.append(f"track must be 'A', got '{data.get('track')}'")

    group_id = data.get("group_id", "")
    if not re.match(r"^G\d\d$", str(group_id)):
        errors.append(f"group_id must match G\\d\\d, got '{group_id}'")

    predictions = data.get("predictions", [])
    if not isinstance(predictions, list):
        errors.append("predictions must be a list")
        _report(errors)
        return False

    # ── Collect all test images ──────────────────────────────────────────
    image_dir = Path(image_dir)
    test_images = set()
    for f in image_dir.iterdir():
        if f.is_file() and f.suffix.lower() in (".jpg", ".jpeg", ".png"):
            test_images.add(f.name)

    # ── Check each prediction ────────────────────────────────────────────
    seen_images = set()
    allowed_track_a_keys = {"sleeve_length", "garment_length"}

    for i, pred in enumerate(predictions):
        img_id = pred.get("image_id", f"<missing at index {i}>")
        cat_id = pred.get("category_id")
        attrs = pred.get("attributes", {})

        # Duplicate check
        if img_id in seen_images:
            errors.append(f"{img_id}: duplicate prediction")
        seen_images.add(str(img_id))

        # Category range
        if cat_id is None or not (1 <= int(cat_id) <= 13):
            errors.append(f"{img_id}: category_id must be 1-13, got {cat_id}")
            continue
        cat_id = int(cat_id)

        # Attribute keys
        attr_keys = set(attrs.keys())
        extra_keys = attr_keys - allowed_track_a_keys
        if extra_keys:
            errors.append(f"{img_id}: unexpected attribute keys {extra_keys}")

        _, allowed_sleeves, allowed_lengths = CATEGORIES[cat_id]

        # garment_length required for all categories
        if "garment_length" not in attrs:
            errors.append(f"{img_id}: missing garment_length")
        else:
            gl = attrs["garment_length"]
            if gl not in allowed_lengths:
                errors.append(f"{img_id}: garment_length '{gl}' not allowed for cat {cat_id}")

        # sleeve_length rules
        if HAS_SLEEVE[cat_id]:
            if "sleeve_length" not in attrs:
                errors.append(f"{img_id}: missing sleeve_length for cat {cat_id}")
            else:
                sl = attrs["sleeve_length"]
                if sl not in allowed_sleeves:
                    errors.append(f"{img_id}: sleeve_length '{sl}' not allowed for cat {cat_id}")
        else:
            # Categories 7, 8, 9: sleeve_length must be OMITTED
            if "sleeve_length" in attrs:
                errors.append(f"{img_id}: sleeve_length must be omitted for cat {cat_id}")

    # ── Coverage check ───────────────────────────────────────────────────
    seen_as_filenames = set()
    for img_id in seen_images:
        seen_as_filenames.add(str(img_id))
        # Also check without extension for matching
        name_no_ext = Path(str(img_id)).stem
        seen_as_filenames.add(name_no_ext)

    missing_images = test_images - seen_as_filenames
    # Try matching by adding extension
    still_missing = set()
    for m in missing_images:
        stem = Path(m).stem
        if stem not in seen_as_filenames and m not in seen_as_filenames:
            still_missing.add(m)

    if still_missing:
        examples = sorted(still_missing)[:5]
        errors.append(f"{len(still_missing)} test images not in predictions: {examples}")

    extra_images = seen_images - test_images
    # Filter: only flag if the image truly doesn't exist in the dir
    truly_extra = set()
    for img_id in extra_images:
        p = image_dir / str(img_id)
        p2 = image_dir / f"{img_id}.jpg"
        if not p.exists() and not p2.exists():
            truly_extra.add(img_id)

    if truly_extra:
        examples = sorted(truly_extra)[:5]
        errors.append(f"{len(truly_extra)} predictions for images not in test dir: {examples}")

    # ── Report ───────────────────────────────────────────────────────────
    _report(errors)

    if not errors:
        print(f"VALID: {len(predictions)} predictions, "
              f"{len(test_images)} test images, all checks passed.")
    return len(errors) == 0


def _report(errors):
    if errors:
        print(f"\n{len(errors)} validation error(s):")
        for e in errors:
            print(f"  - {e}")


# ── CLI ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Validate Track A submission JSON")
    parser.add_argument("json", help="Path to submission JSON")
    parser.add_argument("--images", required=True, help="Directory with test images")
    args = parser.parse_args()

    ok = validate(args.json, args.images)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
