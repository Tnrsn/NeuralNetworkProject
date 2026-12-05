"""
Merge P1 and P2 label files back into labels_template.csv, then validate.

Checks:
  - Exactly 3178 rows
  - No duplicate image_id
  - Every label is allowed for its category (using src/taxonomy.py)

Usage: python tools/merge_labels.py
"""

import sys
import pandas as pd
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.taxonomy import CATEGORIES, HAS_SLEEVE

P1_PATH = Path("data/labels_p1.csv")
P2_PATH = Path("data/labels_p2.csv")
OUTPUT = Path("data/labels_template.csv")
EXPECTED_ROWS = 3178

CLASS_TO_ID = {name: cat_id for cat_id, (name, _, _) in CATEGORIES.items()}


def validate(df):
    """Run all checks. Returns list of error strings (empty = valid)."""
    errors = []

    # 1. Row count
    if len(df) != EXPECTED_ROWS:
        errors.append(f"Expected {EXPECTED_ROWS} rows, got {len(df)}")

    # 2. No duplicate image_id
    dupes = df[df["image_id"].duplicated(keep=False)]
    if len(dupes) > 0:
        errors.append(f"{len(dupes)} duplicate image_ids: {dupes['image_id'].unique()[:5].tolist()}")

    # 3. Every label is allowed for its category
    unlabeled_count = 0
    invalid_labels = []

    for _, row in df.iterrows():
        image_id = row["image_id"]
        df2_class = row["df2_class"]
        cat_id = CLASS_TO_ID.get(df2_class)

        if cat_id is None:
            errors.append(f"{image_id}: unknown class '{df2_class}'")
            continue

        _, allowed_sleeves, allowed_lengths = CATEGORIES[cat_id]

        # Check garment_length
        gl = row["garment_length"]
        if pd.isna(gl) or gl == "":
            unlabeled_count += 1
        elif gl not in allowed_lengths:
            invalid_labels.append(f"{image_id}: garment_length '{gl}' not allowed for {df2_class}")

        # Check sleeve_length
        sl = row["sleeve_length"]
        if HAS_SLEEVE[cat_id]:
            if not pd.isna(sl) and sl != "" and sl not in allowed_sleeves:
                invalid_labels.append(f"{image_id}: sleeve_length '{sl}' not allowed for {df2_class}")
        else:
            if not pd.isna(sl) and sl not in ("", "N/A"):
                invalid_labels.append(f"{image_id}: sleeve_length should be N/A for {df2_class}, got '{sl}'")

    if unlabeled_count > 0:
        errors.append(f"{unlabeled_count} images still unlabeled (empty garment_length)")

    errors.extend(invalid_labels[:20])
    if len(invalid_labels) > 20:
        errors.append(f"... and {len(invalid_labels) - 20} more invalid labels")

    return errors


def main():
    if not P1_PATH.exists():
        print(f"Missing {P1_PATH}")
        sys.exit(1)
    if not P2_PATH.exists():
        print(f"Missing {P2_PATH}")
        sys.exit(1)

    p1 = pd.read_csv(P1_PATH, dtype={"image_id": str})
    p2 = pd.read_csv(P2_PATH, dtype={"image_id": str})

    print(f"P1: {len(p1)} rows from {P1_PATH}")
    print(f"P2: {len(p2)} rows from {P2_PATH}")

    merged = pd.concat([p1, p2], ignore_index=True)
    print(f"Merged: {len(merged)} rows")

    # Validate before saving
    errors = validate(merged)

    if errors:
        print(f"\n{len(errors)} issue(s) found:")
        for e in errors:
            print(f"  - {e}")
    else:
        print("\nAll checks passed!")

    # Save regardless (so you can inspect and fix)
    merged.to_csv(OUTPUT, index=False)
    print(f"\nSaved to {OUTPUT}")

    # Summary
    labeled = merged[~(merged["garment_length"].isna() | (merged["garment_length"] == ""))]
    print(f"Labeling progress: {len(labeled)}/{len(merged)} ({100*len(labeled)/len(merged):.1f}%)")


if __name__ == "__main__":
    main()
