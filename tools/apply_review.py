"""Copy corrections made in data/labels_review.csv back into data/labels_template.csv.

Run from the project root:  python tools/apply_review.py

Only rows the reviewer actually CHANGED are applied (compared with the orig_* columns),
so unreviewed rows and any newer edits in labels_template.csv are left alone.
"""
import pandas as pd

REVIEW = "data/labels_review.csv"
TEMPLATE = "data/labels_template.csv"
COLS = ["df2_class", "sleeve_length", "garment_length"]

read = lambda p: pd.read_csv(p, dtype=str, keep_default_na=False, encoding="utf-8-sig")
review, template = read(REVIEW), read(TEMPLATE)

changed = review[(review[COLS].values != review[["orig_" + c for c in COLS]].values).any(axis=1)]
template = template.set_index("image_id")
for _, row in changed.iterrows():
    for c in COLS:
        template.at[row.image_id, c] = row[c]
template.reset_index().to_csv(TEMPLATE, index=False, encoding="utf-8-sig")

print(f"Reviewed file: {len(review)} rows, {len(changed)} changed -> applied to {TEMPLATE}")
for _, row in changed.iterrows():
    diffs = [f"{c}: {row['orig_' + c]!r} -> {row[c]!r}" for c in COLS if row[c] != row["orig_" + c]]
    print(f"  {row.image_id}: " + "; ".join(diffs))
