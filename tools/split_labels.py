"""
Split data/labels_template.csv into two files for parallel labeling.

P1: short sleeve top, long sleeve top, vest, sling
P2: everything else

Usage: python tools/split_labels.py
"""

import pandas as pd
from pathlib import Path

TEMPLATE = Path("data/labels_template.csv")
P1_OUT = Path("data/labels_p1.csv")
P2_OUT = Path("data/labels_p2.csv")

P1_CLASSES = {"short sleeve top", "long sleeve top", "vest", "sling"}

df = pd.read_csv(TEMPLATE, dtype={"image_id": str})

p1 = df[df["df2_class"].isin(P1_CLASSES)]
p2 = df[~df["df2_class"].isin(P1_CLASSES)]

p1.to_csv(P1_OUT, index=False)
p2.to_csv(P2_OUT, index=False)

print(f"P1: {len(p1)} rows -> {P1_OUT}")
for cls in sorted(P1_CLASSES):
    print(f"  {cls}: {(p1['df2_class'] == cls).sum()}")

print(f"P2: {len(p2)} rows -> {P2_OUT}")
for cls in sorted(p2["df2_class"].unique()):
    print(f"  {cls}: {(p2['df2_class'] == cls).sum()}")

print(f"\nTotal: {len(p1) + len(p2)} (should be {len(df)})")
