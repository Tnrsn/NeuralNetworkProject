
import pandas as pd
from pathlib import Path

CSV_PATH = Path("data/annotations.csv")
OUTPUT_PATH = Path("data/labels_template.csv")

df = pd.read_csv(CSV_PATH, dtype={"image_id": str})

# Create new annotation columns
df["sleeve_length"] = ""
df["garment_length"] = ""

# Categories without sleeve-length attributes
no_sleeve_categories = [
    "shorts",
    "trousers",
    "skirt"
]

df.loc[
    df["df2_class"].isin(no_sleeve_categories),
    "sleeve_length"
] = "N/A"

# Save template
df = df[
    ["image_id", "df2_class", "sleeve_length", "garment_length"]
]

df.to_csv(OUTPUT_PATH, index=False)

print("Template created!")
print("Total images:", len(df))
print("Output:", OUTPUT_PATH)
