import pandas as pd

PATH = "data/labels_template.csv"

df = pd.read_csv(PATH, dtype={"image_id": str},
                 keep_default_na=False)

sleeveless_categories = [
    "vest",
    "sling",
    "vest dress",
    "sling dress"
]

mask = df["df2_class"].isin(sleeveless_categories)

df.loc[mask, "sleeve_length"] = "sleeveless"

df.to_csv(PATH, index=False)

print("Automatically labeled:", mask.sum())
print("\nSleeve label distribution:")
print(df["sleeve_length"].value_counts())
