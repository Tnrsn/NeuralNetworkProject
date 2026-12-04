import pandas as pd

df = pd.read_csv(
    "data/labels_template.csv",
    keep_default_na=False
)

print(df["sleeve_length"].value_counts())
print("\nExamples:")
print(df.head(15).to_string(index=False))