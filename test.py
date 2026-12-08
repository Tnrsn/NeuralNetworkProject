import pandas as pd

df = pd.read_csv("outputs/rehearsal/image_categories.csv")

category_map = {
    "short sleeve top": 1,
    "long sleeve top": 2,
    "short sleeve outwear": 3,
    "long sleeve outwear": 4,
    "vest": 5,
    "sling": 6,
    "shorts": 7,
    "trousers": 8,
    "skirt": 9,
    "short sleeve dress": 10,
    "long sleeve dress": 11,
    "vest dress": 12,
    "sling dress": 13
}

df["image_id"] = df.iloc[:, 0].astype(str) + ".jpg"
df["category_id"] = df["df2_class"].map(category_map)

df[["image_id", "category_id"]].to_csv("outputs/rehearsal/categories.csv", index=False)

print(df[["image_id", "category_id"]].head())
print("Total images:", len(df))
print("Missing categories:", df["category_id"].isna().sum())