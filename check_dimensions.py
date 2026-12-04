
import pandas as pd
from PIL import Image
from pathlib import Path

IMAGE_DIR = Path("data/images")
CSV_PATH = Path("data/annotations.csv")

df = pd.read_csv(CSV_PATH)

invalid_boxes = []
dimensions = set()

for _, row in df.iterrows():
    image_path = IMAGE_DIR / f"{row['image_id']}.jpg"

    with Image.open(image_path) as img:
        width, height = img.size

    dimensions.add((width, height))

    x1, y1 = row["x1"], row["y1"]
    x2, y2 = row["x2"], row["y2"]

    if (
        x1 < 0 or y1 < 0 or
        x2 > width or y2 > height or
        x1 >= x2 or y1 >= y2
    ):
        invalid_boxes.append(row["image_id"])

print("Unique image dimensions:", dimensions)
print("Total invalid bounding boxes:", len(invalid_boxes))

if invalid_boxes:
    print("Examples:", invalid_boxes[:10])
else:
    print("All bounding boxes are valid!")
