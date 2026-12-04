
import pandas as pd
from PIL import Image
from pathlib import Path
import math

IMAGE_DIR = Path("data/images")
CSV_PATH = Path("data/annotations.csv")
OUTPUT_DIR = Path("data/cropped")

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(CSV_PATH, dtype={"image_id": str})

cropped_count = 0
failed_count = 0

for _, row in df.iterrows():

    image_id = row["image_id"]
    image_path = IMAGE_DIR / f"{image_id}.jpg"

    try:
        with Image.open(image_path) as img:

            img = img.convert("RGB")
            width, height = img.size

            # Get bounding box coordinates
            x1 = math.floor(row["x1"])
            y1 = math.floor(row["y1"])
            x2 = math.ceil(row["x2"])
            y2 = math.ceil(row["y2"])

            # Keep coordinates inside image boundaries
            x1 = max(0, x1)
            y1 = max(0, y1)
            x2 = min(width, x2)
            y2 = min(height, y2)

            # Crop garment
            cropped = img.crop((x1, y1, x2, y2))

            # Save cropped image
            cropped.save(OUTPUT_DIR / f"{image_id}.jpg")

            cropped_count += 1

    except Exception as e:
        print(f"Failed: {image_id} - {e}")
        failed_count += 1

print("\n=== CROPPING RESULTS ===")
print("Successfully cropped:", cropped_count)
print("Failed:", failed_count)
print("Output directory:", OUTPUT_DIR)
