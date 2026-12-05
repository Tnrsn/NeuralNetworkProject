
from pathlib import Path
import csv
from collections import Counter

# Change these paths to match your folders
IMAGE_DIR = Path("data/images")
CSV_PATH = Path("data/annotations.csv")

# 1. Check CSV
print("=== CSV INFORMATION ===")

with open(CSV_PATH, "r", encoding="utf-8") as file:
    for i, line in enumerate(file):
        if i == 5:
            break
        print(line.strip())

# 2. Inspect images
print("\n=== IMAGE INFORMATION ===")

images = [
    f for f in IMAGE_DIR.iterdir()
    if f.is_file()
]

print("Total images:", len(images))

extensions = Counter(
    image.suffix.lower() for image in images
)

print("Image extensions:", extensions)

print("\nFirst 10 image filenames:")
for image in images[:10]:
    print(image.name)

# 3. Check image IDs against CSV
print("\n=== MATCHING INFORMATION ===")

with open(CSV_PATH, "r", encoding="utf-8") as file:
    reader = csv.DictReader(file)
    rows = list(reader)

print("CSV rows:", len(rows))
print("CSV columns:", reader.fieldnames)

image_names = {image.stem for image in images}

matched = sum(
    str(row["image_id"]) in image_names
    for row in rows
)

print("Matching images:", matched)
print("Missing images:", len(rows) - matched)
