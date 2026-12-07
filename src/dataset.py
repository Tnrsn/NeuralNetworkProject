
import os
import pandas as pd
import torch
from torch.utils.data import Dataset
from PIL import Image
from torchvision import transforms

from taxonomy import (
    CATEGORIES,
    SLEEVE_TO_IDX,
    LENGTH_TO_IDX,
    HAS_SLEEVE
)


# Convert category names into category IDs
CATEGORY_TO_ID = {
    name: category_id
    for category_id, (name, _, _) in CATEGORIES.items()
}


class ClothingDataset(Dataset):

    def __init__(self, csv_file, image_dir, transform=None):
        self.data = pd.read_csv(csv_file, keep_default_na=False, dtype={"image_id": str})
        self.image_dir = image_dir
        self.transform = transform

        required_columns = [
            "image_id",
            "df2_class",
            "sleeve_length",
            "garment_length"
        ]

        for column in required_columns:
            if column not in self.data.columns:
                raise ValueError(f"Missing CSV column: {column}")

        # Convert labels into numerical IDs
        self.category_ids = []
        self.sleeve_labels = []
        self.length_labels = []

        for _, row in self.data.iterrows():
            category_id = CATEGORY_TO_ID[row["df2_class"]]
            self.category_ids.append(category_id)

            sleeve = row["sleeve_length"]
            if HAS_SLEEVE[category_id]:
                self.sleeve_labels.append(SLEEVE_TO_IDX[sleeve])
            else:
                self.sleeve_labels.append(-100)

            length = row["garment_length"]
            self.length_labels.append(LENGTH_TO_IDX[length])

    def __len__(self):
        return len(self.data)

    def __getitem__(self, index):
        row = self.data.iloc[index]
        image_id = row["image_id"]

        if not image_id.lower().endswith((".jpg", ".jpeg", ".png")):
            image_id += ".jpg"

        image_path = os.path.join(self.image_dir, image_id)
        image = Image.open(image_path).convert("RGB")

        if self.transform:
            image = self.transform(image)

        return (
            image,
            torch.tensor(self.category_ids[index], dtype=torch.long),
            torch.tensor(self.sleeve_labels[index], dtype=torch.long),
            torch.tensor(self.length_labels[index], dtype=torch.long)
        )


# Image preprocessing
train_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


if __name__ == "__main__":
    dataset = ClothingDataset(
        csv_file="data/labels_template.csv",
        image_dir="data/cropped",
        transform=train_transform
    )

    print("Dataset size:", len(dataset))

    image, category, sleeve, length = dataset[0]

    print("Image shape:", image.shape)
    print("Category ID:", category.item())
    print("Sleeve label:", sleeve.item())
    print("Length label:", length.item())