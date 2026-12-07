
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, random_split
from collections import Counter
from sklearn.metrics import confusion_matrix

from masking import apply_mask
from taxonomy import SLEEVE_MASK, LENGTH_MASK, LENGTH_VALUES
from datasetT import ClothingDataset, train_transform
from model import TrackAModel, set_backbone_trainable

dataset = ClothingDataset(csv_file="data/labels_template.csv", image_dir="data/cropped", transform=train_transform)

train_size = int(0.8 * len(dataset))
val_size = len(dataset) - train_size

generator = torch.Generator().manual_seed(42)
train_dataset, val_dataset = random_split(dataset, [train_size, val_size], generator=generator)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

length_counts = Counter(dataset.length_labels[i] for i in train_dataset.indices)
total = sum(length_counts.values())
num_classes = len(LENGTH_VALUES)

length_weights = torch.tensor([total / (num_classes * max(length_counts[i], 1)) for i in range(num_classes)], dtype=torch.float32).to(device)

print("Length weights:", length_weights)

train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True, num_workers=0)
val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False, num_workers=0)

model = TrackAModel(backbone="resnet18", pretrained=True)
set_backbone_trainable(model, False)
model = model.to(device)

sleeve_criterion = nn.CrossEntropyLoss(ignore_index=-100)
length_criterion = nn.CrossEntropyLoss(weight=length_weights)

optimizer = optim.Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=0.001)

best_val_loss = float("inf")
num_epochs = 20

#********************************** Training Loop **********************
def TrainingLoop():
    global best_val_loss

    for epoch in range(num_epochs):
        model.train()
        model.backbone.eval()
        running_loss = 0.0

        for images, categories, sleeves, lengths in train_loader:
            images = images.to(device)
            sleeves = sleeves.to(device)
            lengths = lengths.to(device)

            optimizer.zero_grad()

            sleeve_logits, length_logits = model(images)

            sleeve_loss = sleeve_criterion(sleeve_logits, sleeves)
            length_loss = length_criterion(length_logits, lengths)
            total_loss = sleeve_loss + length_loss

            total_loss.backward()
            optimizer.step()

            running_loss += total_loss.item()

        train_loss = running_loss / len(train_loader)

        model.eval()
        val_loss = 0.0

        with torch.no_grad():
            for images, categories, sleeves, lengths in val_loader:
                images = images.to(device)
                sleeves = sleeves.to(device)
                lengths = lengths.to(device)

                sleeve_logits, length_logits = model(images)

                sleeve_loss = sleeve_criterion(sleeve_logits, sleeves)
                length_loss = length_criterion(length_logits, lengths)
                total_loss = sleeve_loss + length_loss

                val_loss += total_loss.item()

        val_loss /= len(val_loader)

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), "best_model.pth")
            print("Best model saved")

        print(f"Epoch [{epoch+1}/{num_epochs}] | Train: {train_loss:.4f} | Val: {val_loss:.4f}")

TrainingLoop()

model.load_state_dict(torch.load("best_model.pth", map_location=device))
model.eval()

sleeve_correct = 0
sleeve_total = 0
length_correct = 0
length_total = 0

all_length_predictions = []
all_length_labels = []

with torch.no_grad():
    for images, categories, sleeves, lengths in val_loader:
        images = images.to(device)
        categories = categories.to(device)
        sleeves = sleeves.to(device)
        lengths = lengths.to(device)

        sleeve_logits, length_logits = model(images)

        sleeve_logits = apply_mask(sleeve_logits, categories, SLEEVE_MASK)
        length_logits = apply_mask(length_logits, categories, LENGTH_MASK)

        sleeve_predictions = torch.argmax(sleeve_logits, dim=1)
        length_predictions = torch.argmax(length_logits, dim=1)

        all_length_predictions.extend(length_predictions.cpu().tolist())
        all_length_labels.extend(lengths.cpu().tolist())

        valid_sleeves = sleeves != -100

        sleeve_correct += (sleeve_predictions[valid_sleeves] == sleeves[valid_sleeves]).sum().item()
        sleeve_total += valid_sleeves.sum().item()

        length_correct += (length_predictions == lengths).sum().item()
        length_total += lengths.size(0)

print("Sleeve accuracy:", f"{100 * sleeve_correct / sleeve_total:.2f}%")
print("Length accuracy:", f"{100 * length_correct / length_total:.2f}%")

cm = confusion_matrix(all_length_labels, all_length_predictions, labels=range(num_classes))

print("\nGarment Length Confusion Matrix:")
print("Labels:", LENGTH_VALUES)
print(cm)
