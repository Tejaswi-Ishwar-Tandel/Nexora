
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms, models
from torchvision.models import MobileNet_V3_Small_Weights


# ==========================================
# 1. DEVICE
# ==========================================

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Using device:", device)


# ==========================================
# 2. DATASET PATHS
# ==========================================

DATA_DIR = Path("disease_split")
MODEL_DIR = Path("models")

MODEL_DIR.mkdir(exist_ok=True)

MODEL_PATH = MODEL_DIR / "disease_model_v2.pth"


# ==========================================
# 3. IMAGE TRANSFORMATIONS
# ==========================================

train_transform = transforms.Compose([
    transforms.Resize((224, 224)),

    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomRotation(10),

    transforms.ColorJitter(
        brightness=0.10,
        contrast=0.10,
        saturation=0.10
    ),

    transforms.ToTensor(),

    transforms.Normalize(
        [0.485, 0.456, 0.406],
        [0.229, 0.224, 0.225]
    )
])


eval_transform = transforms.Compose([
    transforms.Resize((224, 224)),

    transforms.ToTensor(),

    transforms.Normalize(
        [0.485, 0.456, 0.406],
        [0.229, 0.224, 0.225]
    )
])


# ==========================================
# 4. LOAD DATASETS
# ==========================================

train_dataset = datasets.ImageFolder(
    DATA_DIR / "train",
    transform=train_transform
)

val_dataset = datasets.ImageFolder(
    DATA_DIR / "val",
    transform=eval_transform
)

test_dataset = datasets.ImageFolder(
    DATA_DIR / "test",
    transform=eval_transform
)

classes = train_dataset.classes

print("\nClasses:", classes)

print("Training images:", len(train_dataset))
print("Validation images:", len(val_dataset))
print("Testing images:", len(test_dataset))

if len(classes) != 2:
    raise ValueError(
        "Expected exactly two classes: Botrytis and Thrips."
    )

if val_dataset.classes != classes or test_dataset.classes != classes:
    raise ValueError("Class folders must match across all splits.")

if len(train_dataset) == 0 or len(val_dataset) == 0 or len(test_dataset) == 0:
    raise ValueError("One or more dataset splits are empty.")


# ==========================================
# 5. DATA LOADERS
# ==========================================

train_loader = DataLoader(
    train_dataset,
    batch_size=8,
    shuffle=True,
    num_workers=0
)

val_loader = DataLoader(
    val_dataset,
    batch_size=8,
    shuffle=False,
    num_workers=0
)

test_loader = DataLoader(
    test_dataset,
    batch_size=8,
    shuffle=False,
    num_workers=0
)


# ==========================================
# 6. LOAD PRETRAINED MOBILENETV3
# ==========================================

weights = MobileNet_V3_Small_Weights.DEFAULT

model = models.mobilenet_v3_small(
    weights=weights
)


# Freeze feature extraction layers
for param in model.features.parameters():
    param.requires_grad = False


# Replace final classifier layer
input_features = model.classifier[3].in_features

model.classifier[3] = nn.Linear(
    input_features,
    len(classes)
)

model = model.to(device)

print("\nMobileNetV3 Small loaded.")
print("Feature extraction layers frozen.")
print("Only final classifier will be trained.")


# ==========================================
# 7. LOSS AND OPTIMIZER
# ==========================================

criterion = nn.CrossEntropyLoss()

optimizer = torch.optim.Adam(
    model.classifier.parameters(),
    lr=0.0005,
    weight_decay=0.001
)


# ==========================================
# 8. EVALUATION FUNCTION
# ==========================================

def evaluate(loader):

    model.eval()

    correct = 0
    total = 0
    total_loss = 0.0

    with torch.no_grad():

        for images, labels in loader:

            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)

            loss = criterion(outputs, labels)

            total_loss += loss.item()

            predictions = outputs.argmax(dim=1)

            correct += (
                predictions == labels
            ).sum().item()

            total += labels.size(0)

    accuracy = (
        100 * correct / total
        if total > 0 else 0
    )

    average_loss = (
        total_loss / len(loader)
        if len(loader) > 0 else 0
    )

    return average_loss, accuracy


# ==========================================
# 9. TRAINING
# ==========================================

EPOCHS = 15

best_val_accuracy = -1.0

print("\nStarting Model 2 Version 2 training...\n")

for epoch in range(EPOCHS):

    model.train()

    running_loss = 0.0

    correct = 0
    total = 0

    for images, labels in train_loader:

        images = images.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()

        outputs = model(images)

        loss = criterion(outputs, labels)

        loss.backward()

        optimizer.step()

        running_loss += loss.item()

        predictions = outputs.argmax(dim=1)

        correct += (
            predictions == labels
        ).sum().item()

        total += labels.size(0)

    train_accuracy = (
        100 * correct / total
        if total > 0 else 0
    )

    train_loss = running_loss / len(train_loader)

    val_loss, val_accuracy = evaluate(val_loader)

    print(
        f"Epoch [{epoch + 1}/{EPOCHS}] "
        f"Train Loss: {train_loss:.4f} "
        f"Train Acc: {train_accuracy:.2f}% "
        f"Val Loss: {val_loss:.4f} "
        f"Val Acc: {val_accuracy:.2f}%"
    )

    # Save best validation checkpoint
    if val_accuracy > best_val_accuracy:

        best_val_accuracy = val_accuracy

        torch.save(
            {
                "model_state_dict": model.state_dict(),
                "classes": classes,
                "best_val_accuracy": best_val_accuracy
            },
            MODEL_PATH
        )

        print("Best Model 2 Version 2 saved!")


# ==========================================
# 10. LOAD BEST MODEL
# ==========================================

checkpoint = torch.load(
    MODEL_PATH,
    map_location=device,
    weights_only=True
)

model.load_state_dict(
    checkpoint["model_state_dict"]
)


# ==========================================
# 11. FINAL TEST EVALUATION
# ==========================================

test_loss, test_accuracy = evaluate(test_loader)

print("\n================================")
print("MODEL 2 VERSION 2 COMPLETED")
print("================================")

print(
    f"Best Validation Accuracy: "
    f"{best_val_accuracy:.2f}%"
)

print(
    f"Test Accuracy: "
    f"{test_accuracy:.2f}%"
)

print("Saved model:", MODEL_PATH)

print("\nOriginal Model 2 checkpoint is preserved.")
print("Model 1 remains unchanged.")
