
from pathlib import Path

import torch
import torch.nn as nn

from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader

from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    accuracy_score
)


# ==========================================
# 1. DEVICE
# ==========================================

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Using device:", device)


# ==========================================
# 2. MODEL AND DATASET PATHS
# ==========================================

MODEL_PATH = Path("models/disease_model_v2.pth")
TEST_PATH = Path("disease_split/test")

if not MODEL_PATH.exists():
    raise FileNotFoundError(
        f"Model checkpoint not found: {MODEL_PATH}"
    )

if not TEST_PATH.exists():
    raise FileNotFoundError(
        f"Test dataset not found: {TEST_PATH}"
    )


# ==========================================
# 3. IMAGE TRANSFORMATIONS
# ==========================================

transform = transforms.Compose([
    transforms.Resize((224, 224)),

    transforms.ToTensor(),

    transforms.Normalize(
        [0.485, 0.456, 0.406],
        [0.229, 0.224, 0.225]
    )
])


# ==========================================
# 4. LOAD TEST DATASET
# ==========================================

test_dataset = datasets.ImageFolder(
    TEST_PATH,
    transform=transform
)

test_loader = DataLoader(
    test_dataset,
    batch_size=8,
    shuffle=False,
    num_workers=0
)

print("\nTest images:", len(test_dataset))
print("Test classes:", test_dataset.classes)


# ==========================================
# 5. LOAD MODEL CHECKPOINT
# ==========================================

checkpoint = torch.load(
    MODEL_PATH,
    map_location=device,
    weights_only=True
)

classes = checkpoint["classes"]

if test_dataset.classes != classes:
    raise ValueError(
        f"Class mismatch! Model classes: {classes}, "
        f"Test classes: {test_dataset.classes}"
    )


# ==========================================
# 6. RECREATE MOBILENETV3 MODEL
# ==========================================

model = models.mobilenet_v3_small(
    weights=None
)

input_features = model.classifier[3].in_features

model.classifier[3] = nn.Linear(
    input_features,
    len(classes)
)

model.load_state_dict(
    checkpoint["model_state_dict"]
)

model = model.to(device)
model.eval()

print("\nModel 2 Version 2 loaded successfully.")


# ==========================================
# 7. MAKE PREDICTIONS
# ==========================================

all_predictions = []
all_labels = []

with torch.no_grad():

    for images, labels in test_loader:

        images = images.to(device)

        outputs = model(images)

        predictions = outputs.argmax(dim=1)

        all_predictions.extend(
            predictions.cpu().tolist()
        )

        all_labels.extend(
            labels.tolist()
        )


# ==========================================
# 8. CLASSIFICATION REPORT
# ==========================================

print("\n================================")
print("MODEL 2 VERSION 2 EVALUATION")
print("================================")

print("\nClassification Report:\n")

print(
    classification_report(
        all_labels,
        all_predictions,
        labels=list(range(len(classes))),
        target_names=classes,
        zero_division=0
    )
)


# ==========================================
# 9. CONFUSION MATRIX
# ==========================================

print("\nConfusion Matrix:\n")

matrix = confusion_matrix(
    all_labels,
    all_predictions,
    labels=list(range(len(classes)))
)

print(matrix)


# ==========================================
# 10. FINAL ACCURACY
# ==========================================

accuracy = accuracy_score(
    all_labels,
    all_predictions
)

print("\nTest Accuracy: {:.2f}%".format(
    accuracy * 100
))

print("\nEvaluation completed successfully.")
