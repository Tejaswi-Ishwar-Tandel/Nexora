
import torch
import torch.nn as nn
from torchvision import datasets, transforms, models
from torchvision.models import MobileNet_V3_Small_Weights
from torch.utils.data import DataLoader
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score

# 1. Device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# 2. Image transformation
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

# 3. Load testing dataset
test_data = datasets.ImageFolder(
    "dataset_split/test",
    transform=transform
)

test_loader = DataLoader(
    test_data,
    batch_size=16,
    shuffle=False
)

# 4. Load saved model
checkpoint = torch.load(
    "models/health_model.pth",
    map_location=device
)

classes = checkpoint["classes"]

model = models.mobilenet_v3_small(weights=None)

in_features = model.classifier[3].in_features
model.classifier[3] = nn.Linear(in_features, len(classes))

model.load_state_dict(checkpoint["model_state_dict"])
model = model.to(device)
model.eval()

# 5. Test predictions
actual_labels = []
predicted_labels = []

with torch.no_grad():
    for images, labels in test_loader:
        images = images.to(device)

        outputs = model(images)
        predictions = torch.argmax(outputs, dim=1)

        actual_labels.extend(labels.numpy())
        predicted_labels.extend(predictions.cpu().numpy())

# 6. Display evaluation results
accuracy = accuracy_score(actual_labels, predicted_labels)

print("\nTEST ACCURACY:", round(accuracy * 100, 2), "%")

print("\nCLASSIFICATION REPORT:")
print(classification_report(
    actual_labels,
    predicted_labels,
    labels=list(range(len(classes))),
    target_names=classes,
    zero_division=0
))

print("\nCONFUSION MATRIX:")
print("Class order:", classes)
print(confusion_matrix(actual_labels, predicted_labels))
