
import torch
from torchvision import models
from torchvision.models import MobileNet_V3_Small_Weights

# Load pretrained MobileNetV3
weights = MobileNet_V3_Small_Weights.DEFAULT

model = models.mobilenet_v3_small(
    weights=weights
)

# Check model
print("MobileNetV3 loaded successfully!")

# Check classifier
print(model.classifier)

# Test with a sample tensor
sample = torch.randn(1, 3, 224, 224)

model.eval()

with torch.no_grad():
    output = model(sample)

print("Output shape:", output.shape)
