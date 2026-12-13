# 🌱 PUSHPARAKSHA
### AI-Based Plant Health and Disease Detection System

## 1. About the Project

PUSHPARAKSHA is an AI-powered plant health monitoring system designed to help identify unhealthy plant conditions and possible diseases or pest infestations through image analysis.

The system uses deep learning models to analyze plant images, classify their health status, identify possible diseases or pests, and provide useful care recommendations.

The project aims to make plant health monitoring more accessible through artificial intelligence, image processing, and voice-assisted guidance.

**Current model support:** The AI models developed for this prototype have been trained and tested using Rose images. The project is designed with scope for supporting additional plant types in future development.

## 2. Key Features

- **Plant Health Detection:** Classifies plant images as Healthy or Defect.
- **Disease and Pest Detection:** Identifies possible Botrytis or Thrips conditions when a defect is detected.
- **Confidence Scores:** Displays the model's prediction confidence.
- **Plant Care Guidance:** Provides recommendations based on the prediction.
- **Voice Assistant Integration:** Generates a natural-language message for voice output.
- **Image Capture:** Supports image capture through a webcam.
- **Image Upload:** Allows users to upload existing plant images.
- **Interactive Frontend:** Designed for displaying predictions and recommendations through a user-friendly interface.

## 3. AI Model Architecture

The project uses two separate MobileNetV3 Small deep learning models.

### Model 1 – Plant Health Detection

- Architecture: MobileNetV3 Small
- Classes:
  - Healthy
  - Defect
- Purpose: Determines whether the input rose image appears healthy or shows a defect.

### Model 2 – Disease and Pest Detection

- Architecture: MobileNetV3 Small
- Classes:
  - Botrytis
  - Thrips
- Purpose: Identifies a possible disease or pest condition in images classified as defective by Model 1.
- Execution: Runs only when Model 1 detects a defect.

### Prediction Workflow

1. The user captures or uploads a plant image.
2. Model 1 analyzes the image and predicts its health status.
3. If the prediction is Healthy, Model 2 is skipped.
4. If the prediction is Defect, Model 2 analyzes the image.
5. The system generates the final prediction, confidence scores, and guidance.
6. The frontend displays the results and can pass the generated message to the voice assistant.

## 4. Project Structure

```text
PUSHPARAKSHA/
│
├── models/
│   ├── health_model.pth
│   └── disease_model_v2.pth
│
├── predict_health.py
├── train_health_model.py
├── train_disease_model.py
├── evaluate_health_model.py
├── evaluate_disease_model.py
├── check_duplicates.py
├── test_model.py
│
├── requirements.txt
├── .gitignore
└── README.md
```

## 5. Technologies Used

- Python
- PyTorch
- Torchvision
- MobileNetV3 Small
- Pillow (PIL)
- Streamlit
- Deep Learning
- Image Classification



## 6. Future Scope

- Support for multiple plant species.
- Expansion of disease and pest classification.
- Larger and more diverse training datasets.
- Improved model accuracy and validation.
- Multilingual voice assistance.
- Real-time plant monitoring.
- Enhanced mobile and web application integration.

## 7. Project Team

**Team:** Nexora

**Project:** PUSHPARAKSHA

An AI-based plant health monitoring and disease detection project.

---

*PUSHPARAKSHA – Supporting healthier plants through Artificial Intelligence.* 🌱## Download the PowerPoint Presentation

[ View / Download Nexora PPT](./Nexora.pptx)
