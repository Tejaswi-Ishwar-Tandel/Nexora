
import os
import torch
import torch.nn as nn

from torchvision import transforms, models
from PIL import Image, UnidentifiedImageError


# ============================================================
# DEVICE
# ============================================================

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


# ============================================================
# CONFIDENCE THRESHOLDS
# ============================================================

HEALTH_THRESHOLD = 80.0
DISEASE_THRESHOLD = 70.0


# ============================================================
# IMAGE TRANSFORMATION
# ============================================================

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


# ============================================================
# MODEL 1: HEALTH DETECTION
# ============================================================

health_checkpoint_path = os.path.join(
    "models", "health_model.pth"
)

if not os.path.exists(health_checkpoint_path):
    raise FileNotFoundError(
        f"Model 1 checkpoint not found: {health_checkpoint_path}"
    )

health_checkpoint = torch.load(
    health_checkpoint_path,
    map_location=device
)

health_classes = health_checkpoint["classes"]

health_model = models.mobilenet_v3_small(weights=None)

in_features = health_model.classifier[3].in_features

health_model.classifier[3] = nn.Linear(
    in_features,
    len(health_classes)
)

health_model.load_state_dict(
    health_checkpoint["model_state_dict"]
)

health_model = health_model.to(device)
health_model.eval()


# ============================================================
# MODEL 2: DISEASE / PEST DETECTION
# LOADED ONLY WHEN MODEL 1 DETECTS DEFECT
# ============================================================

disease_model = None
disease_classes = None


def load_disease_model():

    global disease_model, disease_classes

    if disease_model is not None:
        return disease_model, disease_classes

    disease_checkpoint_path = os.path.join(
        "models", "disease_model_v2.pth"
    )

    if not os.path.exists(disease_checkpoint_path):
        raise FileNotFoundError(
            f"Model 2 checkpoint not found: {disease_checkpoint_path}"
        )

    checkpoint = torch.load(
        disease_checkpoint_path,
        map_location=device
    )

    disease_classes = checkpoint["classes"]

    disease_model = models.mobilenet_v3_small(weights=None)

    in_features = disease_model.classifier[3].in_features

    disease_model.classifier[3] = nn.Linear(
        in_features,
        len(disease_classes)
    )

    disease_model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    disease_model = disease_model.to(device)
    disease_model.eval()

    return disease_model, disease_classes


# ============================================================
# PREPARE INPUT IMAGE
# Supports:
# - PIL Image
# - Streamlit camera_input
# - Streamlit file_uploader
# - Image file path
# ============================================================

def prepare_image(image_input):

    try:

        if isinstance(image_input, Image.Image):

            image = image_input.convert("RGB")

        elif isinstance(image_input, (str, os.PathLike)):

            image = Image.open(image_input).convert("RGB")

        else:

            # Streamlit UploadedFile or another file-like object
            if hasattr(image_input, "seek"):
                image_input.seek(0)

            image = Image.open(image_input).convert("RGB")

        image_tensor = transform(image)
        image_tensor = image_tensor.unsqueeze(0)

        return image_tensor.to(device)

    except (UnidentifiedImageError, OSError, ValueError) as error:

        raise ValueError(
            "Could not read the image. Please provide a valid image."
        ) from error


# ============================================================
# GUIDANCE
# ============================================================

def get_plant_guidance(prediction):

    if prediction == "Healthy":

        return {
            "Plant Care": [
                "Water according to soil moisture.",
                "Provide suitable sunlight.",
                "Remove dead leaves and spent flowers.",
                "Maintain good airflow around the plant.",
                "Inspect leaves and buds regularly."
            ]
        }

    elif prediction == "Thrips":

        return {
            "Immediate Action": [
                "Inspect flower buds and leaves for tiny insects.",
                "Tap a flower over white paper to check for thrips.",
                "Remove badly damaged flowers."
            ],

            "Treatment": [
                "If thrips are confirmed, consider insecticidal soap or horticultural oil labelled for roses and thrips.",
                "Follow the product label carefully.",
                "Avoid exposing pollinators to treatment."
            ],

            "Prevention": [
                "Inspect new buds and leaves regularly.",
                "Remove spent flowers and plant debris.",
                "Use yellow or blue sticky cards to monitor insects."
            ],

            "Monitoring": [
                "Check for live insects and fresh feeding damage.",
                "Inspect flowers and leaves regularly.",
                "Look for new healthy growth."
            ]
        }

    elif prediction == "Botrytis":

        return {
            "Immediate Action": [
                "Remove affected flowers, buds and leaves.",
                "Collect fallen infected petals and leaves.",
                "Dispose of infected plant material."
            ],

            "Treatment": [
                "Keep flowers and foliage as dry as possible.",
                "Water near the soil instead of over the flowers.",
                "Water early in the day if overhead watering is unavoidable."
            ],

            "Prevention": [
                "Improve airflow around rose plants.",
                "Avoid overcrowding plants.",
                "Remove old flowers and plant debris regularly."
            ],

            "Monitoring": [
                "Check for new brown spots and fuzzy gray mold.",
                "Inspect buds, leaves and stems regularly.",
                "Look for signs of new healthy growth."
            ]
        }

    else:

        return {
            "General Advice": [
                "Inspect the rose carefully.",
                "Capture another clear image in good lighting.",
                "Seek expert confirmation if symptoms continue."
            ]
        }


# ============================================================
# VOICE MESSAGE GENERATION
# Converts prediction and guidance into natural speech text
# ============================================================

def create_voice_message(result):

    plant = result["plant_name"]
    final_result = result["final_result"]

    # CASE 1: HEALTH PREDICTION UNCERTAIN

    if final_result == "Uncertain":

        return (
            f"The plant has been identified as a {plant}. "
            f"The health prediction is uncertain. "
            f"The model confidence is "
            f"{result['health_confidence']} percent. "
            "Please capture another clear image with good lighting "
            "and inspect the plant carefully."
        )

    # CASE 2: HEALTHY ROSE

    if final_result == "Healthy":

        message = (
            f"The {plant} appears healthy. "
            f"The health model confidence is "
            f"{result['health_confidence']} percent. "
            "Disease and pest detection was not required. "
        )

        guidance = result["guidance"]

        for section, instructions in guidance.items():

            message += f"{section}. "

            for instruction in instructions:
                message += instruction + " "

        return message

    # CASE 3: DEFECT DETECTED

    if final_result == "Defect detected":

        message = (
            f"The {plant} has been classified as showing a defect. "
            f"The health model confidence is "
            f"{result['health_confidence']} percent. "
        )

        # Model 2 prediction uncertain

        if result["disease_result"] == "Uncertain":

            message += (
                "The disease or pest prediction is uncertain. "
                "Please inspect the rose carefully and capture "
                "another clear image."
            )

            return message

        # Model 2 prediction available

        disease = result["disease_prediction"]
        confidence = result["disease_confidence"]

        message += (
            f"The possible condition is {disease}, "
            f"with {confidence} percent model confidence. "
        )

        guidance = result["guidance"]

        for section, instructions in guidance.items():

            message += f"{section}. "

            for instruction in instructions:
                message += instruction + " "

        message += (
            "Please remember that this is an experimental AI prediction. "
        )

        return message

    # CASE 4: UNKNOWN

    return (
        "The system could not determine the plant condition. "
        "Please capture another clear image."
    )


# ============================================================
# MODEL 2 PREDICTION
# ============================================================

def predict_disease(image_tensor):

    model, classes = load_disease_model()

    with torch.no_grad():

        outputs = model(image_tensor)

        probabilities = torch.softmax(outputs, dim=1)

        confidence, predicted_index = torch.max(
            probabilities, dim=1
        )

    prediction = classes[predicted_index.item()]
    confidence = confidence.item() * 100

    if confidence < DISEASE_THRESHOLD:

        disease_result = "Uncertain"

    else:

        disease_result = f"Possible {prediction}"

    return {
        "disease_prediction": prediction,
        "disease_confidence": round(confidence, 2),
        "disease_result": disease_result,
        "guidance": get_plant_guidance(prediction)
    }


# ============================================================
# MAIN PREDICTION FUNCTION
# THIS IS THE FUNCTION STREAMLIT WILL CALL
# ============================================================

def predict_flower(image_input):

    image_tensor = prepare_image(image_input)

    # --------------------------------------------------------
    # MODEL 1: HEALTH PREDICTION
    # --------------------------------------------------------

    with torch.no_grad():

        outputs = health_model(image_tensor)

        probabilities = torch.softmax(outputs, dim=1)

        confidence, predicted_index = torch.max(
            probabilities, dim=1
        )

    health_prediction = health_classes[predicted_index.item()]

    health_confidence = confidence.item() * 100

    result = {
        "plant_name": "Rose",
        "health_prediction": health_prediction,
        "health_confidence": round(health_confidence, 2),
        "final_result": None,
        "disease_prediction": None,
        "disease_confidence": None,
        "disease_result": "Skipped",
        "guidance": {}
    }

    # --------------------------------------------------------
    # LOW HEALTH CONFIDENCE
    # --------------------------------------------------------

    if health_confidence < HEALTH_THRESHOLD:

        result["final_result"] = "Uncertain"

        result["guidance"] = {
            "Advice": [
                "Capture another clear image.",
                "Use good lighting.",
                "Make sure the rose is clearly visible."
            ]
        }

        result["voice_message"] = create_voice_message(result)

        return result

    # --------------------------------------------------------
    # HEALTHY: SKIP MODEL 2
    # --------------------------------------------------------

    if health_prediction == "Healthy":

        result["final_result"] = "Healthy"

        result["guidance"] = get_plant_guidance("Healthy")

        result["voice_message"] = create_voice_message(result)

        return result

    # --------------------------------------------------------
    # DEFECT: RUN MODEL 2
    # --------------------------------------------------------

    elif health_prediction == "Defect":

        result["final_result"] = "Defect detected"

        disease_result = predict_disease(image_tensor)

        result.update(disease_result)

        result["voice_message"] = create_voice_message(result)

        return result

    # --------------------------------------------------------
    # UNKNOWN CLASS
    # --------------------------------------------------------

    else:

        result["final_result"] = "Unknown"

        result["guidance"] = {
            "Advice": [
                "The model returned an unknown health class.",
                "Please inspect the rose and capture another image."
            ]
        }

        result["voice_message"] = create_voice_message(result)

        return result


# ============================================================
# OPTIONAL COMMAND-LINE TESTING
# ============================================================

if __name__ == "__main__":

    image_path = input(
        "Enter the rose image path: "
    ).strip().strip('"')

    prediction_result = predict_flower(image_path)

    print("\n========== PUSHPARAKSHA RESULT ==========")

    for key, value in prediction_result.items():

        if key == "voice_message":
            continue

        print(f"\n{key}: {value}")

    print("\n========== VOICE ASSISTANT MESSAGE ==========")

    print(prediction_result["voice_message"])
