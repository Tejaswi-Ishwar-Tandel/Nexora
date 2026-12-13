

from model_inference import predict_flower
from voice_assistant import get_voice_result

# Use an actual image from your dataset
image_path = (
    "RoseDataset/Dataset/Defect/"
    "IMG_20250813_164456.jpg"
)

print("Analysing flower image...")

# Step 1: Run actual AI prediction
prediction_result = predict_flower(image_path)

# Step 2: Display AI prediction
print("\n===== AI PREDICTION =====")

for key, value in prediction_result.items():
    if key != "voice_message":
        print(f"{key}: {value}")

# Step 3: Generate voice
message, audio = get_voice_result(
    prediction_result=prediction_result,
    language="en"
)

print("\n===== VOICE EXPLANATION =====")
print(message)

# Step 4: Save audio
with open("pushparaksha_result.mp3", "wb") as file:
    file.write(audio)

print("\nVoice generated successfully!")
print("Saved as pushparaksha_result.mp3")
