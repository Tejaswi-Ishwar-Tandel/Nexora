
from gtts import gTTS
from io import BytesIO


def get_voice_result(
    model_result=None,
    defect_percent=0,
    language="en",
    prediction_result=None
):
    """
    Converts the actual model prediction into speech.

    Accepts either model_result or prediction_result
    for compatibility with existing test code.
    """

    result = prediction_result if prediction_result is not None else model_result

    if not isinstance(result, dict):
        raise ValueError("A valid prediction result is required.")

    # Use the detailed explanation already generated
    # by model_inference.py
    if language == "en":

        message = result.get("voice_message")

        if not message:
            raise ValueError(
                "voice_message is missing. "
                "Check create_voice_message() in model_inference.py."
            )

        lang_code = "en"

    elif language == "kn":

        plant = result.get("plant_name", "ಹೂವು")
        health = result.get("health_prediction", "ಗೊತ್ತಿಲ್ಲ")
        disease = result.get("disease_prediction")

        message = (
            f"ಪುಷ್ಪರಕ್ಷಾಗೆ ಸ್ವಾಗತ. "
            f"ಗುರುತಿಸಲಾದ ಹೂವು {plant}. "
            f"ಆರೋಗ್ಯ ಸ್ಥಿತಿ {health}. "
        )

        if disease:
            message += f"ಗುರುತಿಸಲಾದ ಸಂಭವನೀಯ ರೋಗ {disease}. "

        message += (
            "ಹೆಚ್ಚಿನ ವಿವರಗಳಿಗಾಗಿ ಇಂಗ್ಲಿಷ್ ವಿವರಣೆಯನ್ನು ಪರಿಶೀಲಿಸಿ."
        )

        lang_code = "kn"

    else:
        raise ValueError("Language must be 'en' or 'kn'.")

    # Generate MP3 audio
    audio_buffer = BytesIO()

    tts = gTTS(
        text=message,
        lang=lang_code,
        slow=False
    )

    tts.write_to_fp(audio_buffer)
    audio_buffer.seek(0)

    return message, audio_buffer.getvalue()
