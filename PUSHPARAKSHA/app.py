
import streamlit as st
import cv2
import numpy as np
import hashlib

from PIL import Image
from io import BytesIO

from model_inference import predict_flower
from voice_assistant import get_voice_result


# =========================================================
# 1. PAGE CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="PUSHPARAKSHA | Rose Health",
    page_icon="🌹",
    layout="wide",
    initial_sidebar_state="collapsed"
)


# =========================================================
# 2. TRANSLATIONS
# =========================================================

TRANSLATIONS = {
    "English": {
        "tagline": "Every Rose Deserves a Healthy Tomorrow.",
        "banner": "SMART AGRICULTURE • ARTIFICIAL INTELLIGENCE",
        "subtitle": "AI-POWERED ROSE DISEASE DETECTION & HEALTH MONITORING",
        "explore": "EXPLORE PUSHPARAKSHA",
        "analysis_page": "🌸 Flower Analysis",
        "history_page": "📋 Analysis History",
        "analysis_title": "🌿 Flower Health Analysis",
        "analysis_description": "Discover the health of your rose with intelligent AI-based flower analysis.",
        "voice_language": "🔊 Voice Explanation Language",
        "choose_voice": "Choose your preferred voice language",
        "image_source": "Choose your image source",
        "upload_option": "Upload Image",
        "camera_option": "Use Camera",
        "upload_title": "📁 Upload Rose Photograph",
        "upload_help": "Select a clear photograph of your rose.",
        "upload_label": "Select your flower image",
        "camera_title": "📷 Capture Rose Photograph",
        "camera_help": "Position your rose clearly inside the camera.",
        "camera_label": "Capture your rose",
        "selected_photo": "Selected Photograph",
        "ready": "Ready for Analysis",
        "ready_description": "Your rose photograph is ready for intelligent health assessment.",
        "analysis_info": "Our AI system will examine flower health, estimate affected regions and identify possible diseases or pests.",
        "analyse_button": "🔍 Analyse Flower",
        "analysing": "🌿 Analysing your rose. Please wait...",
        "upload_first": "🌹 Upload or capture a rose photograph to get started.",
        "complete": "Your flower analysis is complete!",
        "health_results": "🌸 AI Health Results",
        "defect_detected": "🌿 Flower Condition: Defect Detected",
        "healthy": "🌸 Flower Condition: Healthy",
        "uncertain": "Flower Condition: Uncertain",
        "health_confidence": "Health Confidence",
        "defect_percentage": "Estimated Defect Percentage",
        "unavailable": "Unavailable",
        "disease_title": "🔬 Disease / Pest Analysis",
        "prediction": "Possible Prediction",
        "disease_confidence": "Disease Model Confidence",
        "uncertain_disease": "The disease or pest prediction is uncertain. Please inspect the flower before deciding on treatment.",
        "model_result": "Model result: ",
        "image_info": "🖼️ Image Information",
        "image_height": "Image Height",
        "image_width": "Image Width",
        "channels": "Colour Channels",
        "processing_title": "🌿 Flower Image Processing",
        "segmentation": "Segmentation method: ",
        "processing_success": "Image processing completed successfully.",
        "original_flower": "Original Flower",
        "uploaded_rose": "Uploaded rose",
        "flower_mask": "Flower Segmentation Mask",
        "selected_region": "Selected flower region",
        "affected_mask": "Affected Area Mask",
        "brown_regions": "Detected brown regions",
        "processing_failed": "No valid region was detected for defect calculation.",
        "defect_explanation": "Defect percentage is an experimental colour-based estimate of brown pixels within the selected region. It is not a validated disease-severity measurement.",
        "voice_title": "🔊 Flower Health Voice Assistant",
        "explanation": "📝 Explanation",
        "listen": "🎧 Listen to the Explanation",
        "voice_unavailable": "Voice explanation is currently unavailable.",
        "history_title": "📋 Analysis History",
        "history_description": "Your previously analysed rose photographs and their AI health reports.",
        "total_images": "Total Images Analysed",
        "history_empty": "🌸 No analysis records yet. Analyse your first rose to see it here.",
        "defect": "Defect Detected",
        "healthy_flower": "Healthy Flower",
        "uncertain_result": "Uncertain Result",
        "clear_history": "🗑️ Clear Analysis History",
        "history_cleared": "Analysis history cleared successfully.",
        "footer_title": "Intelligent Rose Health Monitoring System",
        "footer_subtitle": "Smart Agriculture • Artificial Intelligence • Image Processing",
        "footer_tagline": "Growing healthier roses through intelligent technology.",
        "percentage_caption": "Percentage of brown-coloured pixels within the selected region.",
        "dimension_caption": "Image dimensions",
        "error": "Analysis failed."
    },

    "ಕನ್ನಡ": {
        "tagline": "ಪ್ರತಿಯೊಂದು ಗುಲಾಬಿಗೂ ಆರೋಗ್ಯಕರ ನಾಳೆಯ ಹಕ್ಕಿದೆ.",
        "banner": "ಸ್ಮಾರ್ಟ್ ಕೃಷಿ • ಕೃತಕ ಬುದ್ಧಿಮತ್ತೆ",
        "subtitle": "AI ಆಧಾರಿತ ಗುಲಾಬಿ ರೋಗ ಪತ್ತೆ ಮತ್ತು ಆರೋಗ್ಯ ಮೇಲ್ವಿಚಾರಣೆ",
        "explore": "ಪುಷ್ಪರಕ್ಷ ಅನ್ವೇಷಿಸಿ",
        "analysis_page": "🌸 ಹೂವಿನ ವಿಶ್ಲೇಷಣೆ",
        "history_page": "📋 ವಿಶ್ಲೇಷಣೆ ಇತಿಹಾಸ",
        "analysis_title": "🌿 ಹೂವಿನ ಆರೋಗ್ಯ ವಿಶ್ಲೇಷಣೆ",
        "analysis_description": "ಕೃತಕ ಬುದ್ಧಿಮತ್ತೆಯ ಸಹಾಯದಿಂದ ನಿಮ್ಮ ಗುಲಾಬಿಯ ಆರೋಗ್ಯವನ್ನು ತಿಳಿಯಿರಿ.",
        "voice_language": "🔊 ಧ್ವನಿ ವಿವರಣೆಯ ಭಾಷೆ",
        "choose_voice": "ನಿಮಗೆ ಬೇಕಾದ ಧ್ವನಿ ಭಾಷೆಯನ್ನು ಆಯ್ಕೆಮಾಡಿ",
        "image_source": "ಚಿತ್ರದ ಮೂಲವನ್ನು ಆಯ್ಕೆಮಾಡಿ",
        "upload_option": "ಚಿತ್ರವನ್ನು ಅಪ್‌ಲೋಡ್ ಮಾಡಿ",
        "camera_option": "ಕ್ಯಾಮೆರಾ ಬಳಸಿ",
        "upload_title": "📁 ಗುಲಾಬಿಯ ಚಿತ್ರವನ್ನು ಅಪ್‌ಲೋಡ್ ಮಾಡಿ",
        "upload_help": "ನಿಮ್ಮ ಗುಲಾಬಿಯ ಸ್ಪಷ್ಟವಾದ ಚಿತ್ರವನ್ನು ಆಯ್ಕೆಮಾಡಿ.",
        "upload_label": "ಹೂವಿನ ಚಿತ್ರವನ್ನು ಆಯ್ಕೆಮಾಡಿ",
        "camera_title": "📷 ಗುಲಾಬಿಯ ಚಿತ್ರವನ್ನು ಸೆರೆಹಿಡಿಯಿರಿ",
        "camera_help": "ಕ್ಯಾಮೆರಾದಲ್ಲಿ ಗುಲಾಬಿಯನ್ನು ಸ್ಪಷ್ಟವಾಗಿ ಇರಿಸಿ.",
        "camera_label": "ಗುಲಾಬಿಯ ಚಿತ್ರ ತೆಗೆಯಿರಿ",
        "selected_photo": "ಆಯ್ಕೆಮಾಡಿದ ಚಿತ್ರ",
        "ready": "ವಿಶ್ಲೇಷಣೆಗೆ ಸಿದ್ಧವಾಗಿದೆ",
        "ready_description": "ನಿಮ್ಮ ಗುಲಾಬಿಯ ಚಿತ್ರವು ಆರೋಗ್ಯ ವಿಶ್ಲೇಷಣೆಗೆ ಸಿದ್ಧವಾಗಿದೆ.",
        "analysis_info": "ನಮ್ಮ AI ವ್ಯವಸ್ಥೆಯು ಹೂವಿನ ಆರೋಗ್ಯವನ್ನು ಪರಿಶೀಲಿಸಿ, ಹಾನಿಗೊಳಗಾದ ಪ್ರದೇಶವನ್ನು ಅಂದಾಜು ಮಾಡಿ, ಸಾಧ್ಯವಾದ ರೋಗಗಳು ಅಥವಾ ಕೀಟಗಳನ್ನು ಗುರುತಿಸುತ್ತದೆ.",
        "analyse_button": "🔍 ಹೂವನ್ನು ವಿಶ್ಲೇಷಿಸಿ",
        "analysing": "🌿 ನಿಮ್ಮ ಗುಲಾಬಿಯನ್ನು ವಿಶ್ಲೇಷಿಸಲಾಗುತ್ತಿದೆ. ದಯವಿಟ್ಟು ಕಾಯಿರಿ...",
        "upload_first": "🌹 ಪ್ರಾರಂಭಿಸಲು ಗುಲಾಬಿಯ ಚಿತ್ರವನ್ನು ಅಪ್‌ಲೋಡ್ ಮಾಡಿ ಅಥವಾ ಸೆರೆಹಿಡಿಯಿರಿ.",
        "complete": "ನಿಮ್ಮ ಹೂವಿನ ವಿಶ್ಲೇಷಣೆ ಪೂರ್ಣಗೊಂಡಿದೆ!",
        "health_results": "🌸 AI ಆರೋಗ್ಯ ಫಲಿತಾಂಶಗಳು",
        "defect_detected": "🌿 ಹೂವಿನ ಸ್ಥಿತಿ: ಹಾನಿ ಪತ್ತೆಯಾಗಿದೆ",
        "healthy": "🌸 ಹೂವಿನ ಸ್ಥಿತಿ: ಆರೋಗ್ಯಕರವಾಗಿದೆ",
        "uncertain": "ಹೂವಿನ ಸ್ಥಿತಿ: ಖಚಿತವಾಗಿಲ್ಲ",
        "health_confidence": "ಆರೋಗ್ಯ ಮುನ್ಸೂಚನೆಯ ವಿಶ್ವಾಸಾರ್ಹತೆ",
        "defect_percentage": "ಅಂದಾಜು ಹಾನಿಯ ಶೇಕಡಾವಾರು",
        "unavailable": "ಲಭ್ಯವಿಲ್ಲ",
        "disease_title": "🔬 ರೋಗ / ಕೀಟ ವಿಶ್ಲೇಷಣೆ",
        "prediction": "ಸಂಭವನೀಯ ರೋಗದ ಮುನ್ಸೂಚನೆ",
        "disease_confidence": "ರೋಗ ಪತ್ತೆ ಮಾದರಿಯ ವಿಶ್ವಾಸಾರ್ಹತೆ",
        "uncertain_disease": "ರೋಗ ಅಥವಾ ಕೀಟದ ಮುನ್ಸೂಚನೆ ಖಚಿತವಾಗಿಲ್ಲ. ಚಿಕಿತ್ಸೆ ನಿರ್ಧರಿಸುವ ಮೊದಲು ಹೂವನ್ನು ಪರಿಶೀಲಿಸಿ.",
        "model_result": "ಮಾದರಿಯ ಫಲಿತಾಂಶ: ",
        "image_info": "🖼️ ಚಿತ್ರದ ಮಾಹಿತಿ",
        "image_height": "ಚಿತ್ರದ ಎತ್ತರ",
        "image_width": "ಚಿತ್ರದ ಅಗಲ",
        "channels": "ಬಣ್ಣದ ಚಾನಲ್‌ಗಳು",
        "processing_title": "🌿 ಹೂವಿನ ಚಿತ್ರ ಸಂಸ್ಕರಣೆ",
        "segmentation": "ವಿಭಜನಾ ವಿಧಾನ: ",
        "processing_success": "ಚಿತ್ರ ಸಂಸ್ಕರಣೆ ಯಶಸ್ವಿಯಾಗಿ ಪೂರ್ಣಗೊಂಡಿದೆ.",
        "original_flower": "ಮೂಲ ಹೂವಿನ ಚಿತ್ರ",
        "uploaded_rose": "ಅಪ್‌ಲೋಡ್ ಮಾಡಿದ ಗುಲಾಬಿ",
        "flower_mask": "ಹೂವಿನ ವಿಭಜನಾ ಮಾಸ್ಕ್",
        "selected_region": "ಆಯ್ಕೆಮಾಡಿದ ಹೂವಿನ ಪ್ರದೇಶ",
        "affected_mask": "ಹಾನಿಗೊಳಗಾದ ಪ್ರದೇಶದ ಮಾಸ್ಕ್",
        "brown_regions": "ಪತ್ತೆಯಾದ ಕಂದು ಬಣ್ಣದ ಪ್ರದೇಶಗಳು",
        "processing_failed": "ಹಾನಿಯ ಶೇಕಡಾವಾರು ಲೆಕ್ಕಾಚಾರಕ್ಕೆ ಸೂಕ್ತ ಪ್ರದೇಶ ಪತ್ತೆಯಾಗಿಲ್ಲ.",
        "defect_explanation": "ಹಾನಿಯ ಶೇಕಡಾವಾರು ಆಯ್ಕೆಮಾಡಿದ ಪ್ರದೇಶದಲ್ಲಿನ ಕಂದು ಬಣ್ಣದ ಪಿಕ್ಸೆಲ್‌ಗಳ ಆಧಾರದ ಮೇಲೆ ಮಾಡಿದ ಪ್ರಾಯೋಗಿಕ ಅಂದಾಜು ಮಾತ್ರ. ಇದು ದೃಢೀಕರಿಸಿದ ರೋಗದ ತೀವ್ರತೆಯ ಅಳತೆಯಲ್ಲ.",
        "voice_title": "🔊 ಹೂವಿನ ಆರೋಗ್ಯ ಧ್ವನಿ ಸಹಾಯಕ",
        "explanation": "📝 ವಿವರಣೆ",
        "listen": "🎧 ವಿವರಣೆಯನ್ನು ಆಲಿಸಿ",
        "voice_unavailable": "ಧ್ವನಿ ವಿವರಣೆ ಪ್ರಸ್ತುತ ಲಭ್ಯವಿಲ್ಲ.",
        "history_title": "📋 ವಿಶ್ಲೇಷಣೆ ಇತಿಹಾಸ",
        "history_description": "ಹಿಂದೆ ವಿಶ್ಲೇಷಿಸಿದ ಗುಲಾಬಿಯ ಚಿತ್ರಗಳು ಮತ್ತು ಅವುಗಳ AI ಆರೋಗ್ಯ ವರದಿಗಳು.",
        "total_images": "ವಿಶ್ಲೇಷಿಸಿದ ಒಟ್ಟು ಚಿತ್ರಗಳು",
        "history_empty": "🌸 ಇನ್ನೂ ಯಾವುದೇ ವಿಶ್ಲೇಷಣೆ ದಾಖಲೆಗಳಿಲ್ಲ. ನಿಮ್ಮ ಮೊದಲ ಗುಲಾಬಿಯನ್ನು ವಿಶ್ಲೇಷಿಸಿ.",
        "defect": "ಹಾನಿ ಪತ್ತೆಯಾಗಿದೆ",
        "healthy_flower": "ಆರೋಗ್ಯಕರ ಹೂವು",
        "uncertain_result": "ಖಚಿತವಿಲ್ಲದ ಫಲಿತಾಂಶ",
        "clear_history": "🗑️ ವಿಶ್ಲೇಷಣೆ ಇತಿಹಾಸವನ್ನು ಅಳಿಸಿ",
        "history_cleared": "ವಿಶ್ಲೇಷಣೆ ಇತಿಹಾಸವನ್ನು ಯಶಸ್ವಿಯಾಗಿ ಅಳಿಸಲಾಗಿದೆ.",
        "footer_title": "ಬುದ್ಧಿವಂತ ಗುಲಾಬಿ ಆರೋಗ್ಯ ಮೇಲ್ವಿಚಾರಣಾ ವ್ಯವಸ್ಥೆ",
        "footer_subtitle": "ಸ್ಮಾರ್ಟ್ ಕೃಷಿ • ಕೃತಕ ಬುದ್ಧಿಮತ್ತೆ • ಚಿತ್ರ ಸಂಸ್ಕರಣೆ",
        "footer_tagline": "ಬುದ್ಧಿವಂತ ತಂತ್ರಜ್ಞಾನದ ಮೂಲಕ ಆರೋಗ್ಯಕರ ಗುಲಾಬಿಗಳ ಬೆಳವಣಿಗೆ.",
        "percentage_caption": "ಆಯ್ಕೆಮಾಡಿದ ಪ್ರದೇಶದಲ್ಲಿರುವ ಕಂದು ಬಣ್ಣದ ಪಿಕ್ಸೆಲ್‌ಗಳ ಶೇಕಡಾವಾರು.",
        "dimension_caption": "ಚಿತ್ರದ ಆಯಾಮಗಳು",
        "error": "ವಿಶ್ಲೇಷಣೆ ವಿಫಲವಾಗಿದೆ."
    }
}


# =========================================================
# 3. HELPER FUNCTIONS
# =========================================================

def safe_confidence(value):
    """
    Safely convert model confidence into a percentage.

    Supports:
    0.95  -> 95.0
    95    -> 95.0
    None  -> None
    """

    if value is None:
        return None

    try:
        value = float(value)
    except (TypeError, ValueError):
        return None

    if not np.isfinite(value):
        return None

    # Convert decimal confidence to percentage.
    if 0 <= value <= 1:
        value = value * 100

    return round(max(0.0, min(value, 100.0)), 2)


def display_confidence(value):
    """Return a readable confidence string."""

    if value is None:
        return "Unavailable"

    return f"{value:.2f}%"


def safe_text(value, default="Not available"):
    """Avoid displaying None as a prediction."""

    if value is None:
        return default

    value = str(value).strip()

    if not value:
        return default

    return value


# =========================================================
# 4. SESSION STATE
# =========================================================

if "history" not in st.session_state:
    st.session_state.history = []

if "last_analysis" not in st.session_state:
    st.session_state.last_analysis = None


# =========================================================
# 5. LANGUAGE SELECTOR - RADIO BUTTONS
# =========================================================

st.markdown("""
<style>
.language-radio div[role="radiogroup"] {
    display: flex;
    flex-direction: row;
    gap: 18px;
    align-items: center;
    flex-wrap: wrap;
}

.language-radio div[role="radiogroup"] label {
    background-color: #E8F0E5;
    border: 1px solid #A8BDA5;
    border-radius: 12px;
    padding: 9px 22px;
    color: #28563A !important;
    font-weight: 700;
}

.language-radio div[role="radiogroup"] label:hover {
    background-color: #D5E7D2;
}

.language-radio div[role="radiogroup"] label p {
    color: #28563A !important;
}
</style>
""", unsafe_allow_html=True)

st.markdown(
    '<div class="language-radio">',
    unsafe_allow_html=True
)

language_choice = st.radio(
    "🌐 Choose Interface Language / ಇಂಟರ್ಫೇಸ್ ಭಾಷೆ",
    ["English", "ಕನ್ನಡ"],
    horizontal=True,
    key="interface_language"
)

st.markdown("</div>", unsafe_allow_html=True)

t = TRANSLATIONS[language_choice]


# =========================================================
# 6. CUSTOM CSS
# =========================================================

st.markdown("""
<style>

.stApp {
    background-color: #F7F6F0;
    color: #253D2D;
}

.block-container {
    max-width: 1350px;
    padding-top: 1.5rem;
    padding-bottom: 3rem;
}

h1, h2, h3 {
    color: #214A32 !important;
    font-family: 'Trebuchet MS', sans-serif;
    font-weight: 800;
}

p, label {
    color: #465C4A;
}

.stButton > button {
    background: linear-gradient(120deg, #285B3A, #3F7950);
    color: white;
    border: none;
    border-radius: 13px;
    padding: 0.75rem 1.3rem;
    font-weight: 700;
    min-height: 45px;
}

.stButton > button:hover {
    background: #19472D;
    color: white;
}

[data-testid="stFileUploader"] {
    background: #FFFFFF;
    border: 1px dashed #9CB49A;
    border-radius: 18px;
    padding: 20px;
}

[data-testid="stFileUploader"] section {
    background: #F8FAF6;
    border-radius: 12px;
}

[data-testid="stFileUploader"] section,
[data-testid="stFileUploader"] section small,
[data-testid="stFileUploader"] section span {
    color: #34563D !important;
}

[data-testid="stFileUploader"] button {
    background: #E7F0E4 !important;
    color: #285B3A !important;
    border: 1px solid #AFC5A9 !important;
    border-radius: 10px !important;
    font-weight: 700 !important;
}

[data-testid="stCameraInput"] {
    background: white;
    border: 1px solid #E1E9DE;
    border-radius: 18px;
    padding: 15px;
}

[data-testid="stImage"] img {
    border-radius: 15px;
}

[data-testid="stMetric"] {
    background: #FFFFFF;
    border: 1px solid #E1E9DE;
    border-radius: 17px;
    padding: 18px;
    box-shadow: 0 5px 18px rgba(35,70,40,0.045);
}

[data-testid="stMetricLabel"] {
    color: #647968;
    font-weight: 600;
}

[data-testid="stMetricValue"] {
    color: #245638;
    font-weight: 800;
}

.stAlert {
    border-radius: 14px;
}

hr {
    border-color: #E0E8DC;
}

#MainMenu {
    visibility: hidden;
}

footer {
    visibility: hidden;
}

</style>
""", unsafe_allow_html=True)


# =========================================================
# 7. HERO HEADER
# =========================================================

st.html(f"""
<div style="
    background: linear-gradient(125deg, #153D29, #477B50);
    border-radius: 26px;
    padding: 48px 25px;
    text-align: center;
    margin: 10px 0 30px 0;
">

    <div style="
        color: #D6E8D5;
        font-size: 12px;
        font-weight: bold;
        letter-spacing: 4px;
        margin-bottom: 20px;
    ">
        {t["banner"]}
    </div>

    <h1 style="
        color: #FFFFFF !important;
        font-size: 48px;
        font-weight: 900;
        letter-spacing: 3px;
        margin: 10px 0;
    ">
        🌹 PUSHPARAKSHA
    </h1>

    <p style="
        color: #F0F5EC;
        font-size: 19px;
        margin: 12px 0;
    ">
        {t["tagline"]}
    </p>

    <div style="
        color: #D8E9D7;
        font-size: 13px;
        margin-top: 20px;
    ">
        {t["subtitle"]}
    </div>

</div>
""")


# =========================================================
# 8. FLOWER IMAGE ANALYSIS FUNCTION
# =========================================================

def analyse_flower(image_bytes):

    image = Image.open(
        BytesIO(image_bytes)
    ).convert("RGB")

    original_dimensions = (
        image.height,
        image.width,
        3
    )

    image_array = np.array(image)

    max_dimension = 800

    height, width = image_array.shape[:2]

    if max(height, width) > max_dimension:

        scale = max_dimension / max(height, width)

        new_width = max(2, int(width * scale))
        new_height = max(2, int(height * scale))

        image_array = cv2.resize(
            image_array,
            (new_width, new_height)
        )

    image_bgr = cv2.cvtColor(
        image_array,
        cv2.COLOR_RGB2BGR
    )

    height, width = image_bgr.shape[:2]
    total_pixels = height * width

    # GrabCut segmentation

    flower_mask = np.zeros(
        (height, width),
        dtype=np.uint8
    )

    grabcut_success = False

    try:

        grabcut_mask = np.zeros(
            (height, width),
            dtype=np.uint8
        )

        margin_x = max(1, int(width * 0.05))
        margin_y = max(1, int(height * 0.05))

        rect_width = width - 2 * margin_x
        rect_height = height - 2 * margin_y

        if rect_width > 1 and rect_height > 1:

            rectangle = (
                margin_x,
                margin_y,
                rect_width,
                rect_height
            )

            background_model = np.zeros(
                (1, 65),
                np.float64
            )

            foreground_model = np.zeros(
                (1, 65),
                np.float64
            )

            cv2.grabCut(
                image_bgr,
                grabcut_mask,
                rectangle,
                background_model,
                foreground_model,
                5,
                cv2.GC_INIT_WITH_RECT
            )

            flower_mask = np.where(
                (grabcut_mask == cv2.GC_FGD) |
                (grabcut_mask == cv2.GC_PR_FGD),
                255,
                0
            ).astype(np.uint8)

            flower_pixels = cv2.countNonZero(
                flower_mask
            )

            if (
                flower_pixels > total_pixels * 0.05
                and flower_pixels < total_pixels * 0.95
            ):
                grabcut_success = True

    except cv2.error:
        grabcut_success = False

    if grabcut_success:

        segmentation_method = "GrabCut"

    else:

        # Fallback central region

        center = (
            width // 2,
            height // 2
        )

        axes = (
            max(1, int(width * 0.42)),
            max(1, int(height * 0.42))
        )

        flower_mask = np.zeros(
            (height, width),
            dtype=np.uint8
        )

        cv2.ellipse(
            flower_mask,
            center,
            axes,
            0,
            0,
            360,
            255,
            -1
        )

        segmentation_method = "Central Region Fallback"

    # Brown colour detection

    hsv = cv2.cvtColor(
        image_bgr,
        cv2.COLOR_BGR2HSV
    )

    lower_brown = np.array(
        [0, 40, 20],
        dtype=np.uint8
    )

    upper_brown = np.array(
        [35, 255, 220],
        dtype=np.uint8
    )

    brown_mask = cv2.inRange(
        hsv,
        lower_brown,
        upper_brown
    )

    kernel = np.ones(
        (3, 3),
        np.uint8
    )

    brown_mask = cv2.morphologyEx(
        brown_mask,
        cv2.MORPH_OPEN,
        kernel
    )

    affected_mask = cv2.bitwise_and(
        brown_mask,
        flower_mask
    )

    flower_pixels = cv2.countNonZero(
        flower_mask
    )

    affected_pixels = cv2.countNonZero(
        affected_mask
    )

    if flower_pixels > 0:

        defect_percentage = round(
            (affected_pixels / flower_pixels) * 100,
            2
        )

        processing_status = "Successful"

    else:

        defect_percentage = None
        processing_status = "No valid region detected"

    return {
        "percentage": defect_percentage,
        "dimensions": original_dimensions,
        "affected_mask": affected_mask,
        "flower_mask": flower_mask,
        "processing_status": processing_status,
        "segmentation_method": segmentation_method
    }


# =========================================================
# 9. NAVIGATION
# =========================================================

st.markdown(
    f"""
    <div style="
        color: #789078;
        font-size: 12px;
        font-weight: 800;
        letter-spacing: 3px;
        margin: 10px 0;
    ">
        {t["explore"]}
    </div>
    """,
    unsafe_allow_html=True
)

page_options = [
    t["analysis_page"],
    t["history_page"]
]

page = st.radio(
    "Navigation",
    page_options,
    horizontal=True,
    label_visibility="collapsed",
    key="navigation_" + language_choice
)

st.write("")


# =========================================================
# 10. FLOWER ANALYSIS PAGE
# =========================================================

if page == t["analysis_page"]:

    st.markdown(
        "## " + t["analysis_title"]
    )

    st.write(
        t["analysis_description"]
    )

    # Voice language

    st.markdown(
        "### " + t["voice_language"]
    )

    st.caption(
        t["choose_voice"]
    )

    voice_option = st.radio(
        "Voice",
        ["English", "ಕನ್ನಡ"],
        horizontal=True,
        index=0 if language_choice == "English" else 1,
        label_visibility="collapsed",
        key="voice_" + language_choice
    )

    voice_code = (
        "en" if voice_option == "English" else "kn"
    )

    st.write("")

    # Image source

    source_options = [
        t["upload_option"],
        t["camera_option"]
    ]

    option = st.radio(
        t["image_source"],
        source_options,
        horizontal=True,
        key="source_" + language_choice
    )

    uploaded_file = None

    with st.container(border=True):

        if option == t["upload_option"]:

            st.markdown(
                "### " + t["upload_title"]
            )

            st.caption(
                t["upload_help"]
            )

            uploaded_file = st.file_uploader(
                t["upload_label"],
                type=["jpg", "jpeg", "png"],
                label_visibility="collapsed",
                key="uploader_" + language_choice
            )

        else:

            st.markdown(
                "### " + t["camera_title"]
            )

            st.caption(
                t["camera_help"]
            )

            uploaded_file = st.camera_input(
                t["camera_label"],
                label_visibility="collapsed",
                key="camera_" + language_choice
            )

    # Display selected image

    if uploaded_file is not None:

        image_bytes = uploaded_file.getvalue()

        image_hash = hashlib.md5(
            image_bytes
        ).hexdigest()

        left, right = st.columns(
            [1, 1.3],
            gap="large"
        )

        with left:

            st.markdown(
                "### " + t["selected_photo"]
            )

            st.image(
                image_bytes,
                use_container_width=True
            )

        with right:

            st.markdown(
                "### " + t["ready"]
            )

            st.write(
                t["ready_description"]
            )

            st.info(
                t["analysis_info"]
            )

            analyse_button = st.button(
                t["analyse_button"],
                type="primary",
                use_container_width=True,
                key="analyse_" + language_choice
            )

        # Run analysis

        if analyse_button:

            try:

                with st.spinner(t["analysing"]):

                    pil_image = Image.open(
                        BytesIO(image_bytes)
                    ).convert("RGB")

                    model_result = predict_flower(
                        pil_image
                    )

                    if not isinstance(model_result, dict):
                        raise ValueError(
                            "predict_flower() must return a dictionary."
                        )

                    image_analysis = analyse_flower(
                        image_bytes
                    )

                    # -------------------------------------------------
                    # FIX: SAFE MODEL OUTPUT HANDLING
                    # -------------------------------------------------

                    condition = safe_text(
                        model_result.get("health_prediction"),
                        "Uncertain"
                    )

                    health_confidence = safe_confidence(
                        model_result.get("health_confidence")
                    )

                    disease_prediction = safe_text(
                        model_result.get("disease_prediction"),
                        "Not available"
                    )

                    # This value may be None. Do not call float(None).
                    disease_confidence = safe_confidence(
                        model_result.get("disease_confidence")
                    )

                    disease_result = safe_text(
                        model_result.get("disease_result"),
                        "Uncertain"
                    )

                    # -------------------------------------------------
                    # VOICE GENERATION
                    # -------------------------------------------------

                    voice_message = None
                    voice_audio = None

                    try:

                        voice_message, voice_audio = get_voice_result(
                            prediction_result=model_result,
                            language=voice_code
                        )

                    except Exception as voice_error:

                        st.warning(
                            "Voice generation error: "
                            + str(voice_error)
                        )

                filename = getattr(
                    uploaded_file,
                    "name",
                    "Camera Image"
                )

                result_data = {
                    "image_hash": image_hash,
                    "image": image_bytes,
                    "filename": filename,

                    "condition": condition,
                    "health_confidence": health_confidence,

                    "disease_prediction": disease_prediction,
                    "disease_confidence": disease_confidence,
                    "disease_result": disease_result,

                    "percentage": image_analysis["percentage"],
                    "dimensions": image_analysis["dimensions"],

                    "flower_mask": image_analysis["flower_mask"],
                    "affected_mask": image_analysis["affected_mask"],

                    "processing_status": image_analysis["processing_status"],
                    "segmentation_method": image_analysis["segmentation_method"],

                    "voice_message": voice_message,
                    "voice_audio": voice_audio
                }

                st.session_state.last_analysis = result_data

                st.session_state.history.append({
                    "image": image_bytes,
                    "filename": filename,
                    "condition": condition,
                    "health_confidence": health_confidence,
                    "percentage": image_analysis["percentage"],
                    "dimensions": image_analysis["dimensions"],
                    "disease_prediction": disease_prediction,
                    "disease_confidence": disease_confidence,
                    "disease_result": disease_result
                })

            except Exception as e:

                st.error(t["error"])
                st.exception(e)

        # -------------------------------------------------
        # DISPLAY SAVED RESULTS
        # -------------------------------------------------

        result = st.session_state.last_analysis

        if (
            result is not None
            and result["image_hash"] == image_hash
        ):

            st.success(
                t["complete"]
            )

            st.divider()

            st.markdown(
                "## " + t["health_results"]
            )

            condition = result["condition"]

            if condition.lower() == "defect":

                st.error(
                    t["defect_detected"]
                )

            elif condition.lower() == "healthy":

                st.success(
                    t["healthy"]
                )

            else:

                st.warning(
                    t["uncertain"]
                )

            col1, col2 = st.columns(2)

            with col1:

                st.metric(
                    t["health_confidence"],
                    display_confidence(
                        result["health_confidence"]
                    )
                )

            with col2:

                if result["percentage"] is not None:

                    st.metric(
                        t["defect_percentage"],
                        f"{result['percentage']:.2f}%"
                    )

                else:

                    st.metric(
                        t["defect_percentage"],
                        t["unavailable"]
                    )

            if result["percentage"] is not None:

                st.progress(
                    min(
                        max(result["percentage"] / 100, 0.0),
                        1.0
                    )
                )

                st.caption(
                    t["percentage_caption"]
                )

            # -------------------------------------------------
            # DISEASE ANALYSIS
            # -------------------------------------------------

            if condition.lower() == "defect":

                st.divider()

                st.markdown(
                    "## " + t["disease_title"]
                )

                disease_col1, disease_col2 = st.columns(2)

                with disease_col1:

                    st.markdown(
                        "**" + t["prediction"] + "**"
                    )

                    st.subheader(
                        result["disease_prediction"]
                    )

                with disease_col2:

                    st.metric(
                        t["disease_confidence"],
                        display_confidence(
                            result["disease_confidence"]
                        )
                    )

                if result["disease_result"].lower() == "uncertain":

                    st.warning(
                        t["uncertain_disease"]
                    )

                else:

                    st.info(
                        t["model_result"]
                        + result["disease_result"]
                    )

            # -------------------------------------------------
            # IMAGE INFORMATION
            # -------------------------------------------------

            st.divider()

            st.markdown(
                "## " + t["image_info"]
            )

            dimensions = result["dimensions"]

            info1, info2, info3 = st.columns(3)

            info1.metric(
                t["image_height"],
                f"{dimensions[0]} px"
            )

            info2.metric(
                t["image_width"],
                f"{dimensions[1]} px"
            )

            info3.metric(
                t["channels"],
                dimensions[2]
            )

            # -------------------------------------------------
            # IMAGE PROCESSING
            # -------------------------------------------------

            st.divider()

            st.markdown(
                "## " + t["processing_title"]
            )

            st.info(
                t["segmentation"]
                + result["segmentation_method"]
            )

            if result["processing_status"] == "Successful":

                st.success(
                    t["processing_success"]
                )

                image_col, mask1, mask2 = st.columns(3)

                with image_col:

                    st.markdown(
                        "**" + t["original_flower"] + "**"
                    )

                    st.image(
                        result["image"],
                        caption=t["uploaded_rose"],
                        width=180
                    )

                with mask1:

                    st.markdown(
                        "**" + t["flower_mask"] + "**"
                    )

                    st.image(
                        result["flower_mask"],
                        caption=t["selected_region"],
                        clamp=True,
                        width=180
                    )

                with mask2:

                    st.markdown(
                        "**" + t["affected_mask"] + "**"
                    )

                    st.image(
                        result["affected_mask"],
                        caption=t["brown_regions"],
                        clamp=True,
                        width=180
                    )

            else:

                st.warning(
                    t["processing_failed"]
                )

            st.caption(
                t["defect_explanation"]
            )

            # -------------------------------------------------
            # VOICE ASSISTANT
            # -------------------------------------------------

            st.divider()

            st.markdown(
                "## " + t["voice_title"]
            )

            if result["voice_message"] is not None:

                st.markdown(
                    "### " + t["explanation"]
                )

                st.write(
                    result["voice_message"]
                )

                if result["voice_audio"] is not None:

                    st.markdown(
                        "### " + t["listen"]
                    )

                    st.audio(
                        result["voice_audio"],
                        format="audio/mp3"
                    )

            else:

                st.warning(
                    t["voice_unavailable"]
                )

    else:

        st.info(
            t["upload_first"]
        )


# =========================================================
# 11. ANALYSIS HISTORY
# =========================================================

elif page == t["history_page"]:

    st.markdown(
        "## " + t["history_title"]
    )

    st.write(
        t["history_description"]
    )

    history = st.session_state.history

    if len(history) == 0:

        st.info(
            t["history_empty"]
        )

    else:

        st.metric(
            t["total_images"],
            len(history)
        )

        st.divider()

        for i, item in enumerate(reversed(history)):

            with st.container(border=True):

                st.markdown(
                    f"### 🌹 {t['history_title']} {len(history) - i}"
                )

                st.caption(
                    item["filename"]
                )

                image_col, result_col = st.columns(
                    [1, 1.5],
                    gap="large"
                )

                with image_col:

                    st.image(
                        item["image"],
                        use_container_width=True
                    )

                with result_col:

                    if item["condition"].lower() == "defect":

                        st.error(
                            t["defect"]
                        )

                    elif item["condition"].lower() == "healthy":

                        st.success(
                            t["healthy_flower"]
                        )

                    else:

                        st.warning(
                            t["uncertain_result"]
                        )

                    st.metric(
                        t["health_confidence"],
                        display_confidence(
                            item["health_confidence"]
                        )
                    )

                    if item["percentage"] is not None:

                        st.write(
                            f"**{t['defect_percentage']}: "
                            f"{item['percentage']:.2f}%**"
                        )

                    else:

                        st.write(
                            f"**{t['defect_percentage']}: "
                            f"{t['unavailable']}**"
                        )

                    st.write(
                        f"**{t['dimension_caption']}: "
                        f"{item['dimensions'][1]} × "
                        f"{item['dimensions'][0]} pixels**"
                    )

                    if item["condition"].lower() == "defect":

                        st.write(
                            f"**{t['prediction']}: "
                            f"{item['disease_prediction']}**"
                        )

                        st.write(
                            f"**{t['disease_confidence']}: "
                            f"{display_confidence(item['disease_confidence'])}**"
                        )

        st.write("")

        if st.button(
            t["clear_history"],
            type="secondary"
        ):

            st.session_state.history = []
            st.session_state.last_analysis = None

            st.success(
                t["history_cleared"]
            )

            st.rerun()


# =========================================================
# 12. FOOTER
# =========================================================

st.html(f"""
<div style="
    text-align: center;
    padding: 35px 10px 20px;
    color: #7A897B;
    line-height: 2;
">

    <div style="
        color: #315D3C;
        font-size: 26px;
        font-weight: 900;
        letter-spacing: 3px;
    ">
        🌹 PUSHPARAKSHA
    </div>

    <div>
        {t["footer_title"]}
    </div>

    <div>
        {t["footer_subtitle"]}
    </div>

    <div style="font-size: 12px;">
        {t["footer_tagline"]}
    </div>

</div>
""")
