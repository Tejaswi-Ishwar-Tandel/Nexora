
import streamlit as st
import cv2
import numpy as np
from PIL import Image
from io import BytesIO

st.set_page_config(
    page_title="PUSHPARAKSHA",
    page_icon="🌸",
    layout="wide"
)

# Initialize history
if "history" not in st.session_state:
    st.session_state["history"] = []


# Flower analysis function

def analyse_flower(image_bytes):

    pil_image = Image.open(
        BytesIO(image_bytes)
    ).convert("RGB")

    original_image = np.array(pil_image)

    original_height, original_width, channels = original_image.shape
    dimensions = (original_height, original_width, channels)

    # Resize image for faster processing
    max_size = 800

    scale = min(
        1,
        max_size / max(original_height, original_width)
    )

    new_width = int(original_width * scale)
    new_height = int(original_height * scale)

    image = cv2.resize(
        original_image,
        (new_width, new_height)
    )

    image_bgr = cv2.cvtColor(
        image,
        cv2.COLOR_RGB2BGR
    )

    height, width = image.shape[:2]

    grabcut_mask = np.zeros(
        (height, width),
        np.uint8
    )

    rectangle = (
        int(width * 0.08),
        int(height * 0.08),
        int(width * 0.84),
        int(height * 0.84)
    )

    background_model = np.zeros((1, 65), np.float64)
    foreground_model = np.zeros((1, 65), np.float64)

    # Faster flower segmentation
    cv2.grabCut(
        image_bgr,
        grabcut_mask,
        rectangle,
        background_model,
        foreground_model,
        2,
        cv2.GC_INIT_WITH_RECT
    )

    flower_mask = np.where(
        (grabcut_mask == cv2.GC_FGD) |
        (grabcut_mask == cv2.GC_PR_FGD),
        255,
        0
    ).astype("uint8")

    hsv = cv2.cvtColor(
        image,
        cv2.COLOR_RGB2HSV
    )

    lower_brown = np.array([0, 40, 20])
    upper_brown = np.array([35, 255, 220])

    brown_mask = cv2.inRange(
        hsv,
        lower_brown,
        upper_brown
    )

    affected_mask = cv2.bitwise_and(
        brown_mask,
        flower_mask
    )

    flower_pixels = cv2.countNonZero(flower_mask)
    affected_pixels = cv2.countNonZero(affected_mask)

    if flower_pixels > 0:
        percentage = (
            affected_pixels / flower_pixels
        ) * 100
    else:
        percentage = 0

    condition = "Affected" if percentage >= 5 else "Healthy"

    return condition, percentage, dimensions, affected_mask, flower_mask



# Main application
st.title("🌸 PUSHPARAKSHA")
st.subheader("AI-Based Flower Health Detection")
st.caption("Smart Flower Care, Better Farmer Future.")

st.divider()

page = st.radio(
    "Navigate",
    ["Flower Analysis", "Analysis History"],
    horizontal=True
)


# Flower Analysis page
if page == "Flower Analysis":

    st.header("Flower Health Analysis")

    option = st.radio(
        "Select image source:",
        ["Upload Image", "Use Camera"],
        horizontal=True
    )

    if option == "Upload Image":
        uploaded_file = st.file_uploader(
            "Upload flower photograph",
            type=["jpg", "jpeg", "png"]
        )
    else:
        uploaded_file = st.camera_input("Capture flower")

    if uploaded_file is not None:

        image_bytes = uploaded_file.getvalue()

        st.image(
            image_bytes,
            caption="Selected Rose",
            width=350
        )

        if st.button("Analyse Flower 🌸", type="primary"):

            try:
                with st.spinner("Analysing your rose..."):

                    condition, percentage, dimensions, affected_mask, flower_mask = analyse_flower(
                        image_bytes
                    )

                filename = getattr(
                    uploaded_file,
                    "name",
                    "Camera Image"
                )

                st.session_state["history"].append({
                    "image": image_bytes,
                    "filename": filename,
                    "condition": condition,
                    "percentage": percentage,
                    "dimensions": dimensions
                })

                st.success("Flower analysis completed!")

                st.subheader("Analysis Results")

                
                if condition == "Affected":
                    st.error("Flower Condition: Affected")
                else:
                    st.success("Flower Condition: Healthy")

                    st.metric(
                    "Estimated Defect Percentage",
                    f"{percentage:.2f}%"
                
                )


                st.write("Image dimensions:")
                st.write(f"Height: {dimensions[0]} pixels")
                st.write(f"Width: {dimensions[1]} pixels")
                st.write(f"Channels: {dimensions[2]}")

                st.subheader("Detected Flower Region")
                st.image(
                    flower_mask,
                    caption="Flower segmentation mask",
                    clamp=True,
                    width=350
                )

                st.subheader("Affected Region Mask")
                st.image(
                    affected_mask,
                    caption="Detected brown/dark regions inside flower",
                    clamp=True,
                    width=350
                )

                st.warning(
                    "This is an experimental colour-based estimate. "
                    "It is not a validated disease measurement. "
                    "Segmentation and background errors may affect results."
                )

            except Exception as e:
                st.error("Analysis failed.")
                st.exception(e)

    else:
        st.info("Please upload or capture a rose photograph.")


# Analysis History page
elif page == "Analysis History":

    st.header("📋 Previous Flower Analyses")

    history = st.session_state["history"]

    if len(history) == 0:

        st.info("No flower analysis history available yet.")

    else:

        st.write("Total images analysed:", len(history))

        for i, item in enumerate(reversed(history)):

            st.divider()

            st.write(f"Flower Image {len(history) - i}")
            st.caption(item["filename"])

            st.image(
                item["image"],
                width=250
            )

            st.write("Condition:", item["condition"])

            if item["condition"] == "Affected":
                st.write(
                    f"Estimated affected percentage: "
                    f"{item['percentage']:.2f}%"
                )

            st.write(
                f"Dimensions: {item['dimensions'][1]} × "
                f"{item['dimensions'][0]} pixels"
            )

        if st.button("Clear History"):

            st.session_state["history"] = []

            st.success("Analysis history cleared!")
            st.rerun()
