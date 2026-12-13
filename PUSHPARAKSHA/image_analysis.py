
from pathlib import Path
import cv2
import numpy as np

# --------------------------------
# 1. CAPTURE OR LOAD A ROSE IMAGE
# --------------------------------

print("🌸 PUSHPARAKSHA - ROSE ANALYSIS")
print("1. Capture image using camera")
print("2. Select image from computer")

choice = input("Enter your choice (1 or 2): ")

image = None

if choice == "1":
    camera = cv2.VideoCapture(0)

    if not camera.isOpened():
        print("Camera could not be opened.")
        exit()

    print("Press SPACE to capture the rose.")
    print("Press ESC to cancel.")

    while True:
        success, frame = camera.read()

        if not success:
            print("Could not capture image.")
            break

        cv2.imshow("Capture Rose", frame)
        key = cv2.waitKey(1)

        if key == 32:  # SPACE
            image = frame.copy()
            break

        elif key == 27:  # ESC
            break

    camera.release()
    cv2.destroyAllWindows()

elif choice == "2":
    from tkinter import Tk, filedialog

    root = Tk()
    root.withdraw()

    image_path = filedialog.askopenfilename(
        title="Select Rose Image",
        filetypes=[("Image files", "*.jpg *.jpeg *.png")]
    )

    root.destroy()

    if image_path:
        image = cv2.imread(image_path)

else:
    print("Invalid choice.")

if image is None:
    print("No image selected or captured.")
    exit()


# --------------------------------
# 2. DISPLAY IMAGE DIMENSIONS
# --------------------------------

height, width, channels = image.shape

print("\nIMAGE DIMENSIONS")
print("----------------")
print("Height:", height, "pixels")
print("Width:", width, "pixels")
print("Channels:", channels)
print("Total pixels:", height * width)


# --------------------------------
# 3. SELECT THE ROSE REGION
# --------------------------------

print("\nDraw a rectangle around the rose.")
print("Keep the rectangle as close to the flower as possible.")

x, y, w, h = cv2.selectROI(
    "Select Rose Region",
    image,
    showCrosshair=True,
    fromCenter=False
)

cv2.destroyAllWindows()

if w == 0 or h == 0:
    print("No rose region selected.")
    exit()

rose = image[y:y+h, x:x+w]


# --------------------------------
# 4. DETECT BROWN/DARK REGIONS
# --------------------------------

hsv = cv2.cvtColor(rose, cv2.COLOR_BGR2HSV)

lower_brown = np.array([5, 40, 20])
upper_brown = np.array([30, 255, 200])

defect_mask = cv2.inRange(
    hsv,
    lower_brown,
    upper_brown
)

# --------------------------------
# 5. CALCULATE ESTIMATED PERCENTAGE
# --------------------------------

total_pixels = rose.shape[0] * rose.shape[1]
affected_pixels = cv2.countNonZero(defect_mask)

affected_percentage = (
    affected_pixels / total_pixels
) * 100


# --------------------------------
# 6. PROVISIONAL HEALTH CLASSIFICATION
# --------------------------------

# This is a temporary threshold for demonstration.
# It is NOT a trained AI prediction.

if affected_percentage >= 5:
    result = "AFFECTED"
else:
    result = "HEALTHY"


# --------------------------------
# 7. DISPLAY RESULTS
# --------------------------------

print("\n🌹 ROSE ANALYSIS RESULT")
print("----------------------")
print("Flower condition:", result)

if result == "AFFECTED":
    print(
        "Estimated affected percentage:",
        round(affected_percentage, 2), "%"
    )
else:
    print("Affected percentage: Not reported for healthy rose.")

print("Selected rose region dimensions:")
print("Height:", h, "pixels")
print("Width:", w, "pixels")


# --------------------------------
# 8. SHOW IMAGES
# --------------------------------

cv2.imshow(
    "Original Rose",
    cv2.resize(image, (800, 600))
)

cv2.imshow(
    "Selected Rose Region",
    cv2.resize(rose, (600, 600))
)

cv2.imshow(
    "Estimated Affected Regions",
    cv2.resize(defect_mask, (600, 600))
)

cv2.waitKey(0)
cv2.destroyAllWindows()
