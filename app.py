# ===============================
# STREAMLIT + WEBCAM DETECTION
# ===============================

import streamlit as st
from ultralytics import YOLO
import cv2
from PIL import Image
import tempfile

st.set_page_config(page_title="YOLO Detection", layout="wide")

st.title("🚗 Object Detection App (Image + Webcam)")

# Load model
@st.cache_resource
def load_model():
    return YOLO("best_model.pt")

model = load_model()

# Sidebar options
mode = st.sidebar.selectbox("Choose Mode", ["Image", "Webcam"])

# ===============================
# 📸 IMAGE MODE
# ===============================
if mode == "Image":
    uploaded_file = st.file_uploader("Upload Image", type=["jpg", "jpeg", "png"])

    if uploaded_file:
        image = Image.open(uploaded_file)

        col1, col2 = st.columns(2)

        with col1:
            st.image(image, caption="Original", use_container_width=True)

        # Save temp
        with tempfile.NamedTemporaryFile(delete=False, suffix=".jpg") as tmp:
            image.save(tmp.name)
            temp_path = tmp.name

        results = model.predict(temp_path, conf=0.5, iou=0.5)
        result_img = results[0].plot()

        with col2:
            st.image(result_img, caption="Detected", use_container_width=True)

# ===============================
# 🎥 WEBCAM MODE
# ===============================
elif mode == "Webcam":

    st.write("Click start to begin webcam detection")

    run = st.checkbox("Start Webcam")

    FRAME_WINDOW = st.image([])

    cap = cv2.VideoCapture(0)

    while run:
        ret, frame = cap.read()
        if not ret:
            st.error("Failed to access webcam")
            break

        # YOLO prediction
        results = model.predict(frame, conf=0.5, iou=0.5)

        annotated_frame = results[0].plot()

        FRAME_WINDOW.image(annotated_frame, channels="BGR")

    cap.release()