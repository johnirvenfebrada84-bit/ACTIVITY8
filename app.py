import streamlit as st
from ultralytics import YOLO
import cv2
import numpy as np
import os

# Page configuration
st.set_page_config(page_title="Butterfly Detector", layout="wide")

st.title("🦋 Butterfly Detection App")
st.write("Upload an image to detect butterflies.")

# Sidebar
st.sidebar.header("Settings")
confidence_threshold = st.sidebar.slider("Confidence Threshold", 0.0, 1.0, 0.25, 0.05)

# Load Model
# It looks for 'best_model.pt' in the same folder
model_path = 'best_model.pt'

if not os.path.exists(model_path):
    st.error("Model not found! Please run 'train.py' first.")
    model = None
else:
    model = YOLO(model_path)

# File Uploader
uploaded_file = st.file_uploader("Choose an image...", type=["jpg", "jpeg", "png"])

if uploaded_file is not None and model is not None:
    # Read image
    file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
    opencv_image = cv2.imdecode(file_bytes, 1)

    if opencv_image is None:
        st.error("Could not read image.")
    else:
        # Predict
        results = model.predict(opencv_image, conf=confidence_threshold)
        
        # Plot results
        annotated_frame = results[0].plot(line_width=2, font_size=1)
        annotated_frame_rgb = cv2.cvtColor(annotated_frame, cv2.COLOR_BGR2RGB)

        # Display
        st.image(annotated_frame_rgb, channels="RGB", caption="Detected Butterflies")
        
        # Details
        with st.expander("Detection Details"):
            if len(results[0].boxes) > 0:
                for box in results[0].boxes:
                    cls_id = int(box.cls[0])
                    class_name = model.names[cls_id]
                    conf = float(box.conf[0])
                    st.write(f"**Class:** {class_name} | **Confidence:** {conf:.2f}")
            else:
                st.warning("No butterflies detected.")