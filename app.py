import streamlit as st
from ultralytics import YOLO
from PIL import Image
import torch

# Load trained YOLO classification model
MODEL_PATH = "runs/classify/train/weights/best.pt"
model = YOLO(MODEL_PATH)

st.set_page_config(page_title="Paddy Leaf Classifier", layout="centered")

# Title
st.title("🌾 Paddy Leaf Classification App")
st.write("Upload a paddy leaf image, and the model will classify it into the correct category.")

# File uploader
uploaded_file = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    # Display image
    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, caption="Uploaded Image", use_container_width=True)


    # Run prediction
    st.write("🔎 Running classification...")
    results = model.predict(image, verbose=False)

    # Extract top1 prediction
    probs = results[0].probs
    class_id = probs.top1
    confidence = float(probs.top1conf)
    class_name = model.names[class_id]

    # Display results
    st.success(f"✅ Predicted Class: **{class_name}** with Confidence: **{confidence:.4f}**")

    # Show top-5 predictions
    st.subheader("🔝 Top-5 Predictions")
    for i, (cls, conf) in enumerate(zip(probs.top5, probs.top5conf)):
        st.write(f"{i+1}. {model.names[int(cls)]} - {float(conf):.4f}")

