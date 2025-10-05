import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image
import gdown
import os

# --- Download model from Google Drive if not already present ---
MODEL_PATH = "fish_model.h5"
DRIVE_FILE_ID = "1c8WNWw_S7uUbbNabFX30Be5CyGm810lr"
DRIVE_URL = f"https://drive.google.com/uc?id={DRIVE_FILE_ID}"

if not os.path.exists(MODEL_PATH):
    try:
        with st.spinner("Downloading model... please wait."):
            gdown.download(DRIVE_URL, MODEL_PATH, quiet=False)
    except Exception as e:
        st.error(f"Failed to download model: {str(e)}")
        st.error("Please make sure the fish_model.h5 file is present in the current directory.")
        st.stop()

# --- Load model ---
@st.cache_resource
def load_model():
    return tf.keras.models.load_model(MODEL_PATH)

model = load_model()

# Define class labels (model outputs 5 classes, mapped to freshness)
class_names = ["FRESH", "SPOILED", "FRESH", "SPOILED", "FRESH"]

# --- UI ---
st.set_page_config(page_title="🐟 Fish Freshness Detector", page_icon="🐟", layout="centered")

st.title("🐟 Fish Freshness Detection App")
st.markdown("Upload a fish image and the model will determine if it's **FRESH** or **SPOILED**.")

# Debug information
# st.write("✅ App is loading...")
# st.write(f"✅ Model file exists: {os.path.exists(MODEL_PATH)}")
# st.write(f"✅ Model loaded: {model is not None}")

# File uploader
uploaded_file = st.file_uploader("Choose a fish image...", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    # Show preview
    image = Image.open(uploaded_file)
    st.image(image, caption="Uploaded Image", use_container_width=True)

    # Preprocess image
    img = image.convert('RGB')   # Ensure 3 channels
    img = img.resize((256, 256)) # Resize for model
    img_array = np.array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    # Predict
    try:
        predictions = model.predict(img_array)
        pred_class = np.argmax(predictions, axis=1)[0]
        confidence = np.max(predictions)

        predicted_label = class_names[pred_class]

        # Show result
        if predicted_label == "FRESH":
            st.subheader("✅ **FRESH**")
            st.success(f"Confidence: {confidence:.1%}")
        else:
            st.subheader("⚠️ **SPOILED**")
            st.error(f"Confidence: {confidence:.1%}")

    except Exception as e:
        st.error(f"Prediction error: {str(e)}")
        st.write("Check if the model format and preprocessing match correctly.")
