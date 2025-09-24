import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image

# Load model
@st.cache_resource
def load_model():
    return tf.keras.models.load_model("fish_model.h5")

model = load_model()

# Define class labels (model outputs 5 classes, but we'll map them to freshness)
class_names = ["FRESH", "SPOILED", "FRESH", "SPOILED", "FRESH"]

# --- UI ---
st.set_page_config(page_title="🐟 Fish Freshness Detector", page_icon="🐟", layout="centered")

st.title("🐟 Fish Freshness Detection App")
st.markdown("Upload a fish image and the model will determine if it's **FRESH** or **SPOILED**.")

# File uploader
uploaded_file = st.file_uploader("Choose a fish image...", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    # Show preview
    image = Image.open(uploaded_file)
    st.image(image, caption="Uploaded Image", width="stretch")

    # Preprocess image
    # Convert to RGB to ensure 3 channels
    img = image.convert('RGB')
    # Model expects 256x256x3 input
    img = img.resize((256, 256))
    img_array = np.array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    # Predict
    try:
        predictions = model.predict(img_array)
        pred_class = np.argmax(predictions, axis=1)[0]
        confidence = np.max(predictions)
        
        # Map to binary classification: FRESH or SPOILED
        predicted_label = class_names[pred_class]
        
        # Show result with appropriate emoji and color
        if predicted_label == "FRESH":
            st.subheader("✅ **FRESH**")
            st.success(f"Confidence: {confidence:.1%}")
        else:
            st.subheader("⚠️ **SPOILED**")
            st.error(f"Confidence: {confidence:.1%}")
    
    except Exception as e:
        st.error(f"Prediction error: {str(e)}")
        st.write("This might indicate a model compatibility issue. Please check if the image preprocessing matches the model's expected input format.")
