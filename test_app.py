import streamlit as st

# Simple test app
st.set_page_config(page_title="🐟 Fish Freshness Detector", page_icon="🐟", layout="centered")

st.title("🐟 Fish Freshness Detection App")
st.markdown("Upload a fish image and the model will determine if it's **FRESH** or **SPOILED**.")

st.write("App is running successfully!")
st.success("This is a test message to check if Streamlit is working.")

# File uploader
uploaded_file = st.file_uploader("Choose a fish image...", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    st.write("File uploaded successfully!")
    st.write(f"File name: {uploaded_file.name}")
    st.write(f"File size: {uploaded_file.size} bytes")