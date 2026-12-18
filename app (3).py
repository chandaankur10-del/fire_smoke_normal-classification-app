import streamlit as st
import tensorflow as tf
import numpy as np
import cv2
import os
from PIL import Image

# Set page title and layout
st.set_page_config(page_title="Live Hazard Detection System", layout="centered")

st.title("🔥 Fire, Smoke & Normal - Live Detection App")
st.write("This Streamlit app uses a fine-tuned ResNet50 model to classify webcam frames in real-time.")

# Configure model path (modify this path to point to your local file or mounted Google Drive)
MODEL_PATH = '/content/drive/MyDrive/project/best_model_finetuned_1.keras'
CLASS_NAMES = ['Fire', 'Normal', 'Smoke']

@st.cache_resource
def load_my_model(path):
    if not os.path.exists(path):
        st.error(f"Model file not found at: {path}. Please verify your model path.")
        return None
    return tf.keras.models.load_model(path)

# Load the classifier model
with st.spinner("Loading Deep Learning Model..."):
    model = load_my_model(MODEL_PATH)

if model is not None:
    st.success("Model Loaded Successfully!")

    # Streamlit webcam input placeholder
    run = st.checkbox('Start Webcam Feed')
    FRAME_WINDOW = st.image([])
    
    # Open the webcam device
    camera = cv2.VideoCapture(0)

    while run:
        ret, frame = camera.read()
        if not ret:
            st.warning("Unable to access the camera feed. Please check your webcam connection.")
            break

        # Convert BGR (OpenCV) frame to RGB (Streamlit / PIL)
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        img = Image.fromarray(frame_rgb)

        # Preprocess frame for ResNet50 input requirements
        img_resized = img.resize((224, 224))
        img_array = tf.keras.utils.img_to_array(img_resized)
        img_array = tf.expand_dims(img_array, 0)
        img_array = tf.keras.applications.resnet50.preprocess_input(img_array)

        # Model prediction
        predictions = model.predict(img_array, verbose=0)[0]
        class_idx = np.argmax(predictions)
        predicted_label = CLASS_NAMES[class_idx]
        confidence = float(predictions[class_idx]) * 100

        # Overlay predictions onto the display frame
        color = (255, 0, 0) # Default BGR (Blue for normal)
        if predicted_label == 'Fire':
            color = (0, 0, 255) # Red
        elif predicted_label == 'Smoke':
            color = (0, 165, 255) # Orange
        else:
            color = (0, 255, 0) # Green

        cv2.putText(
            frame_rgb, 
            f"{predicted_label}: {confidence:.2f}%", 
            (10, 50), 
            cv2.FONT_HERSHEY_SIMPLEX, 
            1, 
            color, 
            2, 
            cv2.LINE_AA
        )

        # Update the live canvas inside the Streamlit Web UI
        FRAME_WINDOW.image(frame_rgb)
    else:
        st.write('Webcam feed stopped.')
        camera.release()
