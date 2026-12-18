
import streamlit as st
import numpy as np
import cv2
import os
from PIL import Image

# Set page title and layout
st.set_page_config(page_title="Live Hazard Detection System", layout="centered")

st.title("🔥 Fire, Smoke & Normal - Live Detection App")
st.write("This ultra-lightweight Streamlit app uses a TFLite model to classify webcam frames in real-time.")

# Try importing tflite_runtime first (extremely lightweight), fallback to tensorflow
try:
    import tflite_runtime.interpreter as tflite
except ImportError:
    try:
        from tensorflow import lite as tflite
    except ImportError:
        st.error("Could not import TFLite runtime. Please ensure tflite-runtime or tensorflow is installed.")

# Configure model path
MODEL_PATH = 'model_lite.tflite'
CLASS_NAMES = ['Fire', 'Normal', 'Smoke']

@st.cache_resource
def load_tflite_model(path):
    if not os.path.exists(path):
        st.error(f"Model file not found at: {path}. Please upload 'model_lite.tflite' to your GitHub repo.")
        return None
    interpreter = tflite.Interpreter(model_path=path)
    interpreter.allocate_tensors()
    return interpreter

interpreter = load_tflite_model(MODEL_PATH)

if interpreter is not None:
    st.success("Lightweight TFLite Model Loaded Successfully!")

    # Get input and output tensor details
    input_details = interpreter.get_input_details()
    output_details = interpreter.get_output_details()

    run = st.checkbox('Start Webcam Feed')
    FRAME_WINDOW = st.image([])
    
    camera = cv2.VideoCapture(0)

    while run:
        ret, frame = camera.read()
        if not ret:
            st.warning("Unable to access the camera feed. Please check your webcam connection.")
            break

        # Convert frame to RGB and resize for the ResNet model input requirements
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        img = Image.fromarray(frame_rgb)
        img_resized = img.resize((224, 224))
        
        # Convert to numpy array and prepare for ResNet50 preprocessing manually
        img_array = np.array(img_resized, dtype=np.float32)
        
        # ResNet50 preprocess_input manually to avoid importing massive keras package:
        # Convert RGB to BGR and zero-center with respect to ImageNet dataset mean
        img_array = img_array[..., ::-1]
        mean = [103.939, 116.779, 123.68]
        img_array[..., 0] -= mean[0]
        img_array[..., 1] -= mean[1]
        img_array[..., 2] -= mean[2]
        
        img_array = np.expand_dims(img_array, axis=0)

        # Set input tensor
        interpreter.set_tensor(input_details[0]['index'], img_array)
        
        # Run inference
        interpreter.invoke()

        # Get predictions
        predictions = interpreter.get_tensor(output_details[0]['index'])[0]
        class_idx = np.argmax(predictions)
        predicted_label = CLASS_NAMES[class_idx]
        confidence = float(predictions[class_idx]) * 100

        # Determine colors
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

        FRAME_WINDOW.image(frame_rgb)
    else:
        st.write('Webcam feed stopped.')
        camera.release()
