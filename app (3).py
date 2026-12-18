import streamlit as st
import numpy as np
import os
from PIL import Image

# Set page title and layout
st.set_page_config(page_title="Live Hazard Detection System", layout="centered")

st.title("🔥 Fire, Smoke & Normal - Live Detection App")
st.write("This ultra-lightweight Streamlit app uses a TFLite model to classify webcam frames in real-time.")

# Gracefully try importing cv2 with robust fallback
try:
    import cv2
    cv2_available = True
except ImportError:
    cv2_available = False
    st.warning("⚠️ OpenCV (cv2) is not fully loaded. If you are on Streamlit Cloud, please make sure 'opencv-python-headless' is listed in your requirements.txt, then delete and redeploy your app to force a clean build.")

# Extremely robust TFLite Interpreter importing system
Interpreter = None
try:
    import tflite_runtime.interpreter as tflite
    Interpreter = tflite.Interpreter
except ImportError:
    try:
        from tensorflow.lite.python.interpreter import Interpreter
    except ImportError:
        try:
            from tensorflow.lite import Interpreter
        except ImportError:
            try:
                import tensorflow as tf
                Interpreter = tf.lite.Interpreter
            except ImportError:
                st.error("Could not import any TFLite Interpreter runtime. Please add 'tflite-runtime' to your requirements.txt and redeploy your app.")

# Configure model path
MODEL_PATH = 'model_lite.tflite'
CLASS_NAMES = ['Fire', 'Normal', 'Smoke']

@st.cache_resource
def load_tflite_model(path):
    if not os.path.exists(path):
        st.error(f"Model file not found at: {path}. Please upload 'model_lite.tflite' to your GitHub repo root.")
        return None
    if Interpreter is None:
        st.error("TFLite Interpreter is not available in the current environment runtime.")
        return None
    interpreter = Interpreter(model_path=path)
    interpreter.allocate_tensors()
    return interpreter

interpreter = load_tflite_model(MODEL_PATH)

if interpreter is not None:
    st.success("Lightweight TFLite Model Loaded Successfully!")

    # Get input and output tensor details
    input_details = interpreter.get_input_details()
    output_details = interpreter.get_output_details()

    # Support uploading an image if webcam isn't available or running
    uploaded_file = st.file_uploader("Or upload an image for classification", type=["jpg", "jpeg", "png", "jfif"])

    if uploaded_file is not None:
        img = Image.open(uploaded_file)
        st.image(img, caption="Uploaded Image", use_container_width=True)

        # Process uploaded image
        img_resized = img.resize((224, 224))
        img_array = np.array(img_resized, dtype=np.float32)
        img_array = img_array[..., ::-1]
        mean = [103.939, 116.779, 123.68]
        img_array[..., 0] -= mean[0]
        img_array[..., 1] -= mean[1]
        img_array[..., 2] -= mean[2]
        img_array = np.expand_dims(img_array, axis=0)

        interpreter.set_tensor(input_details[0]['index'], img_array)
        interpreter.invoke()
        predictions = interpreter.get_tensor(output_details[0]['index'])[0]
        class_idx = np.argmax(predictions)
        predicted_label = CLASS_NAMES[class_idx]
        confidence = float(predictions[class_idx]) * 100

        st.metric(label="Inference Status", value=predicted_label, delta=f"{confidence:.2f}% Confidence")

    if cv2_available:
        run = st.checkbox('Start Live Webcam Feed')
        FRAME_WINDOW = st.image([])
        camera = cv2.VideoCapture(0)

        while run:
            ret, frame = camera.read()
            if not ret:
                st.warning("Unable to access the camera feed. Please check your webcam connection.")
                break

            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            img = Image.fromarray(frame_rgb)
            img_resized = img.resize((224, 224))

            img_array = np.array(img_resized, dtype=np.float32)
            img_array = img_array[..., ::-1]
            mean = [103.939, 116.779, 123.68]
            img_array[..., 0] -= mean[0]
            img_array[..., 1] -= mean[1]
            img_array[..., 2] -= mean[2]
            img_array = np.expand_dims(img_array, axis=0)

            interpreter.set_tensor(input_details[0]['index'], img_array)
            interpreter.invoke()

            predictions = interpreter.get_tensor(output_details[0]['index'])[0]
            class_idx = np.argmax(predictions)
            predicted_label = CLASS_NAMES[class_idx]
            confidence = float(predictions[class_idx]) * 100

            if predicted_label == 'Fire':
                color = (0, 0, 255)
            elif predicted_label == 'Smoke':
                color = (0, 165, 255)
            else:
                color = (0, 255, 0)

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
            camera.release()
