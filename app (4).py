import streamlit as st
import cv2
import numpy as np
import os
import sys
from PIL import Image

st.set_page_config(page_title="Live Hazard Detection System", layout="centered")
st.title("🔥 Fire, Smoke & Normal - Live Detection App")
st.write("This ultra-lightweight Streamlit app uses a TFLite model to classify webcam frames in real-time.")

try:
    import cv2
    cv2_available = True
except ImportError:
    cv2_available = False
    st.warning("⚠️ OpenCV (cv2) is not fully loaded. Please make sure 'opencv-python-headless' is listed in your requirements.txt.")

Interpreter = None
import_errors = []

# Try to load the interpreter through various fallbacks
try:
    import tflite_runtime.interpreter as tflite
    Interpreter = tflite.Interpreter
except Exception as e:
    import_errors.append(f"tflite_runtime.interpreter: {str(e)}")

if Interpreter is None:
    try:
        from tensorflow.lite import Interpreter as tf_interpreter
        Interpreter = tf_interpreter
    except Exception as e:
        import_errors.append(f"tensorflow.lite: {str(e)}")

if Interpreter is None:
    try:
        import tensorflow as tf
        Interpreter = tf.lite.Interpreter
    except Exception as e:
        import_errors.append(f"tensorflow fallback: {str(e)}")

MODEL_PATH = 'model_lite.tflite'
CLASS_NAMES = ['Fire', 'Normal', 'Smoke']

@st.cache_resource
def load_tflite_model(path):
    if not os.path.exists(path):
        st.error(f"Model file not found: '{path}' in your repo root.")
        return None
    if Interpreter is None:
        st.error("❌ Could not initialize TFLite Interpreter runtime.")
        with st.expander("🔍 View Diagnostics"):
            st.write(f"**Python Version:** {sys.version}")
            for err in import_errors:
                st.code(err)
        return None
    try:
        interpreter = Interpreter(model_path=path)
        interpreter.allocate_tensors()
        return interpreter
    except Exception as e:
        st.error(f"Failed to allocate TFLite model: {e}")
        return None

interpreter = load_tflite_model(MODEL_PATH)

if interpreter is not None:
    st.success("Lightweight TFLite Model Loaded Successfully!")
    input_details = interpreter.get_input_details()
    output_details = interpreter.get_output_details()

    uploaded_file = st.file_uploader("Upload an image for classification", type=["jpg", "jpeg", "png", "jfif"])
    if uploaded_file is not None:
        img = Image.open(uploaded_file)
        st.image(img, caption="Uploaded Image", use_container_width=True)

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

        st.metric(label="Inference", value=predicted_label, delta=f"{confidence:.2f}% Confidence")

    if cv2_available:
        run = st.checkbox('Start Live Webcam Feed')
        FRAME_WINDOW = st.image([])
        camera = cv2.VideoCapture(0)

        while run:
            ret, frame = camera.read()
            if not ret:
                st.warning("Unable to access the camera feed.")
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

            color = (0, 255, 0) if predicted_label == 'Normal' else ((0, 165, 255) if predicted_label == 'Smoke' else (0, 0, 255))
            cv2.putText(frame_rgb, f"{predicted_label}: {confidence:.2f}%", (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2, cv2.LINE_AA)
            FRAME_WINDOW.image(frame_rgb)
        else:
            camera.release()
