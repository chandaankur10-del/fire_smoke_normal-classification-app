import streamlit as st
import numpy as np
import os
import sys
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

# Ultra-robust, absolute fallback TFLite Interpreter resolver
Interpreter = None
import_errors = []

# 1. Try standard tflite-runtime submodule
try:
    import tflite_runtime.interpreter as tflite
    Interpreter = tflite.Interpreter
except Exception as e:
    import_errors.append(f"tflite_runtime.interpreter fallback failed: {str(e)}")

# 2. Try raw tflite_runtime base module wrapper
if Interpreter is None:
    try:
        import tflite_runtime
        if hasattr(tflite_runtime, 'Interpreter'):
            Interpreter = tflite_runtime.Interpreter
        elif hasattr(tflite_runtime, 'interpreter') and hasattr(tflite_runtime.interpreter, 'Interpreter'):
            Interpreter = tflite_runtime.interpreter.Interpreter
    except Exception as e:
        import_errors.append(f"tflite_runtime (base) fallback failed: {str(e)}")

# 3. Try standard tensorflow.lite submodule
if Interpreter is None:
    try:
        from tensorflow.lite import Interpreter as tf_interpreter
        Interpreter = tf_interpreter
    except Exception as e:
        import_errors.append(f"tensorflow.lite fallback failed: {str(e)}")

# 4. Try legacy tensorflow.lite.python wrapper
if Interpreter is None:
    try:
        from tensorflow.lite.python.interpreter import Interpreter as legacy_interpreter
        Interpreter = legacy_interpreter
    except Exception as e:
        import_errors.append(f"tensorflow.lite.python fallback failed: {str(e)}")

# 5. Try full fallback to raw tensorflow
if Interpreter is None:
    try:
        import tensorflow as tf
        Interpreter = tf.lite.Interpreter
    except Exception as e:
        import_errors.append(f"tensorflow fallback failed: {str(e)}")

# Configure model path
MODEL_PATH = 'model_lite.tflite'
CLASS_NAMES = ['Fire', 'Normal', 'Smoke']

@st.cache_resource
def load_tflite_model(path):
    if not os.path.exists(path):
        st.error(f"Model file not found at: {path}. Please upload 'model_lite.tflite' to your GitHub repo root.")
        return None
    if Interpreter is None:
        st.error("❌ Could not initialize TFLite Interpreter runtime.")
        # Print diagnostic logging directly to Streamlit screen to find out what went wrong
        with st.expander("🔍 View System & Import Diagnostics"):
            st.write(f"**Python Version:** {sys.version}")
            st.write("**Attempted Import Log:**")
            for err in import_errors:
                st.code(err)
            st.write("💡 *Tip: If you see symbol errors above, try replacing 'tflite-runtime' with 'tensorflow-cpu' in your requirements.txt.*")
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
