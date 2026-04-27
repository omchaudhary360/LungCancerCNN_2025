# =========================================
# Lung Cancer Detection App (Streamlit)
# =========================================

import streamlit as st
import tensorflow as tf
import numpy as np
import cv2
import os

# -----------------------------------------
# Load both trained models
# -----------------------------------------
@st.cache_resource
def load_models():
    stage1 = tf.keras.models.load_model("models/stage1_binary_cnn.h5")
    stage2 = tf.keras.models.load_model("models/stage2_multiclass_cnn.h5")
    return stage1, stage2

stage1_model, stage2_model = load_models()

# -----------------------------------------
# Helper function
# -----------------------------------------
def preprocess_image(img):
    img = cv2.resize(img, (128,128))
    img = img / 255.0
    img = np.expand_dims(img, axis=0)
    return img

def predict_lung_cancer(img):
    img_prep = preprocess_image(img)
    prob_cancer = stage1_model.predict(img_prep)[0][0]

    if prob_cancer < 0.5:
        return {
            "stage": "normal",
            "prob": round((1 - prob_cancer) * 100, 2),
            "type": None,
            "conf": None
        }
    else:
        pred_stage2 = stage2_model.predict(img_prep)[0]
        classes = ['Benign', 'Malignant']
        cancer_type = classes[np.argmax(pred_stage2)]
        confidence = round(np.max(pred_stage2) * 100, 2)
        return {
            "stage": "cancer",
            "prob": round(prob_cancer * 100, 2),
            "type": cancer_type,
            "conf": confidence
        }

# -----------------------------------------
# Streamlit UI
# -----------------------------------------
st.set_page_config(page_title="🫁 Lung Cancer Detection", layout="centered")

st.title("🫁 Lung Cancer Detection using CNN")
st.write("Upload a lung CT scan image to detect presence of cancer and its type (Benign / Malignant).")

uploaded_file = st.file_uploader("Upload CT Image", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
    img = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)

    st.image(img, channels="BGR", caption="Uploaded CT Scan", use_column_width=True)

    with st.spinner("Analyzing image... 🔍"):
        result = predict_lung_cancer(img)

    st.subheader("🧠 AI Analysis Result:")

    if result["stage"] == "normal":
        st.success(f"✅ Normal Lung detected with {result['prob']} % confidence.")
    else:
        st.error(f"⚠️ Cancer Detected ({result['prob']} % probability)")
        st.warning(f"🧬 Type: {result['type']} ({result['conf']} % confidence)")

    st.info("Note: Model trained using IQ-OTH/NCCD Lung Cancer Dataset.")
else:
    st.info("Please upload a CT scan image to start analysis.")
