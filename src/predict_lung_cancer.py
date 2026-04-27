# ======================================
# Final Prediction Script - Combined AI
# ======================================

import tensorflow as tf
import numpy as np
import cv2
import os

# -------------------------------
# Load both models
# -------------------------------
stage1_model = tf.keras.models.load_model("models/stage1_binary_cnn.h5")
stage2_model = tf.keras.models.load_model("models/stage2_multiclass_cnn.h5")

# -------------------------------
# Helper Function
# -------------------------------
def preprocess_image(img_path):
    """Read and resize image for prediction"""
    img = cv2.imread(img_path)
    img = cv2.resize(img, (128,128))
    img = img / 255.0
    img = np.expand_dims(img, axis=0)
    return img

# -------------------------------
# Main Prediction Function
# -------------------------------
def predict_lung_cancer(image_path):
    img = preprocess_image(image_path)

    # Stage 1: Cancer or Normal
    prob_cancer = stage1_model.predict(img)[0][0]

    if prob_cancer < 0.5:
        print("\n🩺 Prediction: NORMAL LUNG")
        print(f"Confidence: {round((1 - prob_cancer) * 100, 2)} % ✅")
        return "Normal"
    else:
        print("\n⚠️  Cancer Detected!")
        print(f"Probability of Cancer: {round(prob_cancer * 100, 2)} %")

        # Stage 2: Cancer Type (Benign / Malignant)
        pred_stage2 = stage2_model.predict(img)[0]
        class_names = ['Benign', 'Malignant']
        cancer_type = class_names[np.argmax(pred_stage2)]
        confidence = round(np.max(pred_stage2) * 100, 2)

        print(f"🧬 Cancer Type: {cancer_type}")
        print(f"Confidence: {confidence} %")
        return cancer_type


# -------------------------------
# Test Prediction
# -------------------------------
if __name__ == "__main__":
    # 👇 yahan apni test image ka path likho
    test_image = "infer/test1.png"

    if not os.path.exists(test_image):
        print("\n⚠️ Please put an image in 'infer/' folder and update its name in the script.")
    else:
        result = predict_lung_cancer(test_image)
        print("\n✅ Final Result:", result)
