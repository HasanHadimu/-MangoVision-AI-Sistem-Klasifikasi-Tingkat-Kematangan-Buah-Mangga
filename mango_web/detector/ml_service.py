import os
import cv2
import numpy as np
import joblib
from django.conf import settings
from skimage.feature import graycomatrix, graycoprops

MODEL_PATH = os.path.join(settings.BASE_DIR, "model_mangga.pkl")
_LOADED_DATA = joblib.load(MODEL_PATH)
MODEL = _LOADED_DATA["model"]
CATEGORIES = _LOADED_DATA["categories"]

def segment_mango(img):
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    b_channel = lab[:, :, 2]
    _, mask = cv2.threshold(b_channel, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    return mask

def analyze_mango_image(image_path, filename):
    img = cv2.imread(image_path)
    if img is None:
        return None

    img_resized = cv2.resize(img, (200, 200))
    mask = segment_mango(img_resized)

    # 1. Fitur Warna (HSV)
    hsv = cv2.cvtColor(img_resized, cv2.COLOR_BGR2HSV)
    hist_hsv = cv2.calcHist([hsv], [0, 1, 2], mask, [8, 8, 8], [0, 180, 0, 256, 0, 256])
    cv2.normalize(hist_hsv, hist_hsv)
    color_features = hist_hsv.flatten()

    # 2. Fitur Tekstur (GLCM)
    gray = cv2.cvtColor(img_resized, cv2.COLOR_BGR2GRAY)
    gray_masked = cv2.bitwise_and(gray, gray, mask=mask)
    glcm = graycomatrix(
        gray_masked,
        distances=[1, 3],
        angles=[0, np.pi/4, np.pi/2, 3*np.pi/4],
        levels=256,
        symmetric=True,
        normed=True
    )
    props = ["contrast", "dissimilarity", "homogeneity", "energy", "correlation"]
    texture_features = [graycoprops(glcm, prop).mean() for prop in props]

    # Prediksi
    features = np.hstack([color_features, texture_features]).reshape(1, -1)
    pred_idx = MODEL.predict(features)[0]
    probs = MODEL.predict_proba(features)[0]

    label = CATEGORIES[pred_idx]
    confidence = float(probs[pred_idx] * 100)

    # Simpan visualisasi segmentasi
    img_display = cv2.resize(img, (450, 450))
    mask_display = segment_mango(img_display)
    segmented_img = cv2.bitwise_and(img_display, img_display, mask=mask_display)

    seg_folder = os.path.join(settings.MEDIA_ROOT, "segmented")
    os.makedirs(seg_folder, exist_ok=True)
    seg_filename = f"seg_{filename}"
    cv2.imwrite(os.path.join(seg_folder, seg_filename), segmented_img)

    # Normalisasi nama label agar cocok untuk Inggris (UnRipe/Ripe/OverRipe) maupun Indonesia
    prob_map = {}
    for cat, p in zip(CATEGORIES, probs):
        c_low = cat.lower()
        if c_low in ["unripe", "mentah"]:
            prob_map["mentah"] = float(p * 100)
        elif c_low in ["ripe", "matang"]:
            prob_map["matang"] = float(p * 100)
        elif c_low in ["overripe", "rotten", "busuk"]:
            prob_map["busuk"] = float(p * 100)

    return {
        "label": label,
        "confidence": round(confidence, 2),
        "segmented_rel_path": f"segmented/{seg_filename}",
        "probs": prob_map,
        "glcm": {
            "contrast": round(float(texture_features[0]), 2),
            "homogeneity": round(float(texture_features[2]), 3),
            "energy": round(float(texture_features[3]), 3),
        }
    }