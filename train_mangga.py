import os
import cv2
import numpy as np
import joblib
from skimage.feature import graycomatrix, graycoprops
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score

DATASET_DIR = "dataset"
CATEGORIES = ["mentah", "matang", "busuk"]

def segment_mango(img):
    """Memisahkan buah mangga dari background menggunakan ruang warna LAB."""
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    # Channel B (index 2) memisahkan warna kuning/hijau (buah) dari putih/abu (background)
    b_channel = lab[:, :, 2]
    _, mask = cv2.threshold(b_channel, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    
    # Operasi morfologi untuk menutup lubang kecil di dalam masker buah
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    return mask

def extract_mango_features(image_path):
    img = cv2.imread(image_path)
    if img is None:
        return None
    img = cv2.resize(img, (200, 200))

    # 1. Segmentasi Buah Mangga
    mask = segment_mango(img)

    # 2. Fitur Warna: Histogram HSV hanya pada area masker mangga
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    hist_hsv = cv2.calcHist([hsv], [0, 1, 2], mask, [8, 8, 8], [0, 180, 0, 256, 0, 256])
    cv2.normalize(hist_hsv, hist_hsv)
    color_features = hist_hsv.flatten()

    # 3. Fitur Tekstur: GLCM pada citra grayscale
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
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

    # Gabungkan fitur warna (512) + fitur tekstur (5) = 517 fitur
    return np.hstack([color_features, texture_features])

# Memuat dataset
features, labels = [], []
print("Mengekstrak fitur warna HSV & tekstur GLCM mangga...")

for idx, category in enumerate(CATEGORIES):
    folder = os.path.join(DATASET_DIR, category)
    if not os.path.exists(folder):
        continue
    for file in os.listdir(folder):
        feat = extract_mango_features(os.path.join(folder, file))
        if feat is not None:
            features.append(feat)
            labels.append(idx)

X = np.array(features)
y = np.array(labels)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Melatih Random Forest
model = RandomForestClassifier(n_estimators=150, random_state=42)
model.fit(X_train, y_train)

# Evaluasi
y_pred = model.predict(X_test)
print(f"\nAkurasi Model Mangga: {accuracy_score(y_test, y_pred) * 100:.2f}%\n")
print(classification_report(y_test, y_pred, target_names=CATEGORIES))

joblib.dump({"model": model, "categories": CATEGORIES}, "model_mangga.pkl")
print("Model tersimpan sebagai 'model_mangga.pkl'")