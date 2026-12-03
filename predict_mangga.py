import cv2
import numpy as np
import joblib
from train_mangga import extract_mango_features, segment_mango

data = joblib.load("model_mangga.pkl")
model = data["model"]
categories = data["categories"]

def predict_mango(image_path):
    feat = extract_mango_features(image_path)
    if feat is None:
        print("Gambar tidak valid.")
        return

    feat = feat.reshape(1, -1)
    pred_idx = model.predict(feat)[0]
    conf = model.predict_proba(feat)[0][pred_idx] * 100
    label = categories[pred_idx].upper()

    # Tampilkan gambar asli dan hasil segmentasi
    img = cv2.imread(image_path)
    img_display = cv2.resize(img, (400, 400))
    mask = segment_mango(img_display)
    segmented = cv2.bitwise_and(img_display, img_display, mask=mask)

    cv2.putText(img_display, f"{label} ({conf:.1f}%)", (15, 35),
                cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)

    # Gabungkan tampilan gambar asli + hasil segmentasi berdampingan
    combined = np.hstack([img_display, segmented])
    cv2.imshow("Asli (Kiri) vs Segmentasi (Kanan)", combined)
    cv2.waitKey(0)
    cv2.destroyAllWindows()

predict_mango("uji_mangga.jpg")