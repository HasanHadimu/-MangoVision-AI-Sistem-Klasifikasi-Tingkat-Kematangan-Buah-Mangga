Berikut dokumentasi lengkap **`README.md`** yang siap kamu simpan di folder utama project (`E:\python project 2026\prediksi-mangga\README.md` maupun di dalam repository GitHub).

```markdown
# 🥭 MangoVision AI — Sistem Klasifikasi Tingkat Kematangan Buah Mangga

Aplikasi berbasis **Pengolahan Citra Digital (Digital Image Processing)** dan **Machine Learning** yang terintegrasi dengan antarmuka web **Django** untuk mendeteksi tingkat kematangan buah mangga (**Mentah / UnRipe**, **Matang / Ripe**, dan **Terlalu Matang atau Busuk / OverRipe**) secara otomatis dan interaktif.

---

## 📋 Daftar Isi
- [Fitur Utama](#-fitur-utama)
- [Arsitektur & Metodologi Citra Digital](#-arsitektur--metodologi-citra-digital)
- [Tech Stack](#-tech-stack)
- [Struktur Direktori](#-struktur-direktori)
- [Instalasi & Menjalankan Project](#-instalasi--menjalankan-project)
- [Evaluasi Model](#-evaluasi-model)

---

## ✨ Fitur Utama

1. **Segmentasi Latar Belakang Otomatis (CIE LAB + Otsu Thresholding):** Memisahkan objek buah mangga dari latar belakang secara otomatis tanpa memerlukan *background* studio khusus.
2. **Ekstraksi Fitur Hibrida (517 Vektor Fitur):** Menggabungkan fitur warna 3D (**HSV Color Histogram**) dan fitur tekstur permukaan kulit (**GLCM**) untuk menangani varietas mangga yang tetap berwarna hijau saat matang.
3. **Interactive Vision Dashboard (Django + Tailwind CSS + Chart.js):**
   - **Drag & Drop Scanner:** Unggah foto dengan *live preview* dan animasi pemindai *real-time* berbasis AJAX (tanpa *reload* halaman).
   - **Interactive Comparison Slider (`RGB ↔ LAB`):** Slider geser interaktif untuk membandingkan citra asli dengan hasil segmentasi objek secara langsung.
   - **Visualisasi Grafik & KPI:** Distribusi probabilitas kelas (*Bar Chart*), proporsi keseluruhan hasil pemindaian (*Doughnut Chart*), serta metrik tekstur GLCM (*Contrast, Homogeneity, Energy*).
   - **Riwayat Pemindaian:** Penyimpanan riwayat pengujian berbasis SQLite yang dapat dimuat ulang atau dihapus.

---

## 🧠 Arsitektur & Metodologi Citra Digital

Setiap citra input melalui tahapan pemrosesan berikut sebelum diklasifikasikan:

| Tahap | Metode / Algoritma | Deskripsi Teknis |
| :--- | :--- | :--- |
| **1. Preprocessing** | Resize (`200 × 200 px`) | Menyeragamkan dimensi spasial seluruh citra uji dan latih. |
| **2. Segmentasi Objek** | Ruang Warna **CIE LAB** (Channel *B*) + **Otsu Thresholding** + **Morphological Closing** | Memisahkan pigmen kuning/hijau buah dari latar belakang dan menutup lubang kecil pada *mask* objek. |
| **3. Ekstraksi Warna** | **3D HSV Color Histogram** (`8 × 8 × 8` bins) | Menghitung distribusi warna pada area *mask* buah dalam ruang warna HSV yang tahan perubahan pencahayaan (**512 fitur**). |
| **4. Ekstraksi Tekstur** | **GLCM** (*Gray-Level Co-occurrence Matrix*) | Mengekstrak 5 properti tekstur (*Contrast, Dissimilarity, Homogeneity, Energy, Correlation*) pada jarak `d = [1, 3]` dan 4 sudut orientasi (**5 fitur**). |
| **5. Klasifikasi** | **Random Forest Classifier** (`n_estimators=150`) | Mengklasifikasikan 517 vektor fitur gabungan ke dalam 3 kelas kematangan beserta nilai probabilitasnya. |

---

## 🛠️ Tech Stack

- **Bahasa Pemrograman:** Python 3.10+
- **Pengolahan Citra & ML:** OpenCV (`opencv-python`), Scikit-Image (`scikit-image`), Scikit-Learn (`scikit-learn`), NumPy, Joblib
- **Backend Web:** Django 5.x + SQLite
- **Frontend & Visualisasi:** Tailwind CSS (CDN), Chart.js, Vanilla JavaScript (Fetch API)

---

## 📁 Struktur Direktori

```text
prediksi-mangga/
├── dataset/                    # Dataset citra latih dari Kaggle
│   ├── UnRipe/                 # Kelas Mangga Mentah
│   ├── Ripe/                   # Kelas Mangga Matang
│   └── OverRipe/               # Kelas Mangga Terlalu Matang / Busuk
├── train_mangga.py             # Script ekstraksi fitur & training model
├── predict_mangga.py           # Script pengujian cepat via CLI / OpenCV window
├── model_mangga.pkl            # Model Random Forest terlatih
├── mango_web/                  # Project Web Django
│   ├── manage.py
│   ├── model_mangga.pkl        # Salinan model untuk inferensi web
│   ├── db.sqlite3              # Database riwayat pemindaian
│   ├── media/                  # Penyimpanan gambar upload & hasil segmentasi
│   ├── mango_web/
│   │   ├── settings.py
│   │   └── urls.py
│   └── detector/
│       ├── models.py           # Skema database MangoPrediction
│       ├── ml_service.py       # Pipeline OpenCV & prediksi Random Forest
│       ├── views.py            # Controller dashboard & endpoint AJAX
│       └── templates/
│           └── detector/
│               └── dashboard.html
└── README.md

```

---

## 🚀 Instalasi & Menjalankan Project

### 1. Instalasi Dependensi

Pastikan Python sudah terpasang, lalu install seluruh library yang dibutuhkan:

```bash
pip install opencv-python numpy scikit-learn scikit-image joblib django

```

### 2. Melatih Model Machine Learning (Opsional jika `model_mangga.pkl` sudah ada)

Pastikan folder `dataset/` berisi subfolder kategori (`UnRipe`, `Ripe`, `OverRipe`), lalu jalankan:

```bash
python train_mangga.py

```

File `model_mangga.pkl` akan otomatis terbentuk setelah proses *training* selesai.

### 3. Menjalankan Aplikasi Web Dashboard (Django)

Masuk ke direktori `mango_web`, jalankan migrasi database, dan aktifkan server lokal:

```bash
cd mango_web
python manage.py makemigrations detector
python manage.py migrate
python manage.py runserver

```

Buka browser dan akses alamat: **`http://127.0.0.1:8000/`**

---

## 📊 Evaluasi Model

Pengujian menggunakan skema *Train-Test Split* (`80%` data latih, `20%` data uji) menghasilkan performa akurasi keseluruhan sebesar **96.45%**:

* **Akurasi Total:** `96.45%`
* **Jumlah Vektor Fitur:** `517 fitur` (`512 HSV` + `5 GLCM`)
* **Waktu Inferensi Web:** `< 0.2 detik` per citra

```

```