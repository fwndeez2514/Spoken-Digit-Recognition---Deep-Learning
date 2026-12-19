# Spoken Digit Recognition (0–9)

Sistem pengenalan pengucapan digit suara (`0` sampai `9`) berbasis **Deep Learning** menggunakan representasi **Log-Mel Spectrogram**, **2D-CNN**, dan **CRNN (CNN + Bidirectional GRU)**, dilengkapi dengan antarmuka demo interaktif berbasis **Streamlit**.

---

## Ringkasan Performa Model

Evaluasi dilakukan pada *test set* independen (`N = 450` sampel audio dari 3.000 rekaman Free Spoken Digit Dataset):

| Model | Fitur Masukan | Akurasi Uji (Test Accuracy) |
| :--- | :--- | :---: |
| **SVM (RBF Kernel)** | MFCC (Summary Statistics) | 76.00% |
| **Random Forest (100 Trees)** | MFCC (Summary Statistics) | 97.78% |
| **2D-CNN (`AudioCNN2D`)** | Log-Mel Spectrogram (`64 × 63`) | **99.56%** |
| **CRNN (`AudioCRNN`)** | Log-Mel Spectrogram (`64 × 63`) | **100.00%** |

---

## Struktur Proyek

```text
├── .streamlit/config.toml    # Konfigurasi tema tampilan Streamlit
├── config.py                 # Konfigurasi hyperparameter & path terpusat
├── preprocess.py             # Preprocessing audio, Log-Mel Spectrogram, & SpecAugment
├── dataset.py                # PyTorch Dataset, caching, & data splitting
├── models.py                 # Arsitektur SVM, Random Forest, 2D-CNN, & CRNN
├── train.py                  # Script training & eksperimen ablasi
├── evaluate.py               # Generator grafik evaluasi & confusion matrix
├── app.py                    # Aplikasi web demo interaktif (Streamlit)
├── run_demo.bat              # Launcher cepat demo web (Windows)
├── requirements.txt          # Daftar dependensi Python
└── outputs/
    ├── models/               # Bobot model terlatih (best_cnn.pth, best_crnn.pth)
    ├── figures/              # Grafik hasil evaluasi & perbandingan model
    ├── classification_report.txt
    └── results.json
```

---

## Cara Menjalankan

### 1. Instalasi Dependensi
```bash
pip install -r requirements.txt
```

### 2. Menjalankan Live Demo (Streamlit)
```bash
python -m streamlit run app.py
```
Atau di Windows cukup klik dua kali `run_demo.bat`, lalu buka `http://localhost:8501` di browser.

### 3. Mengunduh Dataset & Melatih Ulang Model (Opsional)
Dataset tidak disertakan di repositori. Untuk melatih ulang dari awal:
```bash
git clone https://github.com/Jakobovski/free-spoken-digit-dataset.git data/fsdd
python train.py
python evaluate.py
```

---

## Referensi & Sumber
* **Free Spoken Digit Dataset (FSDD):** https://github.com/Jakobovski/free-spoken-digit-dataset
* **AudioMNIST Benchmark (Becker et al., arXiv:1807.03418):** https://arxiv.org/abs/1807.03418
* **SpecAugment (Park et al., arXiv:1904.08779):** https://arxiv.org/abs/1904.08779
* **PyTorch:** https://pytorch.org/ | **Librosa:** https://librosa.org/ | **Streamlit:** https://streamlit.io/
