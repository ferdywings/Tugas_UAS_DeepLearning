# NASA CMAPSS FD001 – CNN‑LSTM Anomaly Detection

## Deskripsi & Latar Belakang
Proyek ini memprediksi anomali dini pada mesin turbofan menggunakan dataset NASA CMAPSS subset FD001. Target adalah klasifikasi biner (normal vs anomali) yang diturunkan dari Remaining Useful Life (RUL). Pendekatan deret waktu dengan jendela geser dan arsitektur CNN‑LSTM dipakai untuk menangkap pola temporal multivariat sensor.

## Dataset
- Sumber: NASA C-MAPSS FD001 (tersedia di repo).
- Berisi 100 unit mesin untuk train dan 100 unit untuk test; setiap baris adalah satu siklus dengan 21 sensor + 3 operational setting.
- File: `train_FD001.txt`, `test_FD001.txt`, `RUL_FD001.txt` (nilai RUL aktual untuk set test).

## Metodologi
- **Preprocessing**  
  - Seleksi fitur: 21 sensor + 3 `op_setting`.  
  - Normalisasi: `StandardScaler`.  
  - Hitung RUL per unit (max cycle – cycle).  
  - Binarisasi anomali: `RUL_THRESHOLD=30` → 0 normal, 1 anomali.  
  - Sliding window: `WINDOW_SIZE=30`, membentuk tensor `(N, 30, 24)` dan label.  
  - Split stratified: train 70%, val 15%, test 15%.
- **Arsitektur CNN‑LSTM**  
  - Conv1D(64,k=3) + BatchNorm + MaxPool → Conv1D(32,k=3) + BatchNorm + MaxPool.  
  - LSTM(64) + Dropout(0.3) → Dense(32, relu) + Dropout(0.3) → Dense(1, sigmoid).  
  - Optimizer Adam (lr 0.001), loss `binary_crossentropy`, metrik `accuracy`.  
  - Callback: EarlyStopping(patience=5, restore_best) + ModelCheckpoint (`cnn_lstm_best_model.keras`).

## Hasil & Evaluasi
- Test set: akurasi ±0.9837, ROC‑AUC ±0.9991.  
  ```startLine:endLine:Tugas_Deep_Learning.ipynb
Accuracy : 0.9837
ROC-AUC  : 0.9991
  ```
- Baseline Logistic Regression (flatten window): akurasi ±0.9501, ROC‑AUC ±0.9890.  
  ```startLine:endLine:Tugas_Deep_Learning.ipynb
Baseline Accuracy: 0.950094517958412
Baseline ROC-AUC: 0.9890
  ```
- Disediakan confusion matrix, classification report, serta kurva ROC di notebook.
- Model TFLite dihasilkan untuk deployment ringan (`cnn_lstm_model.tflite`); inferensi contoh ditunjukkan dalam notebook.

## Struktur Folder
- `Tugas_Deep_Learning.ipynb` — notebook utama: eksplorasi, preprocessing, training, evaluasi, konversi TFLite, baseline.
- `tugas_deep_learning.py` — skrip mirror dari notebook.
- `train_FD001.txt`, `test_FD001.txt`, `RUL_FD001.txt` — data CMAPSS FD001.
- `cnn_lstm_best_model.keras`, `cnn_lstm_best_model.h5` — checkpoint model terbaik.
- `cnn_lstm_model.tflite` — model terkonversi untuk edge / mobile.

## Cara Menjalankan
- **Notebook**: buka `Tugas_Deep_Learning.ipynb` di Jupyter/Colab dan eksekusi sel berurutan.  
- **Skrip** (butuh TensorFlow):  
  ```bash
  python tugas_deep_learning.py
  ```
- Model terbaik otomatis tersimpan ke `cnn_lstm_best_model.keras`; konversi TFLite menghasilkan `cnn_lstm_model.tflite`.

## Dependensi Utama
- Python 3.10+
- pandas, numpy, seaborn, matplotlib
- scikit-learn
- tensorflow (training + TFLite)
- scikeras (opsional, RandomizedSearchCV)

## Catatan
- Dataset sudah disertakan; tidak perlu unduh terpisah.  
- Parameter mudah diubah: `RUL_THRESHOLD`, `WINDOW_SIZE`, arsitektur/filter CNN‑LSTM, dan hyperparameter training (epochs, batch size, learning rate).


