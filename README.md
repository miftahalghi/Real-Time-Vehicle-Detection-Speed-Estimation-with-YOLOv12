---
title: Real-Time Vehicle Detection & Speed Estimation
emoji: 🚗
colorFrom: gray
colorTo: blue
sdk: gradio
sdk_version: 6.31.0
app_file: app.py
pinned: false
---

# Real-Time Vehicle Detection & Speed Estimation (YOLOv12n vs YOLOv8n)

Sistem telemetri lalu lintas berbasis **YOLOv12n** dan **YOLOv8n** hasil optimasi **Genetic Algorithm (DEAP)**, dilengkapi pelacakan multi-objek **ByteTrack**, estimasi laju kendaraan (**km/h**) dengan penghalusan **Exponential Moving Average (EMA)**, serta klasterisasi kepadatan arus **KMeans (`k=3`)** pada antarmuka **Gradio 6**.

---

## Temuan Utama Eksperimen (Executive Insights)

1. **Trade-Off Presisi vs Recall yang Tegas:**
   - **YOLOv12n (`best_v12.pt`, input `480px`)** unggul pada **Presisi (`90.87%`, +9.04 poin di atas YOLOv8n)** dengan komputasi **22% lebih ringan (`6.3 GFLOPs` vs `8.1 GFLOPs`)** dan parameter **15% lebih ramping (`2.56M` vs `3.01M`)**. Ideal untuk kamera jarak dekat yang menuntut tingkat *false positive* minimal.
   - **YOLOv8n (`best_v8.pt`, input `640px`)** unggul pada **Recall (`80.50%`, +8.54 poin di atas YOLOv12n)** dan **mAP50 keseluruhan (`86.98%` vs `84.37%`)**, terutama pada deteksi **truk (`60.6%` vs `51.1%` mAP50)** serta kendaraan berukuran kecil/jauh.
2. **Reduksi Noise Pra-Pelatihan sebesar 74%:**
   - **2D Convolutional Denoising AutoEncoder** (`128x128x3`, Gaussian noise $\sigma=0.4$, 15 epoch) menurunkan *validation reconstruction error* (MSE) dari **`0.0795` menjadi `0.0207`** sebelum tahap ekspansi data latih.
3. **Ekspansi Data Latih Offline 6x Lipat (`+768` Sampel):**
   - Pipeline `Albumentations` dengan `BboxParams(format='yolo')` menghasilkan **768 citra latih tambahan** dari 128 citra latih dasar (stratified split 80:20 dari total 160 citra beranotasi), mencakup variasi kecerahan, pergeseran warna sensor CCTV, *motion blur*, *Gaussian noise*, dan kemiringan sudut kamera.
4. **Konvergensi Hyperparameter Berbeda antar Arsitektur:**
   - Pencarian **Genetic Algorithm (`DEAP`)** selama 2 generasi (populasi 4, seleksi turnamen, *one-point crossover*, mutasi Gaussian) membuktikan bahwa arsitektur *attention-centric* YOLOv12n konvergen optimal pada resolusi lebih ringkas (`480px`, `lr0=0.0063`, `batch=8`), sedangkan arsitektur CNN *anchor-free* YOLOv8n memerlukan resolusi `640px` (`lr0=0.0060`, `batch=16`).
5. **Deduplikasi Kendaraan & Klasterisasi Anti-Bias:**
   - Integrasi **ByteTrack** memastikan setiap kendaraan hanya dihitung **1 kali per ID unik** sepanjang video.
   - Klasterisasi **KMeans (`k=3`, `LANCAR / RAMAI / PADAT`)** dilengkapi *relative-threshold fallback* (`max(3.0, 0.5 * max_density)` dan `max(6.0, 0.8 * max_density)`) agar rekaman jalan yang lengang tidak salah dilabeli `PADAT` ketika variansi kepadatan rendah.

---

## Perbandingan Kuantitatif Model (Validation Benchmark)

Evaluasi dilakukan pada subset validasi terstratifikasi (`32` citra, 4 kelas kendaraan) setelah pelatihan penuh 50 epoch menggunakan hyperparameter terbaik hasil Genetic Algorithm:

| Parameter Evaluasi | YOLOv12n (GA-Optimized) | YOLOv8n (GA-Optimized) | Selisih / Keunggulan |
| :--- | :--- | :--- | :--- |
| **File Checkpoint** | `best_v12.pt` | `best_v8.pt` | Kedua bobot tersedia di root repo |
| **Tipe Arsitektur** | Attention-Centric YOLO | CNN Anchor-Free YOLO | Arsitektur generasi v12 vs v8 |
| **Jumlah Layer** | `159` layers | `72` layers | YOLOv12n memiliki blok atensi lebih dalam |
| **Jumlah Parameter** | `2,557,508` (`2.56M`) | `3,006,428` (`3.01M`) | **YOLOv12n 15.0% lebih ringan** |
| **Beban Komputasi** | `6.3 GFLOPs` | `8.1 GFLOPs` | **YOLOv12n 22.2% lebih hemat FLOPs** |
| **GA Learning Rate (`lr0`)** | `0.0063` | `0.0060` | Ditemukan otomatis via DEAP GA |
| **GA Batch Size** | `8` | `16` | Ditemukan otomatis via DEAP GA |
| **GA Resolusi Input (`imgsz`)** | `480 px` | `640 px` | YOLOv12n optimal di resolusi lebih rendah |
| **Validation mAP50** | `84.37%` (`0.8437`) | **`86.98%` (`0.8698`)** | **YOLOv8n +2.61 poin mAP50** |
| **Validation mAP50-95** | **`69.67%` (`0.6967`)** | `69.61%` (`0.6961`) | **YOLOv12n +0.06 poin (ketat di IoU tinggi)** |
| **Validation Precision** | **`90.87%` (`0.9087`)** | `81.83%` (`0.8183`) | **YOLOv12n +9.04 poin Presisi** |
| **Validation Recall** | `71.96%` (`0.7196`) | **`80.50%` (`0.8050`)** | **YOLOv8n +8.54 poin Recall** |
| **mAP50 Kelas: Bus** | `99.5%` | `99.5%` | Setara pada objek berdimensi besar |
| **mAP50 Kelas: Mobil (`car`)** | **`93.7%`** | `92.8%` | **YOLOv12n +0.9 poin** |
| **mAP50 Kelas: Motor (`motorcycle`)** | `93.2%` | **`95.0%`** | **YOLOv8n +1.8 poin pada objek kecil** |
| **mAP50 Kelas: Truk (`truck`)** | `51.1%` | **`60.6%`** | **YOLOv8n +9.5 poin** |

---

## Arsitektur Pipeline (CRISP-DM End-to-End)

Proyek ini memisahkan secara ketat **tahap persiapan & pelatihan offline** (di dalam notebook eksperimen) dari **tahap inferensi telemetri real-time** (di dalam aplikasi web `yolo_app/`):

```text
[TAHAP OFFLINE: EKSPERIMEN & PELATIHAN MODEL]
Dataset Kendaraan (160 Citra, 4 Kelas: bus, car, motorcycle, truck)
  │
  ├─► 1. Stratified Split 80:20 ──────────────► 128 Train / 32 Validation
  ├─► 2. Conv2D Denoising AutoEncoder ────────► MSE turun 74% (0.0795 -> 0.0207)
  ├─► 3. Offline Albumentations (6 Transform) ► +768 Citra Latih (Bbox-Aware)
  ├─► 4. Genetic Algorithm Tuning (DEAP) ─────► Optimasi [lr0, batch, imgsz]
  └─► 5. Pelatihan 50 Epochs & Evaluasi ──────► Checkpoint: best_v12.pt & best_v8.pt

[TAHAP ONLINE: TELEMETRI VIDEO PADA GRADIO 6]
Input Rekaman Video (.mp4 / .avi / .mov) atau Frame Uji (.jpg / .png)
  │
  ├─► 1. Deteksi Frame-by-Frame (YOLOv12n 480px atau YOLOv8n 640px)
  ├─► 2. Pelacakan Multi-Objek (ByteTrack) ───► Deduplikasi ID Unik & Jejak Ekor
  ├─► 3. Estimasi Laju Kendaraan (km/h) ──────► Kalibrasi Meter/Piksel + EMA Smoothing
  ├─► 4. Agregasi Interval & Moving Average ──► Per Frame / Detik / 15 Detik / Menit
  ├─► 5. Klasterisasi KMeans (k=3) ───────────► Status: LANCAR, RAMAI, atau PADAT
  └─► 6. Visualisasi Insight & Ekspor Data ───► Video H.264 (.mp4) + Log CSV
```

---

## Fitur Aplikasi Web (Gradio 6)

Antarmuka dirancang sebagai **instrumen telemetri lalu lintas** bebas teks naratif, di mana setiap komponen dan judul grafik langsung menyajikan kesimpulan kuantitatif:

1. **Tab 1: Inspeksi Video**
   - **Takeaway Strip Dinamis:** Merangkum kondisi dominan (`LANCAR / RAMAI / PADAT`), jumlah kendaraan unik, kelas kendaraan terbanyak, interval puncak kepadatan, dan kecepatan tertinggi dalam satu baris utama.
   - **Agregasi Ulang Instan (`gr.State`):** Mengubah **Interval Agregasi Waktu** (`Per Frame`, `Per Detik`, `Per 15 Detik`, `Per Menit`) atau **Rentang Penghalusan (Moving Average)** akan memperbarui klaster KMeans, grafik garis waktu, dan file CSV secara instan **tanpa menjalankan ulang inferensi YOLO pada video**.
   - **3 Grafik Insight Terpadu:** 1 grafik garis waktu lebar penuh yang menggabungkan tren kepadatan dengan fase KMeans (pengodean ganda warna + simbol `● / ◆ / ■`), diikuti 2 grafik pelengkap (komposisi kelas kendaraan unik dan profil kecepatan `km/h`).
   - **Ekspor & Audit Tanpa Kebisingan:** Baris unduhan (Video H.264 `.mp4` + CSV Interval + CSV Log Kendaraan) muncul otomatis setelah pemrosesan selesai, sementara tabel audit mentah (`Log per ID Kendaraan` & `Data per Interval`) disimpan rapi dalam accordion tertutup secara default.
2. **Tab 2: Komparasi Model**
   - **Keputusan Rekomendasi Tim:** Menetapkan **YOLOv12n (`best_v12.pt`)** sebagai model produksi utama (Presisi `90.9%`, `22%` lebih hemat FLOPs) dan **YOLOv8n (`best_v8.pt`)** sebagai alternatif jarak jauh (Recall `80.5%`, deteksi truk `+9.5` poin).
   - **Uji Bukti Langsung pada 1 Foto (Zero-Config):** Cukup unggah 1 foto jalan raya dan klik bandingkan menggunakan kalibrasi standar tim (`Confidence 0.45`, `NMS IoU 0.45`) untuk melihat perbedaan deteksi dan waktu inferensi kedua model secara berdampingan tanpa konfigurasi tambahan.
   - **Bukti Konvergensi 50 Epochs & Spesifikasi Lengkap:** Tersedia dalam panel accordion berisi kurva pelatihan asli dari checkpoint `.pt` (`mAP50`, `Validation Box Loss`, `Validation Cls Loss`) dan tabel spesifikasi 16 parameter.
3. **Tab 3: Ringkasan Eksperimen**
   - Matriks dampak terukur dari 6 tahap pipeline eksperimen, grafik penurunan MSE Denoising AutoEncoder selama 15 epoch, dan tabel skenario augmentasi data latih offline.

---

## Struktur Direktori

```text
Real-Time-Vehicle-Detection-Speed-Estimation-with-YOLOv12/
├── app.py                      # Entrypoint utama aplikasi Gradio 6 (Lokal & Hugging Face Spaces)
├── best_v12.pt                 # Bobot terlatih YOLOv12n hasil optimasi Genetic Algorithm (480px)
├── best_v8.pt                  # Bobot terlatih YOLOv8n hasil optimasi Genetic Algorithm (640px)
├── requirements.txt            # Dependensi Python untuk Gradio 6, Ultralytics, ByteTrack, Plotly
├── packages.txt                # Dependensi sistem Linux (ffmpeg, libgl1) untuk Hugging Face Spaces
├── README.md                   # Dokumentasi proyek & metadata konfigurasi Hugging Face Spaces
└── yolo_app/
    ├── __init__.py             # Inisialisasi paket modular yolo_app
    ├── app.py                  # Definisi layout Gradio 6, tema aksesibel WCAG AA, dan event handler
    ├── charts.py               # Generator 8 grafik Plotly berorientasi insight & Takeaway Strip HTML
    ├── detect_video.py         # Pipeline inferensi YOLO + ByteTrack + estimasi km/h EMA + H.264 ffmpeg
    ├── clustering.py           # Klasterisasi kepadatan KMeans (k=3) + fallback ambang relatif
    ├── model_loader.py         # Loader singleton thread-safe & ekstraktor histori epoch dari .pt
    ├── utils.py                # Agregasi metrik per interval waktu & rolling moving average
    └── augmentation.py         # Referensi parameter Denoising AutoEncoder & augmentasi offline
```

---

## Cara Menjalankan secara Lokal

1. **Kloning repositori dan masuk ke direktori proyek:**
   ```bash
   git clone https://github.com/miftahalghi/Real-Time-Vehicle-Detection-Speed-Estimation-with-YOLOv12.git
   cd Real-Time-Vehicle-Detection-Speed-Estimation-with-YOLOv12
   ```

2. **Buat virtual environment (opsional namun disarankan) dan instal dependensi:**
   ```bash
   pip install -r requirements.txt
   ```
   *Catatan: Pastikan `ffmpeg` terpasang di sistem Anda agar video hasil deteksi otomatis dikonversi ke codec H.264 yang dapat diputar langsung di semua browser.*

3. **Jalankan aplikasi Gradio:**
   ```bash
   python app.py
   ```

4. **Buka di browser:**
   Akses **`http://127.0.0.1:7860`**.

---

## Cara Deploy ke Hugging Face Spaces

Repositori ini telah dikonfigurasi penuh untuk **Hugging Face Spaces** menggunakan SDK **Gradio 6** (`app.py`, `requirements.txt`, `packages.txt`, dan header YAML pada `README.md`):

1. Buat Space baru di [huggingface.co/new-space](https://huggingface.co/new-space) dengan memilih **SDK: Gradio** dan hardware **CPU Basic (Gratis)** atau **GPU T4**.
2. Unggah atau *push* seluruh isi repositori ini (termasuk `best_v12.pt` dan `best_v8.pt` melalui Git LFS jika ukuran melebihi batas standar) ke repositori Space Anda:
   ```bash
   git remote add space https://huggingface.co/spaces/<username>/<nama-space>
   git push space main
   ```
3. Container Hugging Face Spaces akan otomatis menginstal `ffmpeg` dari `packages.txt`, menginstal paket Python dari `requirements.txt`, dan menjalankan `python app.py` pada port `7860`.
