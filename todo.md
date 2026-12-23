# 📋 TODO & Monitoring Proyek: E-Commerce Order Intelligence & Profit Protection System

**Target Waktu:** 7 Hari × 5 Jam = 35 Jam  
**Dataset:** Indonesian E-Commerce Sales & Shipping (`bakitacos/indonesia-e-commerce-sales-and-shipping-20232025`), Des 2023 – Nov 2025 (**20.848 baris × 19 kolom**)    
**Tujuan Akhir:** Portofolio Data Science *end-to-end* murni Python (**Pandas Feature Engineering → EDA → Clustering → ML + SHAP → Business Rules & ROI Simulator → Dashboard Streamlit → Testing & Deployment**).

---

## 📁 Struktur Folder Proyek (`ecommerce-order-intelligence/`)

```text
ecommerce-order-intelligence/
├── data/
│   ├── raw/                        # all_months_clean.csv (di-gitignore)
│   └── processed/                  # orders_features.csv, region_segments.csv
├── notebooks/
│   ├── 01_eda_business_insights.ipynb
│   ├── 02_regional_segmentation.ipynb
│   └── 03_cancellation_modeling_shap.ipynb
├── src/
│   ├── __init__.py
│   ├── build_features.py           # Cleaning, handling missing month & feature engineering (Pandas)
│   ├── business_rules.py           # Logika rekomendasi aksi & kalkulasi ROI Simulator
│   └── predict_pipeline.py         # Pipeline preprocessing & prediksi 1 pesanan baru
├── models/
│   ├── cancellation_model.joblib   # Model terbaik hasil training
│   └── region_scaler_kmeans.joblib # Artifact scaler & K-Means (opsional)
├── tests/
│   └── test_pipeline.py            # Automated sanity & edge-case test (pytest)
├── app/
│   └── dashboard.py                # Aplikasi Streamlit 4 halaman
├── assets/                         # Screenshot dashboard & diagram arsitektur untuk README
├── .gitignore
├── .python-version
├── requirements.txt
├── todo.md                         # File monitoring progres ini
└── README.md                       # Dokumentasi case study bisnis untuk GitHub
```

*(Catatan: Proyek ini menggunakan pipeline Python/Pandas murni tanpa SQL/DuckDB.)*

---

## 📅 Checklist Eksekusi Harian (7 Hari)

### Hari 1 — Setup, Data Audit & Feature Engineering (5 Jam)
**Target:** Struktur repo siap, audit data tuntas di notebook, dan `data/processed/orders_features.csv` terbentuk.
- [x] **(Jam 1)** Buat folder proyek, inisialisasi Git (`git init`), isi `.gitignore` & `requirements.txt`, buat & install dependencies di `.venv`.
- [x] **(Jam 2)** Muat `all_months_clean.csv` (`sep=';'`, `encoding='utf-8-sig'`) di `notebooks/01_eda_business_insights.ipynb`; cek `shape` (20.848 × 19), `info()`, *missing values*, dan duplikat (0 duplikat).
- [x] **(Jam 3)** Audit distribusi `Status Pesanan`, rentang tanggal (22 bulan valid, 2 bulan kosong dari `DecemberSales2024.xlsx` & `JulySales2025.xlsx`), serta statistik deskriptif, outlier IQR, dan nilai nol/negatif. *(Bonus: sudah dicek bahwa file `_public.xlsx` tidak punya kolom `Waktu Pesanan Dibuat`.)*
- [x] **(Jam 4)** Buat `src/build_features.py` (murni Pandas) dengan aturan:
  - [x] Standarisasi nama kolom ke `snake_case` Bahasa Indonesia & parsing `waktu_pesanan_dibuat`.
  - [x] Tambal `tahun_pesanan`, `bulan_pesanan`, `tahun_bulan_pesanan` untuk 1.980 baris kosong dari `file_sumber` (`2024-12` & `2025-07`), beri flag `is_tanggal_kosong = 1` dan biarkan fitur harian/jam `NaN`.
  - [x] Buat `is_status_final` (`1` untuk `Selesai`/`Batal`, `0` untuk 250 pesanan aktif) & target `is_batal` (`1` = `Batal`, `0` = `Selesai`, `NaN` untuk non-final).
  - [x] Buat `split_data` (*time-based split*: `train` ≤ `2025-07`, `test` ≥ `2025-08`).
  - [x] Buat fitur bebas *leakage*: `selisih_ongkir`, `rasio_subsidi_ongkir`, `is_gratis_ongkir`, `is_ada_diskon`, `rata_berat_per_item_gr`, `is_multi_kategori`.
- [x] **(Jam 5)** Jalankan `src/build_features.py`, simpan ke `data/processed/orders_features.csv`, verifikasi 24 bulan lengkap & rasio `is_batal` di `train` vs `test`, lalu *commit* progres Hari 1.

---

### Hari 2 — EDA & Business Insights (5 Jam)
**Target:** `notebooks/01_eda_business_insights.ipynb` selesai dengan minimal 5 insight bisnis berbasis angka.
- [x] **(Jam 1)** Analisis tren bulanan 24 bulan (Des 2023 – Nov 2025): jumlah pesanan, GMV/omzet (`Selesai`), dan rasio pembatalan.
- [x] **(Jam 2)** Identifikasi pola musiman (misal 11.11, 12.12, Ramadan/Lebaran, atau akhir bulan) dari 22 bulan bertanggal lengkap.
- [x] **(Jam 3)** Bedah `alasan_pembatalan` serta hubungannya dengan metode bayar (`metode_pembayaran`: COD vs non-COD), ongkir, subsidi, dan berat paket.
- [x] **(Jam 4)** Hitung total potensi **Revenue Lost** akibat pembatalan, total **biaya subsidi ongkir**, dan cek singkat 62 anomali pesanan `Selesai` dengan `total_pembayaran == 0`.
- [x] **(Jam 5)** Analisis performa per kota/provinsi tujuan (volume tinggi vs angka batal tinggi) dan rangkum 5 insight utama.

---

### Hari 3 — Modul 1: Segmentasi Wilayah Pengiriman (5 Jam)
**Target:** `notebooks/02_regional_segmentation.ipynb` & `data/processed/region_segments.csv` siap dipakai.
- [x] **(Jam 1)** Agregasi data per kota/provinsi (`total_pesanan`, `rasio_batal`, `median_nilai_pesanan`, `median_estimasi_ongkir`, `rata_rasio_subsidi`).
- [x] **(Jam 2)** Tangani distribusi miring/outlier menggunakan `RobustScaler` atau `StandardScaler`.
- [x] **(Jam 3)** Jalankan K-Means clustering dan evaluasi jumlah klaster optimal dengan *Elbow Method* & *Silhouette Score*.
- [x] **(Jam 4)** Beri nama label bisnis yang jelas untuk tiap klaster (`Volume Raksasa & Aman`, `Tumbuh & Aman`, `Sensitif Subsidi`, `Risiko Batal & Ongkir Tinggi`, `Volume Rendah / Unclustered`).
- [x] **(Jam 5)** Visualisasikan profil klaster, tulis rekomendasi promo/ongkir per segmen, lalu ekspor `region_segments.csv` & `models/region_scaler_kmeans.joblib`.

---

### Hari 4 — Modul 2: Prediksi Pembatalan Pesanan + SHAP (5 Jam)
**Target:** `notebooks/03_cancellation_modeling_shap.ipynb` selesai dan model terbaik tersimpan di `models/`.
- [x] **(Jam 1)** Filter hanya **20.598 baris** status final (`is_status_final == 1`) dan gunakan `split_data` (*time-based split*). **Wajib buang kolom *data leakage* dari `X`**: `total_pembayaran`, `alasan_pembatalan`, `total_retur_item`, `status_pesanan`, `id_pesanan`, `file_sumber`, `tahun_pesanan`, serta 5 fitur *post-outcome* ongkir/subsidi (tersisa **18 fitur**).
- [x] **(Jam 2)** Latih model pembanding (*Random Forest*, *Extra Trees*) dengan `class_weight='balanced'`.
- [x] **(Jam 3)** Latih *HistGradientBoosting*, *LightGBM*, dan *XGBoost* dengan penanganan *imbalanced data* (`class_weight` / `scale_pos_weight`).
- [x] **(Jam 4)** Bandingkan performa dengan **PR-AUC, ROC-AUC, Recall, dan Precision**, lalu lakukan *threshold tuning*.
- [x] **(Jam 5)** Buat analisis **SHAP** (global *summary plot* & lokal 1 pesanan), lalu simpan model terbaik ke `models/cancellation_model.joblib`.

---

### Hari 5 — Business Rules, Refactoring & Testing (5 Jam)
**Target:** Logika bisnis & pipeline prediksi bersih, modular, dan lolos pengujian.
- [x] **(Jam 1–2)** Buat `src/business_rules.py` yang memetakan `cancel_probability` + `region_segment` → rekomendasi aksi bisnis (misal: *Konfirmasi CS Prioritas*, *Beri Subsidi Terbatas*, *Wajib Non-COD*, *Proses Normal*).
- [x] **(Jam 3)** Tambahkan fungsi **Subsidy & Promo ROI Simulator** di `src/business_rules.py` (input: budget, ambang risiko, asumsi tingkat penyelamatan; output: *revenue saved* & *net ROI*).
- [x] **(Jam 4)** Buat `src/predict_pipeline.py` untuk memproses 1 input pesanan baru dan mengembalikan probabilitas batal, *top 3* alasan SHAP, dan rekomendasi aksi.
- [x] **(Jam 5)** Buat `tests/test_pipeline.py` dan jalankan *sanity & edge-case testing*:
  - [x] Output probabilitas selalu berada di rentang `0.0 – 1.0` dan bebas `NaN`.
  - [x] Uji kasus ekstrem (pesanan ringan bersubsidi penuh vs pesanan berat tanpa subsidi di wilayah risiko tinggi).
  - [x] Uji input bermasalah (nama kota/metode bayar baru yang belum ada di data *train*, nilai `0`/kosong).

---

### Hari 6 — Dashboard Interaktif Streamlit (5 Jam)
**Target:** `app/dashboard.py` berjalan mulus di lokal dengan 4 halaman lengkap.
- [x] **(Jam 1–2)** **Tab 1 — Executive Overview:** KPI utama (total pesanan, rasio batal, *revenue lost*, total subsidi), tren 24 bulan, distribusi segmen wilayah, dan SHAP global.
- [x] **(Jam 3)** **Tab 2 — Order Risk Checker:** Form input 1 pesanan baru → probabilitas batal, *bar chart* alasan SHAP, dan rekomendasi aksi.
- [x] **(Jam 4)** **Tab 3 — Subsidy & ROI Simulator:** *Slider* budget promo, *threshold* risiko, & asumsi konversi → tampilkan proyeksi penghematan dan *net ROI*.
- [x] **(Jam 5)** **Tab 4 — Model Lab (Test Modeling):** Tabel perbandingan metrik (*baseline* vs model terbaik), kurva ROC/PR, dan *confusion matrix* dinamis dengan *slider threshold*.

---

### Hari 7 — Deployment, Dokumentasi & Polish Portofolio (5 Jam)
**Target:** Live URL aktif, README rapi, siap dicantumkan di CV & LinkedIn.
- [x] **(Jam 1–2)** Deploy aplikasi ke Streamlit Community Cloud ([https://ecommerce-order-intelligence-marketing.streamlit.app/](https://ecommerce-order-intelligence-marketing.streamlit.app/)), lalu lakukan **Smoke Test** dari *incognito* / HP untuk memastikan semua tab & grafik aman.
- [x] **(Jam 3–4)** Tulis `README.md` bergaya *case study*:
  - [x] Masalah bisnis & deskripsi dataset (20.848 transaksi Des 2023 – Nov 2025).
  - [x] Diagram arsitektur alur sistem (Python/Pandas → ML + SHAP → Dashboard).
  - [x] Temuan kualitas data (penanganan 2 bulan tanggal kosong & pencegahan *data leakage* `total_pembayaran` + 5 fitur *post-outcome*).
  - [x] Ringkasan hasil evaluasi model (*time-based split*) & dampak simulasi ROI.
  - [x] Tangkapan layar (*screenshot*) dashboard di folder `assets/`.
  - [x] Keterbatasan proyek & rencana pengembangan (misal perluasan ke RFM & CLV jika nanti tersedia `customer_id`).
- [x] **(Jam 5)** Cek `.gitignore` (izinkan 3 artifact deployment, tetap abaikan `data/raw/`), pin `requirements.txt`, lalu siapkan *bullet points* ringkas untuk CV dan LinkedIn.