# E-Commerce Order Intelligence & Profit Protection System

Sistem analitik dan *machine learning* *end-to-end* untuk memetakan pola pembatalan pesanan, mengelompokkan risiko wilayah pengiriman, memprediksi risiko pembatalan secara *explainable* (**SHAP**), dan mensimulasikan **Net ROI** intervensi bisnis (subsidi ongkir bersyarat & konfirmasi CS prioritas).

> **Live Demo:** [https://ecommerce-order-intelligence-marketing.streamlit.app/](https://ecommerce-order-intelligence-marketing.streamlit.app/)  
> **Tech Stack:** Python 3.10 · Pandas · NumPy · Scikit-learn · SHAP · Plotly · Streamlit · Pytest

---

## Ringkasan Masalah & Solusi End-to-End

Dalam operasional *e-commerce*, pembatalan pesanan menggerus omzet sekaligus membuang beban subsidi promosi. Proyek ini dibangun untuk menjawab empat kebutuhan bisnis secara terintegrasi:

1. **Diagnostik Bisnis (EDA):** Membedah 24 bulan transaksi (`20.848` pesanan) — menghitung GMV aktual (`Rp1,05 miliar`), estimasi konservatif *revenue lost* (`Rp74,71 juta`), serta mengidentifikasi pemicu pembatalan.
2. **Segmentasi Wilayah Pengiriman (K-Means, `K = 4`):** Mengelompokkan `424` kota/kabupaten menjadi 5 segmen aksi bisnis (`Volume Raksasa & Aman`, `Tumbuh & Aman`, `Sensitif Subsidi`, `Risiko Batal & Ongkir Tinggi`, dan `Volume Rendah / Unclustered`).
3. **Prediksi Risiko Pembatalan (*Explainable ML*):** Memprediksi probabilitas pembatalan setiap pesanan baru saat masuk menggunakan `Random Forest` bebas *data leakage* beserta top alasan pendorongnya (**SHAP**).
4. **Sistem 3-Tier Risiko & ROI Simulator:** Menerjemahkan skor probabilitas + segmen wilayah menjadi rekomendasi tindakan operasional dan simulasi *Net Benefit* / *ROI %* sebelum budget promo dikeluarkan.

---

## Arsitektur Sistem

```mermaid
flowchart LR
    A["Raw Data<br/>(all_months_clean.csv)"] --> B["Feature Engineering<br/>(src/build_features.py)"]
    B --> C["Processed Dataset<br/>(orders_features.csv)"]
    C --> D["EDA & Insights<br/>(01_eda_business_insights.ipynb)"]
    C --> E["Regional Clustering<br/>(02_regional_segmentation.ipynb)"]
    C --> F["Cancellation ML + SHAP<br/>(03_cancellation_modeling_shap.ipynb)"]
    E --> G["3-Tier Business Rules & ROI<br/>(src/business_rules.py)"]
    F --> G
    G --> H["Inference Pipeline<br/>(src/predict_pipeline.py)"]
    H --> I["Streamlit Dashboard<br/>(app/dashboard.py)"]
```

---

## Preview Dashboard (4 Tab Interaktif)

| Tab | Fokus & Fitur Utama |
|---|---|
| **1. Ringkasan Eksekutif** | KPI utama, insight dinamis, tren 24 bulan, peta risiko wilayah, dan Top 12 faktor SHAP |
| **2. Cek Risiko Pesanan** | Form validasi *real-time*, 3 preset kasus, Gauge Speedometer, dan Top 5 alasan SHAP lokal |
| **3. Simulasi Budget & ROI** | Mode Hemat (`0,60`) vs Luas (`0,45`), kartu *Net Benefit*, dan kurva sensitivitas *threshold* |
| **4. Uji Akurasi Sistem** | Benchmark 5 algoritma, kurva ROC/PR, dan *Confusion Matrix* dinamis |

### 1. Ringkasan Eksekutif
![Ringkasan Eksekutif](assets/01_executive_overview.png)

### 2. Cek Risiko Pesanan
![Cek Risiko Pesanan](assets/02_order_risk_checker.png)

### 3. Simulasi Budget & ROI
![Simulasi Budget & ROI](assets/03_roi_simulator.png)

### 4. Uji Akurasi Sistem
![Uji Akurasi Sistem](assets/04_model_lab.png)

---

## Temuan Penting Audit Data & Pemodelan

### 1. Audit *Post-Outcome Data Leakage* & Kualitas Data
- **Sumber Data:** Kaggle [`bakitacos/indonesia-e-commerce-sales-and-shipping-20232025`](https://www.kaggle.com/datasets/bakitacos/indonesia-e-commerce-sales-and-shipping-20232025) (`20.848` baris, Des 2023 – Nov 2025, `0` duplikat).
- **Penanganan Tanggal Kosong (`1.980` baris / `9,50%`):** Pada `DecemberSales2024.xlsx` dan `JulySales2025.xlsx`, jam transaksi kosong; bulan diekstrak dari `file_sumber` dengan flag `is_tanggal_kosong = 1`, sementara fitur jam/hari diimputasi median.
- **Pembuangan 5 Fitur *Post-Outcome Leakage* + `tahun_pesanan`:** Audit membuktikan `ongkir_dibayar` dan `subsidi_ongkir` bernilai `0` pada **100% pesanan `Batal`** (sempat menghasilkan skor palsu `ROC-AUC = 0,9989`). Keduanya beserta 3 fitur turunannya (`rasio_subsidi_ongkir`, `selisih_ongkir`, `is_gratis_ongkir`) serta `tahun_pesanan` dibuang sehingga tersisa **18 fitur bersih** (`13` numerik + `5` kategorikal).

### 2. Evaluasi Jujur (*Time-Based Split*: Train `<= 2025-07` | Test `>= 2025-08`)

| Model | CV PR-AUC (Train) | Test PR-AUC | Gap CV–Test PR-AUC | Test ROC-AUC | Test F1 Macro (th=0.50) |
|---|---:|---:|---:|---:|---:|
| **Random Forest (Terpilih)** | 0,5406 ± 0,0220 | **0,4183** | **0,1223** | 0,7255 | **0,6260** |
| **Extra Trees** | 0,5454 ± 0,0161 | 0,4178 | 0,1276 | **0,7278** | 0,5917 |
| **XGBoost** | **0,5654 ± 0,0169** | 0,4052 | 0,1602 | 0,7115 | 0,6212 |
| **HistGradientBoosting** | 0,5537 ± 0,0205 | 0,3949 | 0,1588 | 0,6835 | 0,6079 |
| **LightGBM** | 0,5464 ± 0,0156 | 0,3891 | 0,1573 | 0,6868 | 0,6191 |

- **Random Forest** (`Test PR-AUC = 0,4183`, **~4,2×** lebih baik dari baseline acak `0,1000`) dipilih karena paling stabil. Pada `best_threshold = 0,60`, **Precision mencapai `71,14%`** dan **Recall `25,48%`** dengan hanya menandai **149 pesanan (`3,58%`)** dari total *test set*.
- **Arsitektur 3-Tier Risiko (`src/business_rules.py`):**
  - **Tinggi (`>= 0,60`):** Intervensi CS prioritas / dorong Non-COD / subsidi bersyarat sesuai `segmen_wilayah`.
  - **Sedang (`0,45–0,59`):** Pengingat otomatis & subsidi terbatas pada wilayah sensitif.
  - **Rendah (`< 0,45`):** Proses normal.
  *(Catatan: `segmen_wilayah` hanya dipakai di layer *business rules*, bukan fitur `X` model ML, untuk mencegah *target leakage*.)*

---

## Keterbatasan Data & Rencana Pengembangan (v2)
- **Tidak ada `customer_id`:** Model belum dapat melacak riwayat pembatalan berulang per pembeli (fitur RFM/CLV & *repeat-cancel rate*).
- **Tidak ada harga produk awal sebelum batal:** `total_pembayaran` bernilai `0` pada pesanan `Batal`, sehingga simulasi ROI menggunakan estimasi nilai wajar pesanan `Selesai` (median `Rp26.398`) yang dapat disesuaikan di dashboard.
- **Rencana v2:** Integrasi *customer behavioral features* dan harga produk saat *checkout* untuk mendorong `PR-AUC` melampaui `0,42`, serta *monitoring drift* berkala.

---

## Cara Menjalankan Secara Lokal

1. **Install dependencies (versi terkunci sesuai `.venv`):**
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   pip install -r requirements.txt
   ```

2. **Jalankan *automated tests* (`pytest`):**
   ```powershell
   pytest -v
   ```

3. **Jalankan Dashboard Streamlit:**
   ```powershell
   streamlit run app/dashboard.py
   ```
