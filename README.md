# E-Commerce Order Intelligence & Profit Protection System

Sistem analitik dan *machine learning* *end-to-end* untuk memahami pola pembatalan pesanan, memetakan profil risiko wilayah pengiriman, memprediksi risiko pembatalan secara *explainable* (**SHAP**), dan mensimulasikan dampak **Net ROI** dari intervensi bisnis (subsidi ongkir terarah & konfirmasi CS prioritas).

> **Status Proyek:** Tahap 6/7 selesai (*Data Audit, Feature Engineering, EDA, Regional Segmentation, ML + SHAP, Business Rules & Streamlit Dashboard*).  
> **Tech Stack:** Python 3.10 · Pandas · NumPy · Scikit-learn · LightGBM · XGBoost · SHAP · Plotly · Streamlit · Pytest

---

## Ringkasan Masalah & Tujuan Bisnis

Dalam operasional *e-commerce*, pembatalan pesanan dan ketidakefisienan subsidi ongkos kirim menggerus margin keuntungan secara langsung. Proyek ini dirancang untuk menjawab empat kebutuhan utama:

1. **Diagnostik Bisnis:** Mengidentifikasi tren penjualan 24 bulan, pola musiman, pemicu pembatalan (*cancellation drivers*), dan potensi *revenue lost*.
2. **Segmentasi Wilayah Pengiriman:** Mengelompokkan kota/kabupaten dan provinsi berdasarkan volume pesanan, tingkat pembatalan, beban ongkir, dan sensitivitas subsidi.
3. **Prediksi Risiko Pembatalan (*Explainable ML*):** Memprediksi probabilitas pembatalan setiap pesanan baru sebelum pengiriman diproses, lengkap dengan penjelasan faktor pendorong (**SHAP**).
4. **Simulasi Intervensi & ROI:** Menerjemahkan skor risiko dan segmen wilayah menjadi rekomendasi aksi operasional serta simulasi proyeksi *revenue saved* dan *net ROI*.

---

## Arsitektur Sistem

```mermaid
flowchart LR
    A["Raw Data<br/>(all_months_clean.csv)"] --> B["Feature Engineering<br/>(src/build_features.py)"]
    B --> C["Processed Dataset<br/>(orders_features.csv)"]
    C --> D["EDA & Insights<br/>(01_eda_business_insights.ipynb)"]
    C --> E["Regional Clustering<br/>(02_regional_segmentation.ipynb)"]
    C --> F["Cancellation ML + SHAP<br/>(03_cancellation_modeling_shap.ipynb)"]
    E --> G["Business Rules & ROI<br/>(src/business_rules.py)"]
    F --> G
    G --> H["Inference Pipeline<br/>(src/predict_pipeline.py)"]
    H --> I["Streamlit Dashboard<br/>(app/dashboard.py)"]
```

---

## Dataset & Hasil Audit Awal

| Atribut | Detail Terverifikasi |
|---|---|
| **Sumber Data** | Kaggle [`bakitacos/indonesia-e-commerce-sales-and-shipping-20232025`](https://www.kaggle.com/datasets/bakitacos/indonesia-e-commerce-sales-and-shipping-20232025) (`data/raw/all_months_clean.csv`, `sep=';'`, `encoding='utf-8-sig'`) |
| **Dimensi Awal** | **20.848 baris × 19 kolom** |
| **Periode Transaksi** | **24 bulan** (`2023-12` s.d. `2025-11`) |
| **Integritas Data** | **0** baris duplikat · **0** duplikat `id_pesanan` · **0** nilai negatif pada kolom numerik |
| **Distribusi Status** | `Selesai`: **17.768 (85,23%)** · `Batal`: **2.830 (13,57%)** · Status aktif/lainnya: **250 (1,20%)** |

### Keputusan Kualitas Data & Pencegahan *Data Leakage*
- **Penanganan Tanggal Kosong (`1.980` baris / `9,50%`):** Seluruhnya berasal dari `DecemberSales2024.xlsx` (`1.214` baris) dan `JulySales2025.xlsx` (`766` baris). Untuk menjaga kontinuitas 24 bulan tanpa mengarang jam/hari transaksi, `tahun_pesanan`, `bulan_pesanan`, dan `tahun_bulan_pesanan` (`2024-12` & `2025-07`) diekstrak dari `file_sumber`, diberi flag `is_tanggal_kosong = 1`, sementara fitur `hari_pesanan`, `jam_pesanan`, dan `is_akhir_pekan` dibiarkan `NaN`.
- **Time-Based Split (tanpa *random shuffle*):**
  - `train` (`2023-12` s.d. `2025-07`): **16.439** pesanan final (`is_batal` = **14,68%**)
  - `test` (`2025-08` s.d. `2025-11`): **4.159** pesanan final (`is_batal` = **10,00%**)
- **Strict Leakage Guard:** Kolom `total_pembayaran`, `alasan_pembatalan`, `total_retur_item`, `status_pesanan`, `id_pesanan`, dan `file_sumber` dipertahankan untuk keperluan EDA dan audit omzet, namun **dilarang keras** masuk ke matriks fitur `X` saat pelatihan model.

---

## Temuan Bisnis Utama (Hasil EDA)

- **GMV & Dampak Finansial:** Total omzet kotor pesanan `Selesai` selama 24 bulan (**`gmv_selesai`**) mencapai **Rp1.045.550.734**, sementara 2.830 pesanan `Batal` setara estimasi konservatif **Revenue Lost Rp74.706.340** (berbasis median nilai pesanan `Selesai > 0` Rp26.398; atau **Rp167.113.328** berbasis rata-rata). Total `subsidi_ongkir` yang keluar untuk pesanan `Selesai` mencapai **Rp221.036.638**.
- **Tren & Pergeseran Pola (*Concept Drift*):** Rasio pembatalan turun dari **14,68%** pada periode `train` (`2023-12` s.d. `2025-07`) menjadi **10,00%** pada periode `test` (`2025-08` s.d. `2025-11`).
- **Hari Promo & Pola Waktu:** Top 7 tanggal tersibuk adalah tanggal kembar (`10.10`, `7.7`, `6.6`, `9.9`, `8.8`, `2.2`, `11.11`), namun rasio batalnya lebih rendah (**12,33%**) dibanding hari biasa (**13,93%**). **Senin** paling aman (**12,83%**), sedangkan **Jumat** (**14,72%**) dan **Minggu** (**14,55%**) paling rawan batal.
- **Alasan Batal & Metode Bayar:** **43,11%** pembatalan dipicu pembeli (*berubah pikiran* **23,39%** & *ubah pesanan* **19,72%**). **Saldo ShopeePay** paling aman (**8,79%** batal) dan **COD** stabil (**13,58%**), sedangkan **Online Payment (18,73%)**, **SPayLater (15,01%)**, **Indomaret/i.Saku (48,84%)**, dan **Alfamart (47,22%)** jauh lebih rentan batal.
- **Ongkir, Berat & Wilayah Risiko:** Pesanan `Batal` memiliki median `estimasi_ongkir` **60% lebih mahal** (**Rp16.000** vs **Rp10.000**) dan bobot lebih berat (**600 gr** vs **500 gr**). Wilayah luar Jawa mencatat rasio batal jauh lebih tinggi (**Sumatera Utara 20,13%**, **Riau 18,83%**; level kota `>= 30` pesanan: **Kota Balikpapan 31,58%**, **Kab. Badung 28,57%**, **Kota Pontianak 28,57%**).

---

## Segmentasi Wilayah Pengiriman (K-Means, `K = 4`)

Pemodelan klaster dilakukan di `notebooks/02_regional_segmentation.ipynb` menggunakan `RobustScaler` pada 5 fitur (`total_pesanan`, `rasio_batal`, `median_nilai_pesanan`, `median_estimasi_ongkir`, `rata_rasio_subsidi`) terhadap **159 kota/kabupaten** dengan minimal 20 pesanan final (mencakup **90,99%** pesanan final; *Silhouette Score* = **0,4371**), sedangkan **265 kota** lainnya masuk kategori `Volume Rendah / Unclustered`:

| `segmen_wilayah` | Jumlah Kota | Karakteristik Median & Kisaran Ongkir | Fokus Strategi |
|---|---:|---|---|
| **Volume Raksasa & Aman** | **3** | 1.135 pesanan, batal **11,0%**, ongkir **Rp8.000–Rp9.500** (median Rp8.500) | Pertahankan efisiensi operasional & kecepatan kirim; tidak perlu tambahan subsidi. |
| **Tumbuh & Aman** | **11** | 623 pesanan, batal **11,8%**, ongkir **Rp8.000–Rp10.500** (median Rp10.000) | Jaga kuota gratis ongkir standar (76,5%) & dorong *repeat order* / *bundling*. |
| **Sensitif Subsidi** | **106** | 48 pesanan, batal **12,6%**, ongkir **Rp7.500–Rp37.500** (median Rp16.000), subsidi **74,6%** | Pertahankan subsidi ongkir terarah dengan syarat minimum belanja. |
| **Risiko Batal & Ongkir Tinggi** | **39** | 27 pesanan, batal **23,1%**, ongkir **Rp16.000–Rp38.000** (median Rp33.500) | Konfirmasi CS prioritas, dorong pembayaran non-COD / instan, & subsidi bersyarat berbasis skor ML. |
| **Volume Rendah / Unclustered** | **265** | `< 20` pesanan final, ongkir **Rp6.750–Rp522.350** (median Rp35.500) | Hindari subsidi merata; gunakan intervensi berbasis skor risiko per pesanan. |

Output tersimpan di `data/processed/region_segments.csv` (**424 baris × 12 kolom**) dan `models/region_scaler_kmeans.joblib`.

---

## Prediksi Pembatalan Pesanan & Interpretasi SHAP (`Random Forest`)

Pemodelan dilakukan di `notebooks/03_cancellation_modeling_shap.ipynb` pada **20.598 pesanan final** menggunakan **18 fitur bebas *leakage*** (**13 numerik + 5 kategorikal**) setelah membuang kolom pasca-transaksi, 5 fitur *post-outcome* ongkir/subsidi (yang bernilai `0` pada 100% pesanan `Batal`), serta `tahun_pesanan`.

### Perbandingan 5 Algoritma (Time-Based Test Set: `2025-08` s.d. `2025-11`, `n = 4.159`)

| Model | CV PR-AUC (Train) | Test PR-AUC | Gap CV–Test PR-AUC | Test ROC-AUC | Test Acc (th=0.50) | Test F1 Macro |
|---|---:|---:|---:|---:|---:|---:|
| **Random Forest** | 0,5406 ± 0,0220 | **0,4183** | **0,1223** | 0,7255 | 83,55% | **0,6260** |
| **Extra Trees** | 0,5454 ± 0,0161 | 0,4178 | 0,1276 | **0,7278** | 77,40% | 0,5917 |
| **XGBoost** | **0,5654 ± 0,0169** | 0,4052 | 0,1602 | 0,7115 | **84,83%** | 0,6212 |
| **HistGradientBoosting** | 0,5537 ± 0,0205 | 0,3949 | 0,1588 | 0,6835 | 82,52% | 0,6079 |
| **LightGBM** | 0,5464 ± 0,0156 | 0,3891 | 0,1573 | 0,6868 | 84,35% | 0,6191 |

- **Model Terpilih & Threshold Tuning:** **Random Forest** (`best_threshold = 0,60`) dipilih karena paling unggul dan stabil di *time-based test set* (**4,2×** lebih baik dari baseline acak `0,1000`). Pada `threshold = 0,60`, model hanya menandai **149 pesanan (3,58%)** dengan **Precision `71,14%`**, **Recall `25,48%`**, dan **F1 (`Batal`) `0,3752`** (eksperimen tambahan dengan `TargetEncoder` & `RandomizedSearchCV` tidak mengalahkan stabilitas Baseline OneHot).
- **Top 5 Fitur Penggerak Risiko (SHAP):** `opsi_pengiriman_Hemat Kargo`, `opsi_pengiriman_Hemat Kargo-SPX Hemat`, `estimasi_ongkir`, `opsi_pengiriman_Reguler (Cashless)-SPX Standard`, dan `metode_pembayaran_Saldo ShopeePay`.
- **Artifact Model:** Tersimpan di `models/cancellation_model.joblib`.

---

## Business Rules, Inference Pipeline & Automated Testing

- **`src/business_rules.py`:** Mengimplementasikan sistem **3-Tier Risiko** (`Tinggi >= 0,60`, `Sedang 0,45–0,59`, `Rendah < 0,45`) yang memetakan skor probabilitas dan `segmen_wilayah` ke aksi operasional spesifik, serta fungsi `simulate_subsidy_roi(...)` untuk menghitung proyeksi *revenue saved* dan *net ROI*.
- **`src/predict_pipeline.py`:** Menyediakan `predict_single_order(...)` yang membaca artifact model dan segmen wilayah dengan `@lru_cache`, menyusun 18 fitur bebas *leakage*, dan mengembalikan probabilitas batal, *top 3* alasan SHAP, serta rekomendasi aksi.
- **`tests/test_pipeline.py`:** 4 skenario *sanity & edge-case testing* (`pytest -v` → **4 passed**).

---

## Struktur Repositori

```text
ecommerce-order-intelligence/
├── data/
│   ├── raw/                                # Dataset mentah (di-gitignore)
│   └── processed/                          # Hasil olahan (orders_features.csv, region_segments.csv)
├── notebooks/
│   ├── 01_eda_business_insights.ipynb      # Audit data & analisis insight bisnis
│   ├── 02_regional_segmentation.ipynb      # Segmentasi wilayah pengiriman (K-Means)
│   └── 03_cancellation_modeling_shap.ipynb # Pemodelan ML, evaluasi & SHAP
├── src/
│   ├── __init__.py
│   ├── build_features.py                   # Pipeline standarisasi & feature engineering (Pandas)
│   ├── business_rules.py                   # Aturan rekomendasi aksi & simulator ROI
│   └── predict_pipeline.py                 # Pipeline inferensi 1 pesanan baru
├── models/                                 # Artifact model terlatih (.joblib)
├── tests/
│   └── test_pipeline.py                    # Pengujian otomatis sanity & edge-case (pytest)
├── app/
│   └── dashboard.py                        # Dashboard interaktif Streamlit (4 tab)
├── .gitignore
├── requirements.txt
├── todo.md                                 # Pelacakan progres eksekusi harian
└── README.md
```

---

## Panduan Setup & Eksekusi

### 1. Siapkan Environment
```powershell
git clone <repository-url>
cd ecommerce-order-intelligence
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 2. Jalankan Pipeline *Feature Engineering*
Letakkan `all_months_clean.csv` di `data/raw/`, lalu jalankan:
```powershell
python src/build_features.py
```
Output yang dihasilkan: `data/processed/orders_features.csv` (**20.848 baris × 35 kolom**).

### 3. Jalankan Dashboard Interaktif Streamlit
```powershell
streamlit run app/dashboard.py
```
Dashboard menyediakan 4 tab ramah non-teknis: **Ringkasan Eksekutif**, **Cek Risiko Pesanan** (validasi input real-time, 3 preset kasus, Gauge Chart & Top 5 alasan SHAP), **Simulasi Budget & ROI** (kurva sensitivitas threshold), dan **Uji Akurasi Sistem** (slider threshold dinamis & matriks ketepatan).

---

## Roadmap Pengerjaan

| Hari | Fokus | Output Utama | Status |
|---|---|---|---|
| **Hari 1** | Setup, Data Audit & Feature Engineering | `01_eda_business_insights.ipynb`, `src/build_features.py`, `orders_features.csv` | Selesai |
| **Hari 2** | EDA Mendalam & Business Insights | `01_eda_business_insights.ipynb` (6 insight utama, GMV & *revenue lost*) | Selesai |
| **Hari 3** | Segmentasi Wilayah Pengiriman (K-Means) | `02_regional_segmentation.ipynb`, `region_segments.csv`, `region_scaler_kmeans.joblib` | Selesai |
| **Hari 4** | Pemodelan Prediksi Pembatalan + SHAP | `03_cancellation_modeling_shap.ipynb`, `cancellation_model.joblib` | Selesai |
| **Hari 5** | Business Rules, ROI Simulator & Testing | `src/business_rules.py`, `src/predict_pipeline.py`, `tests/test_pipeline.py` (4/4 passed) | Selesai |
| **Hari 6** | Dashboard Interaktif Streamlit (4 Tab) | `app/dashboard.py` (4 tab interaktif, preset kasus, ROI simulator & gauge risiko) | Selesai |
| **Hari 7** | Deployment & Finalisasi Studi Kasus | Live URL, tangkapan layar dashboard, dokumentasi akhir | Berikutnya |
