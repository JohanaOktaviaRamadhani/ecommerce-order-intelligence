# E-Commerce Order Intelligence & Profit Protection System

Sistem analitik dan *machine learning* *end-to-end* untuk memahami pola pembatalan pesanan, memetakan profil risiko wilayah pengiriman, memprediksi risiko pembatalan secara *explainable* (**SHAP**), dan mensimulasikan dampak **Net ROI** dari intervensi bisnis (subsidi ongkir terarah & konfirmasi CS prioritas).

> **Status Proyek:** Tahap 2/7 selesai (*Data Audit, Feature Engineering Pipeline & EDA Business Insights*).  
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

---

## Roadmap Pengerjaan

| Hari | Fokus | Output Utama | Status |
|---|---|---|---|
| **Hari 1** | Setup, Data Audit & Feature Engineering | `01_eda_business_insights.ipynb`, `src/build_features.py`, `orders_features.csv` | Selesai |
| **Hari 2** | EDA Mendalam & Business Insights | `01_eda_business_insights.ipynb` (6 insight utama, GMV & *revenue lost*) | Selesai |
| **Hari 3** | Segmentasi Wilayah Pengiriman (K-Means) | `02_regional_segmentation.ipynb`, `region_segments.csv` | Berikutnya |
| **Hari 4** | Pemodelan Prediksi Pembatalan + SHAP | `03_cancellation_modeling_shap.ipynb`, `cancellation_model.joblib` | Terjadwal |
| **Hari 5** | Business Rules, ROI Simulator & Testing | `src/business_rules.py`, `src/predict_pipeline.py`, `tests/test_pipeline.py` | Terjadwal |
| **Hari 6** | Dashboard Interaktif Streamlit (4 Tab) | `app/dashboard.py` | Terjadwal |
| **Hari 7** | Deployment & Finalisasi Studi Kasus | Live URL, tangkapan layar dashboard, dokumentasi akhir | Terjadwal |
