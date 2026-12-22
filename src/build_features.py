"""Feature engineering pipeline for e-commerce order intelligence.

Transforms raw CSV order data into a standardized, leakage-aware CSV dataset
for EDA, regional segmentation, and cancellation modeling.
"""

from pathlib import Path
import re
import numpy as np
import pandas as pd


COLUMN_RENAME_MAP = {
    "order_id": "id_pesanan",
    "total_qty": "total_jumlah_item",
    "total_weight_gr": "total_berat_gr",
    "total_returned_qty": "total_retur_item",
    "Total Diskon": "total_diskon",
    "product_categories": "kategori_produk",
    "num_product_categories": "jumlah_kategori_produk",
    "Status Pesanan": "status_pesanan",
    "Alasan Pembatalan": "alasan_pembatalan",
    "Opsi Pengiriman": "opsi_pengiriman",
    "Metode Pembayaran": "metode_pembayaran",
    "Kota/Kabupaten": "kota_kabupaten",
    "Provinsi": "provinsi",
    "Ongkos Kirim Dibayar oleh Pembeli": "ongkir_dibayar",
    "Estimasi Potongan Biaya Pengiriman": "subsidi_ongkir",
    "Total Pembayaran": "total_pembayaran",
    "Perkiraan Ongkos Kirim": "estimasi_ongkir",
    "Waktu Pesanan Dibuat": "waktu_pesanan_dibuat",
    "source_file": "file_sumber",
}

MONTH_NAME_TO_NUM = {
    "january": 1,
    "february": 2,
    "march": 3,
    "april": 4,
    "may": 5,
    "june": 6,
    "july": 7,
    "august": 8,
    "september": 9,
    "october": 10,
    "november": 11,
    "december": 12,
}

# PERHATIAN (DATA LEAKAGE & NON-FITUR):
# Kolom berikut tetap disimpan di dataset hasil untuk kebutuhan EDA/omzet/audit/split,
# tetapi DILARANG keras dimasukkan ke fitur X saat modeling prediksi pembatalan:
# - total_pembayaran, alasan_pembatalan, total_retur_item (leakage pasca-transaksi/batal)
# - ongkir_dibayar, subsidi_ongkir, rasio_subsidi_ongkir, selisih_ongkir, is_gratis_ongkir
#   (post-outcome leakage: pada data ekspor, ongkir_dibayar & subsidi_ongkir = 0 untuk 100% pesanan Batal)
# - id_pesanan, status_pesanan, is_status_final, is_batal (ID & target)
# - file_sumber, waktu_pesanan_dibuat, tahun_bulan_pesanan, tahun_pesanan, split_data (metadata waktu/split)
LEAKAGE_AND_ID_COLUMNS = [
    "id_pesanan",
    "status_pesanan",
    "is_status_final",
    "is_batal",
    "file_sumber",
    "waktu_pesanan_dibuat",
    "tahun_bulan_pesanan",
    "tahun_pesanan",
    "split_data",
    "total_pembayaran",
    "alasan_pembatalan",
    "total_retur_item",
    "ongkir_dibayar",
    "subsidi_ongkir",
    "rasio_subsidi_ongkir",
    "selisih_ongkir",
    "is_gratis_ongkir",
]


def extract_year_month_from_filename(filename: str) -> tuple[int, int]:
    """Extract (year, month) from source filename like 'DecemberSales2024.xlsx'."""
    match = re.match(r"([A-Za-z]+)Sales(\d{4})", str(filename))
    if not match:
        raise ValueError(f"Cannot parse year/month from file_sumber: {filename!r}")
    month_name, year_str = match.groups()
    month_num = MONTH_NAME_TO_NUM.get(month_name.lower())
    if month_num is None:
        raise ValueError(f"Unknown month name {month_name!r} in {filename!r}")
    return int(year_str), month_num


def build_features(df_raw: pd.DataFrame) -> pd.DataFrame:
    """Standardize schema, handle missing dates, create targets, splits, and features."""
    df = df_raw.rename(columns=COLUMN_RENAME_MAP).copy()

    # Parse datetime
    df["waktu_pesanan_dibuat"] = pd.to_datetime(df["waktu_pesanan_dibuat"], errors="coerce")
    is_missing_dt = df["waktu_pesanan_dibuat"].isna()
    df["is_tanggal_kosong"] = is_missing_dt.astype(int)

    # Extract year and month from valid timestamps, fallback to file_sumber when missing
    years = df["waktu_pesanan_dibuat"].dt.year.astype("Int64")
    months = df["waktu_pesanan_dibuat"].dt.month.astype("Int64")

    if is_missing_dt.any():
        parsed_ym = df.loc[is_missing_dt, "file_sumber"].map(extract_year_month_from_filename)
        years.loc[is_missing_dt] = [ym[0] for ym in parsed_ym]
        months.loc[is_missing_dt] = [ym[1] for ym in parsed_ym]

    df["tahun_pesanan"] = years.astype(int)
    df["bulan_pesanan"] = months.astype(int)
    df["tahun_bulan_pesanan"] = (
        df["tahun_pesanan"].astype(str) + "-" + df["bulan_pesanan"].astype(str).str.zfill(2)
    )

    # Intraday/weekday features only for rows with valid waktu_pesanan_dibuat (NaN otherwise)
    valid_dt = ~is_missing_dt
    df["hari_pesanan"] = np.where(valid_dt, df["waktu_pesanan_dibuat"].dt.dayofweek, np.nan)
    df["jam_pesanan"] = np.where(valid_dt, df["waktu_pesanan_dibuat"].dt.hour, np.nan)
    df["is_akhir_pekan"] = np.where(
        valid_dt, (df["waktu_pesanan_dibuat"].dt.dayofweek >= 5).astype(float), np.nan
    )

    # Target labels
    df["is_status_final"] = df["status_pesanan"].isin(["Selesai", "Batal"]).astype(int)
    df["is_batal"] = np.where(
        df["status_pesanan"] == "Batal",
        1.0,
        np.where(df["status_pesanan"] == "Selesai", 0.0, np.nan),
    )

    # Time-based split (Des 2023 - Jul 2025 -> train; Agu 2025 - Nov 2025 -> test)
    df["split_data"] = np.where(df["tahun_bulan_pesanan"] <= "2025-07", "train", "test")

    # Leakage-free engineered features
    df["selisih_ongkir"] = df["estimasi_ongkir"] - df["ongkir_dibayar"]
    df["rasio_subsidi_ongkir"] = np.where(
        df["estimasi_ongkir"] > 0,
        df["subsidi_ongkir"] / df["estimasi_ongkir"],
        0.0,
    )
    df["is_gratis_ongkir"] = (df["ongkir_dibayar"] == 0).astype(int)
    df["is_ada_diskon"] = (df["total_diskon"] > 0).astype(int)
    df["rata_berat_per_item_gr"] = np.where(
        df["total_jumlah_item"] > 0,
        df["total_berat_gr"] / df["total_jumlah_item"],
        0.0,
    )
    df["is_multi_kategori"] = (df["jumlah_kategori_produk"] > 1).astype(int)

    return df


def print_verification(df: pd.DataFrame) -> None:
    """Print verification checks for the engineered feature dataset."""
    unique_months = sorted(df["tahun_bulan_pesanan"].unique())
    final_df = df[df["is_status_final"] == 1]

    print("=== VERIFIKASI ORDERS_FEATURES ===")
    print(f"1. Shape: {df.shape}")
    print(
        f"2. Jumlah bulan unik (tahun_bulan_pesanan): {len(unique_months)} "
        f"({unique_months[0]} s.d. {unique_months[-1]})"
    )
    print(f"3. Jumlah is_tanggal_kosong == 1: {int((df['is_tanggal_kosong'] == 1).sum())}")
    print(
        f"4. Distribusi is_status_final: 1={int((df['is_status_final'] == 1).sum())}, "
        f"0={int((df['is_status_final'] == 0).sum())}"
    )
    print("5. Distribusi split_data & rasio is_batal (khusus is_status_final == 1):")
    for split_name in ["train", "test"]:
        sub_all = df[df["split_data"] == split_name]
        sub_final = final_df[final_df["split_data"] == split_name]
        cancel_rate = sub_final["is_batal"].mean() * 100
        cancel_count = int(sub_final["is_batal"].sum())
        print(
            f"   - {split_name:5s}: total={len(sub_all)}, final={len(sub_final)}, "
            f"batal={cancel_count} ({cancel_rate:.2f}%)"
        )


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    raw_path = root / "data" / "raw" / "all_months_clean.csv"
    out_path = root / "data" / "processed" / "orders_features.csv"

    df_raw = pd.read_csv(raw_path, sep=";", encoding="utf-8-sig")
    df_features = build_features(df_raw)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    df_features.to_csv(out_path, index=False, encoding="utf-8-sig")
    print(f"Saved CSV to: {out_path}")
    print_verification(df_features)


if __name__ == "__main__":
    main()
