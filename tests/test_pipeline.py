"""Automated sanity and edge-case tests for feature engineering, prediction pipeline, and business rules."""

import math
import pandas as pd

from src.build_features import LEAKAGE_AND_ID_COLUMNS, build_features, extract_year_month_from_filename
from src.business_rules import recommend_action, simulate_subsidy_roi
from src.predict_pipeline import build_input_features, load_model_artifact, predict_single_order


def test_output_validity():
    sample_order = {
        "total_jumlah_item": 2,
        "total_berat_gr": 1000,
        "total_diskon": 0,
        "jumlah_kategori_produk": 1,
        "estimasi_ongkir": 10000,
        "waktu_pesanan_dibuat": "2025-10-10 14:30",
        "kategori_produk": "Celengan",
        "opsi_pengiriman": "Reguler (Cashless)-SPX Standard",
        "metode_pembayaran": "Saldo ShopeePay",
        "kota_kabupaten": "KAB. BOGOR",
        "provinsi": "JAWA BARAT",
    }
    result = predict_single_order(sample_order, top_n_shap=3)

    assert set(result.keys()) == {
        "cancel_probability",
        "is_high_risk",
        "region_segment",
        "top_reasons",
        "recommendation",
    }
    prob = result["cancel_probability"]
    assert isinstance(prob, float)
    assert not math.isnan(prob)
    assert 0.0 <= prob <= 1.0
    assert len(result["top_reasons"]) == 3
    assert set(result["recommendation"].keys()) == {"risk_level", "action_title", "action_detail"}


def test_extreme_cases_risk_ordering():
    low_risk_order = {
        "total_jumlah_item": 1,
        "total_berat_gr": 300,
        "total_diskon": 0,
        "jumlah_kategori_produk": 1,
        "estimasi_ongkir": 8000,
        "waktu_pesanan_dibuat": "2025-10-13 10:00",
        "kategori_produk": "Celengan",
        "opsi_pengiriman": "Reguler (Cashless)-JNE Reguler",
        "metode_pembayaran": "Saldo ShopeePay",
        "kota_kabupaten": "KAB. BOGOR",
        "provinsi": "JAWA BARAT",
    }
    high_risk_order = {
        "total_jumlah_item": 5,
        "total_berat_gr": 20000,
        "total_diskon": 0,
        "jumlah_kategori_produk": 3,
        "estimasi_ongkir": 60000,
        "waktu_pesanan_dibuat": "2025-10-17 22:00",
        "kategori_produk": "Keranjang",
        "opsi_pengiriman": "Hemat Kargo",
        "metode_pembayaran": "Online Payment",
        "kota_kabupaten": "KOTA BALIKPAPAN",
        "provinsi": "KALIMANTAN TIMUR",
    }

    res_low = predict_single_order(low_risk_order)
    res_high = predict_single_order(high_risk_order)

    assert res_low["region_segment"] == "Volume Raksasa & Aman"
    assert res_high["region_segment"] == "Risiko Batal & Ongkir Tinggi"
    assert res_high["cancel_probability"] > res_low["cancel_probability"]


def test_edge_cases_unknown_and_missing_values():
    messy_order = {
        "total_jumlah_item": 0,
        "total_berat_gr": 0,
        "total_diskon": None,
        "jumlah_kategori_produk": 0,
        "estimasi_ongkir": None,
        "waktu_pesanan_dibuat": None,
        "kategori_produk": "KategoriBaruXYZ",
        "opsi_pengiriman": "KurirBaru",
        "metode_pembayaran": "CryptoPay",
        "kota_kabupaten": "KOTA ATLANTIS",
        "provinsi": "PROVINSI BARU",
    }
    features_df = build_input_features(messy_order)
    assert features_df.shape == (1, 18)
    assert features_df.loc[0, "rata_berat_per_item_gr"] == 0.0
    assert features_df.loc[0, "is_tanggal_kosong"] == 1

    result = predict_single_order(messy_order)
    assert result["region_segment"] == "Volume Rendah / Unclustered"
    assert 0.0 <= result["cancel_probability"] <= 1.0
    assert not math.isnan(result["cancel_probability"])


def test_roi_simulator_and_business_rules():
    probs = [0.20, 0.48, 0.65, 0.80]
    res_normal = simulate_subsidy_roi(
        probs=probs,
        threshold=0.60,
        promo_budget=100_000,
        subsidy_per_order=10_000,
        save_rate=0.50,
        median_order_value=30_000,
    )
    assert res_normal["flagged_orders"] == 2
    assert res_normal["targeted_orders"] == 2
    assert res_normal["orders_saved"] == 1.0
    assert res_normal["total_cost"] == 20_000.0
    assert res_normal["estimated_revenue_saved"] == 30_000.0
    assert res_normal["net_benefit"] == 10_000.0
    assert res_normal["roi_pct"] == 50.0

    res_zero_budget = simulate_subsidy_roi(probs, 0.60, promo_budget=0, subsidy_per_order=10_000, save_rate=0.5, median_order_value=30_000)
    assert res_zero_budget["targeted_orders"] == 0
    assert res_zero_budget["roi_pct"] == 0.0

    res_high_th = simulate_subsidy_roi(probs, 0.95, promo_budget=100_000, subsidy_per_order=10_000, save_rate=0.5, median_order_value=30_000)
    assert res_high_th["flagged_orders"] == 0
    assert res_high_th["net_benefit"] == 0.0

    action = recommend_action(0.75, "Risiko Batal & Ongkir Tinggi", payment_method="COD (Bayar di Tempat)", estimated_shipping=35000)
    assert action["risk_level"] == "Tinggi"
    assert "Konfirmasi CS Prioritas" in action["action_title"]


def test_build_features_and_no_leakage():
    assert extract_year_month_from_filename("DecemberSales2024.xlsx") == (2024, 12)
    assert extract_year_month_from_filename("JulySales2025.xlsx") == (2025, 7)

    raw_sample = pd.DataFrame([
        {
            "order_id": "ORD_TEST_1",
            "total_qty": 2,
            "total_weight_gr": 1000,
            "total_returned_qty": 0,
            "Total Diskon": 5000,
            "product_categories": "Celengan, Keranjang",
            "num_product_categories": 2,
            "Status Pesanan": "Selesai",
            "Alasan Pembatalan": None,
            "Opsi Pengiriman": "Reguler (Cashless)-SPX Standard",
            "Metode Pembayaran": "Saldo ShopeePay",
            "Kota/Kabupaten": "KAB. BOGOR",
            "Provinsi": "JAWA BARAT",
            "Ongkos Kirim Dibayar oleh Pembeli": 0,
            "Estimasi Potongan Biaya Pengiriman": 10000,
            "Total Pembayaran": 40000,
            "Perkiraan Ongkos Kirim": 10000,
            "Waktu Pesanan Dibuat": None,
            "source_file": "DecemberSales2024.xlsx",
        }
    ])
    feat_df = build_features(raw_sample)
    assert feat_df.loc[0, "tahun_bulan_pesanan"] == "2024-12"
    assert feat_df.loc[0, "is_tanggal_kosong"] == 1
    assert feat_df.loc[0, "split_data"] == "train"
    assert feat_df.loc[0, "is_ada_diskon"] == 1
    assert feat_df.loc[0, "is_multi_kategori"] == 1
    assert feat_df.loc[0, "rata_berat_per_item_gr"] == 500.0

    artifact = load_model_artifact()
    model_features = set(artifact["numeric_features"] + artifact["categorical_features"])
    assert model_features.isdisjoint(set(LEAKAGE_AND_ID_COLUMNS))
    assert len(model_features) == 18


def test_roi_budget_cap_and_medium_low_tiers():
    probs = [0.70, 0.75, 0.80, 0.85, 0.90]
    res_capped = simulate_subsidy_roi(
        probs=probs,
        threshold=0.60,
        promo_budget=25_000,
        subsidy_per_order=10_000,
        save_rate=0.50,
        median_order_value=30_000,
    )
    assert res_capped["flagged_orders"] == 5
    assert res_capped["targeted_orders"] == 2
    assert res_capped["total_cost"] == 20_000.0

    med_sensitive = recommend_action(0.50, "Sensitif Subsidi")
    assert med_sensitive["risk_level"] == "Sedang"
    assert "Subsidi Terbatas" in med_sensitive["action_title"]

    low_normal = recommend_action(0.20, "Tumbuh & Aman")
    assert low_normal["risk_level"] == "Rendah"
    assert low_normal["action_title"] == "Proses Normal"
