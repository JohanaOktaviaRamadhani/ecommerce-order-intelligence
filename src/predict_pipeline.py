"""Inference pipeline for single-order cancellation risk prediction and SHAP explanation."""

from functools import lru_cache
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import shap

from src.business_rules import MEDIUM_RISK_THRESHOLD, recommend_action


ROOT_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = ROOT_DIR / "models" / "cancellation_model.joblib"
SEGMENTS_PATH = ROOT_DIR / "data" / "processed" / "region_segments.csv"
DEFAULT_SEGMENT = "Volume Rendah / Unclustered"


@lru_cache(maxsize=1)
def load_model_artifact() -> dict:
    """Load and cache the trained cancellation model artifact."""
    return joblib.load(MODEL_PATH)


@lru_cache(maxsize=1)
def load_region_segments() -> dict[str, str]:
    """Load and cache city-to-segment mapping from region_segments.csv."""
    df_seg = pd.read_csv(SEGMENTS_PATH, encoding="utf-8-sig")
    return {
        str(row["kota_kabupaten"]).strip().upper(): str(row["segmen_wilayah"]).strip()
        for _, row in df_seg.iterrows()
    }


@lru_cache(maxsize=1)
def _load_shap_explainer() -> tuple[shap.TreeExplainer, list[str]]:
    """Create and cache SHAP TreeExplainer from the trained RandomForest pipeline."""
    artifact = load_model_artifact()
    pipe = artifact["model"]
    prep = pipe.named_steps["prep"]
    clf = pipe.named_steps["clf"]
    feature_names = [name.split("__", 1)[-1] for name in prep.get_feature_names_out()]
    return shap.TreeExplainer(clf), feature_names


def lookup_region_segment(kota_kabupaten: str) -> str:
    """Return regional segment for a city, falling back to Volume Rendah / Unclustered."""
    key = str(kota_kabupaten or "").strip().upper()
    if not key:
        return DEFAULT_SEGMENT
    return load_region_segments().get(key, DEFAULT_SEGMENT)


def _safe_float(value, default: float = 0.0) -> float:
    """Convert numeric input safely, guarding against None/NaN/empty strings."""
    if value is None or value == "":
        return default
    try:
        parsed = float(value)
        return default if np.isnan(parsed) else parsed
    except (TypeError, ValueError):
        return default


def build_input_features(raw_order: dict) -> pd.DataFrame:
    """Build a single-row DataFrame matching the 18 leakage-free features expected by the model."""
    artifact = load_model_artifact()
    expected_cols = artifact["numeric_features"] + artifact["categorical_features"]

    qty = max(_safe_float(raw_order.get("total_jumlah_item"), 0.0), 0.0)
    weight = max(_safe_float(raw_order.get("total_berat_gr"), 0.0), 0.0)
    discount = max(_safe_float(raw_order.get("total_diskon"), 0.0), 0.0)
    num_cats = max(_safe_float(raw_order.get("jumlah_kategori_produk"), 1.0), 0.0)
    est_shipping = max(_safe_float(raw_order.get("estimasi_ongkir"), 0.0), 0.0)

    dt = pd.to_datetime(raw_order.get("waktu_pesanan_dibuat"), errors="coerce")
    if pd.isna(dt):
        is_date_missing = 1
        bulan_pesanan = int(_safe_float(raw_order.get("bulan_pesanan"), 1.0))
        hari_pesanan = np.nan
        jam_pesanan = np.nan
        is_akhir_pekan = np.nan
    else:
        is_date_missing = 0
        bulan_pesanan = int(dt.month)
        hari_pesanan = float(dt.dayofweek)
        jam_pesanan = float(dt.hour)
        is_akhir_pekan = float(dt.dayofweek >= 5)

    row = {
        "total_jumlah_item": qty,
        "total_berat_gr": weight,
        "total_diskon": discount,
        "jumlah_kategori_produk": num_cats,
        "estimasi_ongkir": est_shipping,
        "is_tanggal_kosong": is_date_missing,
        "bulan_pesanan": bulan_pesanan,
        "hari_pesanan": hari_pesanan,
        "jam_pesanan": jam_pesanan,
        "is_akhir_pekan": is_akhir_pekan,
        "is_ada_diskon": int(discount > 0),
        "rata_berat_per_item_gr": (weight / qty) if qty > 0 else 0.0,
        "is_multi_kategori": int(num_cats > 1),
        "kategori_produk": str(raw_order.get("kategori_produk") or "Other"),
        "opsi_pengiriman": str(raw_order.get("opsi_pengiriman") or "Hemat Kargo-SPX Hemat"),
        "metode_pembayaran": str(raw_order.get("metode_pembayaran") or "COD (Bayar di Tempat)"),
        "kota_kabupaten": str(raw_order.get("kota_kabupaten") or ""),
        "provinsi": str(raw_order.get("provinsi") or ""),
    }
    return pd.DataFrame([row])[expected_cols]


def predict_single_order(raw_order: dict, top_n_shap: int = 3) -> dict:
    """Predict cancellation probability, top SHAP reasons, and business recommendation for 1 order."""
    artifact = load_model_artifact()
    pipe = artifact["model"]
    best_threshold = float(artifact["best_threshold"])

    X_input = build_input_features(raw_order)
    cancel_prob = float(np.clip(pipe.predict_proba(X_input)[0, 1], 0.0, 1.0))
    is_high_risk = bool(cancel_prob >= best_threshold)

    region_segment = lookup_region_segment(raw_order.get("kota_kabupaten", ""))

    # Compute local SHAP explanation
    explainer, feature_names = _load_shap_explainer()
    X_transformed = pipe.named_steps["prep"].transform(X_input)
    shap_vals_raw = explainer.shap_values(X_transformed)
    if isinstance(shap_vals_raw, list):
        sv_row = np.asarray(shap_vals_raw[1])[0]
    elif isinstance(shap_vals_raw, np.ndarray) and shap_vals_raw.ndim == 3:
        sv_row = shap_vals_raw[0, :, 1]
    else:
        sv_row = np.asarray(shap_vals_raw)[0]

    top_idx = np.argsort(np.abs(sv_row))[::-1][:top_n_shap]
    top_reasons = [
        {
            "feature": feature_names[i],
            "shap_value": round(float(sv_row[i]), 4),
            "direction": "Meningkatkan Risiko" if sv_row[i] > 0 else "Menurunkan Risiko",
        }
        for i in top_idx
    ]

    recommendation = recommend_action(
        cancel_prob=cancel_prob,
        region_segment=region_segment,
        payment_method=str(raw_order.get("metode_pembayaran") or ""),
        estimated_shipping=_safe_float(raw_order.get("estimasi_ongkir"), 0.0),
        high_threshold=best_threshold,
        medium_threshold=MEDIUM_RISK_THRESHOLD,
    )

    return {
        "cancel_probability": round(cancel_prob, 4),
        "is_high_risk": is_high_risk,
        "region_segment": region_segment,
        "top_reasons": top_reasons,
        "recommendation": recommendation,
    }
