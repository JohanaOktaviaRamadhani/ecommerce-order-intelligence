"""Business rules and ROI simulation logic for order cancellation mitigation."""

from typing import Iterable
import numpy as np


HIGH_RISK_THRESHOLD = 0.60
MEDIUM_RISK_THRESHOLD = 0.45


def recommend_action(
    cancel_prob: float,
    region_segment: str,
    payment_method: str = "",
    estimated_shipping: float = 0.0,
    high_threshold: float = HIGH_RISK_THRESHOLD,
    medium_threshold: float = MEDIUM_RISK_THRESHOLD,
) -> dict:
    """Map cancellation probability and regional segment to an operational action."""
    prob = float(np.clip(cancel_prob, 0.0, 1.0))
    segment = str(region_segment or "").strip()
    is_cod = "cod" in str(payment_method or "").lower()

    if prob >= high_threshold:
        risk_level = "Tinggi"
        if segment == "Risiko Batal & Ongkir Tinggi":
            action_title = "Konfirmasi CS Prioritas & Dorong Non-COD"
            cod_note = " Pesanan COD pada wilayah ini perlu verifikasi alamat & komitmen bayar." if is_cod else ""
            action_detail = (
                f"Probabilitas batal tinggi ({prob:.1%}) di wilayah berisiko dengan ongkir estimasi "
                f"Rp{estimated_shipping:,.0f}. Lakukan konfirmasi CS prioritas sebelum kirim dan arahkan "
                f"ke pembayaran instan/non-COD.{cod_note}"
            )
        elif segment == "Sensitif Subsidi":
            action_title = "Berikan Subsidi Ongkir Bersyarat"
            action_detail = (
                f"Probabilitas batal tinggi ({prob:.1%}) di wilayah sensitif subsidi. Tawarkan voucher "
                "subsidi ongkir terbatas dengan syarat konfirmasi pesanan agar transaksi tidak batal."
            )
        else:
            action_title = "Verifikasi Pesanan & Follow-up Cepat"
            action_detail = (
                f"Probabilitas batal tinggi ({prob:.1%}). Lakukan follow-up cepat via chat/telepon CS "
                "untuk memastikan detail item, alamat, dan opsi pengiriman sudah sesuai."
            )
    elif prob >= medium_threshold:
        risk_level = "Sedang"
        if segment in ("Sensitif Subsidi", "Risiko Batal & Ongkir Tinggi"):
            action_title = "Pengingat Otomatis & Subsidi Terbatas"
            action_detail = (
                f"Risiko batal menengah ({prob:.1%}) di segmen {segment}. Kirim pengingat pembayaran/"
                "konfirmasi otomatis dan siapkan subsidi ongkir ringan jika diperlukan."
            )
        else:
            action_title = "Pengingat Otomatis / Monitoring"
            action_detail = (
                f"Risiko batal menengah ({prob:.1%}). Kirim notifikasi pengingat otomatis tanpa perlu "
                "intervensi CS manual."
            )
    else:
        risk_level = "Rendah"
        action_title = "Proses Normal"
        action_detail = (
            f"Risiko batal rendah ({prob:.1%}). Lanjutkan pemrosesan dan pengiriman pesanan seperti biasa."
        )

    return {
        "risk_level": risk_level,
        "action_title": action_title,
        "action_detail": action_detail,
    }


def simulate_subsidy_roi(
    probs: Iterable[float],
    threshold: float,
    promo_budget: float,
    subsidy_per_order: float,
    save_rate: float,
    median_order_value: float,
) -> dict:
    """Simulate subsidy intervention ROI given predicted cancellation probabilities."""
    probs_arr = np.asarray(list(probs), dtype=float)
    flagged_orders = int(np.sum(probs_arr >= threshold)) if probs_arr.size > 0 else 0

    if promo_budget <= 0 or subsidy_per_order <= 0 or flagged_orders == 0:
        return {
            "flagged_orders": flagged_orders,
            "targeted_orders": 0,
            "orders_saved": 0.0,
            "estimated_revenue_saved": 0.0,
            "total_cost": 0.0,
            "net_benefit": 0.0,
            "roi_pct": 0.0,
        }

    clamped_save_rate = float(np.clip(save_rate, 0.0, 1.0))
    max_affordable = int(promo_budget // subsidy_per_order)
    targeted_orders = min(flagged_orders, max_affordable)

    total_cost = float(targeted_orders * subsidy_per_order)
    orders_saved = round(float(targeted_orders * clamped_save_rate), 2)
    estimated_revenue_saved = round(float(orders_saved * max(median_order_value, 0.0)), 2)
    net_benefit = round(estimated_revenue_saved - total_cost, 2)
    roi_pct = round((net_benefit / total_cost) * 100, 2) if total_cost > 0 else 0.0

    return {
        "flagged_orders": flagged_orders,
        "targeted_orders": targeted_orders,
        "orders_saved": orders_saved,
        "estimated_revenue_saved": estimated_revenue_saved,
        "total_cost": round(total_cost, 2),
        "net_benefit": net_benefit,
        "roi_pct": roi_pct,
    }
