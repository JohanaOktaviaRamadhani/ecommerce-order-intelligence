"""Interactive Streamlit dashboard for E-Commerce Order Intelligence & Profit Protection."""

from datetime import datetime
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import shap
import streamlit as st
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.business_rules import (
    HIGH_RISK_THRESHOLD,
    MEDIUM_RISK_THRESHOLD,
    simulate_subsidy_roi,
)
from src.predict_pipeline import load_model_artifact, predict_single_order


st.set_page_config(
    page_title="E-Commerce Order Intelligence",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Palet warna konsisten (Merah khusus risiko/batal/rugi, Hijau aman/untung, Amber perhatian)
COLOR_SAFE = "#10B981"
COLOR_WARN = "#F59E0B"
COLOR_RISK = "#DC2626"
COLOR_INFO = "#2563EB"
COLOR_SKY = "#38BDF8"
COLOR_NAVY = "#1E3A8A"

SEGMENT_COLORS = {
    "Volume Raksasa & Aman": COLOR_SAFE,
    "Tumbuh & Aman": COLOR_INFO,
    "Sensitif Subsidi": COLOR_WARN,
    "Risiko Batal & Ongkir Tinggi": COLOR_RISK,
    "Volume Rendah / Unclustered": "#94A3B8",
}

CUSTOM_CSS = """
<style>
.stApp {
    background-color: #FFFFFF;
    color: #0F172A;
}
section[data-testid="stSidebar"] {
    background-color: #F8FAFC;
    border-right: 1px solid #E2E8F0;
}
.block-container {
    padding-top: 3.5rem;
    padding-bottom: 2.5rem;
}
h1, h2, h3 {
    color: #0F172A;
}

/* Hero Banner Gradient */
.hero-box {
    background: linear-gradient(135deg, #1E3A8A 0%, #1D4ED8 60%, #0284C7 100%);
    border-radius: 14px;
    padding: 1.5rem 1.8rem;
    margin-top: 0.75rem;
    margin-bottom: 1.25rem;
    box-shadow: 0 4px 14px rgba(30, 58, 138, 0.14);
}
.hero-title {
    font-size: 1.75rem;
    font-weight: 800;
    color: #FFFFFF;
    margin: 0 0 0.45rem 0;
    letter-spacing: -0.02em;
}
.hero-subtitle {
    font-size: 0.98rem;
    color: #E0F2FE;
    margin: 0 0 0.85rem 0;
    line-height: 1.55;
    max-width: 920px;
}
.model-badge {
    display: inline-block;
    background-color: rgba(255, 255, 255, 0.18);
    border: 1px solid rgba(255, 255, 255, 0.35);
    color: #FFFFFF;
    font-size: 0.78rem;
    font-weight: 600;
    padding: 0.25rem 0.75rem;
    border-radius: 999px;
}

/* Navigasi Tab — Pill Bar Tegas & Modern */
div[data-baseweb="tab-list"] {
    background-color: #EFF6FF;
    padding: 6px;
    border-radius: 12px;
    gap: 8px;
    border: 1px solid #BFDBFE;
    margin-bottom: 1.25rem;
}
button[data-baseweb="tab"] {
    background-color: transparent;
    color: #1E3A8A;
    font-size: 0.95rem;
    font-weight: 600;
    padding: 10px 18px;
    border-radius: 8px;
    border: none !important;
    transition: all 0.2s ease;
}
button[data-baseweb="tab"]:hover {
    background-color: #DBEAFE;
    color: #1E3A8A;
}
button[data-baseweb="tab"][aria-selected="true"] {
    background-color: #1E3A8A !important;
    color: #FFFFFF !important;
    font-weight: 700;
    box-shadow: 0 2px 6px rgba(30, 58, 138, 0.24);
}
div[data-baseweb="tab-highlight"],
div[data-baseweb="tab-border"] {
    display: none !important;
}

/* Kartu KPI */
div[data-testid="stMetric"] {
    background-color: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-top: 4px solid #2563EB;
    border-radius: 12px;
    padding: 0.95rem 1.1rem;
    box-shadow: 0 1px 4px rgba(15, 23, 42, 0.04);
    transition: transform 0.15s ease, box-shadow 0.15s ease;
}
div[data-testid="stMetric"]:hover {
    transform: translateY(-2px);
    box-shadow: 0 6px 14px rgba(30, 58, 138, 0.08);
}
div[data-testid="stMetricLabel"] {
    color: #475569;
    font-weight: 600;
    font-size: 0.87rem;
}
div[data-testid="stMetricValue"] {
    color: #0F172A;
    font-weight: 800;
}

/* Chip Multiselect Biru Tua */
span[data-baseweb="tag"] {
    background-color: #1E3A8A !important;
    color: #FFFFFF !important;
    border-radius: 6px !important;
}
span[data-baseweb="tag"] svg {
    fill: #FFFFFF !important;
}

/* Kotak Pengantar Tab & Insight Bisnis */
.section-intro {
    background-color: #F8FAFC;
    border: 1px solid #E2E8F0;
    border-left: 4px solid #38BDF8;
    border-radius: 10px;
    padding: 12px 16px;
    margin-bottom: 1.1rem;
    color: #334155;
    font-size: 0.94rem;
    line-height: 1.55;
}
.section-intro b {
    color: #0F172A;
}
.insight-box {
    background-color: #F0F9FF;
    border: 1px solid #BAE6FD;
    border-left: 5px solid #0284C7;
    border-radius: 10px;
    padding: 14px 18px;
    margin: 0.9rem 0 1.2rem 0;
    color: #0F172A;
    font-size: 0.94rem;
    line-height: 1.6;
}
.insight-title {
    color: #1E3A8A;
    font-weight: 700;
    font-size: 0.98rem;
    margin-bottom: 6px;
}

/* Badge & Kartu Aksi Risiko */
.risk-badge-high {
    display: inline-block;
    background-color: #FEE2E2;
    color: #991B1B;
    border: 1px solid #FCA5A5;
    font-weight: 700;
    padding: 0.25rem 0.75rem;
    border-radius: 999px;
    font-size: 0.85rem;
}
.risk-badge-med {
    display: inline-block;
    background-color: #FEF3C7;
    color: #92400E;
    border: 1px solid #FCD34D;
    font-weight: 700;
    padding: 0.25rem 0.75rem;
    border-radius: 999px;
    font-size: 0.85rem;
}
.risk-badge-low {
    display: inline-block;
    background-color: #D1FAE5;
    color: #065F46;
    border: 1px solid #6EE7B7;
    font-weight: 700;
    padding: 0.25rem 0.75rem;
    border-radius: 999px;
    font-size: 0.85rem;
}
.action-card {
    border-radius: 10px;
    padding: 1rem 1.25rem;
    margin-top: 0.65rem;
    margin-bottom: 1rem;
    line-height: 1.55;
}
.sidebar-guide {
    background-color: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-left: 3px solid #1E3A8A;
    border-radius: 8px;
    padding: 10px 12px;
    font-size: 0.86rem;
    color: #334155;
    line-height: 1.55;
}
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


def fmt_rp(value: float) -> str:
    """Format numeric value as Indonesian Rupiah."""
    return f"Rp{value:,.0f}".replace(",", ".")


def humanize_feature_name(raw_name: str) -> str:
    """Convert technical model feature names into plain Indonesian labels."""
    exact_map = {
        "estimasi_ongkir": "Perkiraan Ongkos Kirim",
        "total_berat_gr": "Total Berat Paket (gram)",
        "rata_berat_per_item_gr": "Rata-rata Berat per Item (gram)",
        "total_jumlah_item": "Jumlah Item Dipesan",
        "total_diskon": "Nominal Diskon / Voucher",
        "jumlah_kategori_produk": "Jumlah Kategori Produk",
        "is_ada_diskon": "Menggunakan Diskon / Voucher",
        "is_multi_kategori": "Belanja Multi-Kategori",
        "is_tanggal_kosong": "Jam Pesan Tidak Tercatat",
        "bulan_pesanan": "Bulan Pemesanan",
        "hari_pesanan": "Hari dalam Seminggu",
        "jam_pesanan": "Jam Pemesanan",
        "is_akhir_pekan": "Pesanan Akhir Pekan",
    }
    if raw_name in exact_map:
        return exact_map[raw_name]
    prefixes = [
        ("opsi_pengiriman_", "Pengiriman: "),
        ("metode_pembayaran_", "Metode Bayar: "),
        ("kategori_produk_", "Kategori: "),
        ("kota_kabupaten_", "Kota: "),
        ("provinsi_", "Provinsi: "),
    ]
    for prefix, label in prefixes:
        if raw_name.startswith(prefix):
            val = raw_name[len(prefix):]
            if val == "infrequent_sklearn":
                return f"{label}Lainnya (Jarang)"
            return f"{label}{val}"
    return raw_name.replace("_", " ").title()


@st.cache_data(show_spinner=False)
def load_orders_df() -> pd.DataFrame:
    """Load engineered order features dataset."""
    return pd.read_csv(
        ROOT_DIR / "data" / "processed" / "orders_features.csv",
        parse_dates=["waktu_pesanan_dibuat"],
        low_memory=False,
    )


@st.cache_data(show_spinner=False)
def load_segments_df() -> pd.DataFrame:
    """Load city-level regional segmentation dataset."""
    return pd.read_csv(
        ROOT_DIR / "data" / "processed" / "region_segments.csv",
        encoding="utf-8-sig",
    )


@st.cache_resource(show_spinner=False)
def get_model_artifact() -> dict:
    """Load and cache trained Random Forest model artifact."""
    return load_model_artifact()


@st.cache_data(show_spinner="Menghitung prediksi model pada data uji...")
def compute_test_predictions() -> tuple[np.ndarray, np.ndarray]:
    """Compute and cache predicted cancellation probabilities on the time-based test set."""
    df = load_orders_df()
    artifact = get_model_artifact()
    feature_cols = artifact["numeric_features"] + artifact["categorical_features"]
    test_df = df[(df["split_data"] == "test") & (df["is_status_final"] == 1)].copy()
    probs = artifact["model"].predict_proba(test_df[feature_cols])[:, 1]
    y_true = test_df["is_batal"].astype(int).to_numpy()
    return y_true, probs


@st.cache_data(show_spinner="Menghitung faktor pendorong pembatalan (SHAP)...")
def compute_global_shap(sample_size: int = 500) -> pd.DataFrame:
    """Compute and cache Global SHAP mean |SHAP| values on a stratified test sample."""
    df = load_orders_df()
    artifact = get_model_artifact()
    feature_cols = artifact["numeric_features"] + artifact["categorical_features"]
    test_df = df[(df["split_data"] == "test") & (df["is_status_final"] == 1)].copy()

    X_test = test_df[feature_cols]
    y_test = test_df["is_batal"].astype(int)
    X_sample, _, _, _ = train_test_split(
        X_test,
        y_test,
        train_size=min(sample_size, len(X_test)),
        stratify=y_test,
        random_state=42,
    )

    prep = artifact["model"].named_steps["prep"]
    clf = artifact["model"].named_steps["clf"]
    feature_names = [name.split("__", 1)[-1] for name in prep.get_feature_names_out()]
    X_trans = prep.transform(X_sample)

    explainer = shap.TreeExplainer(clf)
    shap_vals_raw = explainer.shap_values(X_trans)
    if isinstance(shap_vals_raw, list):
        sv_batal = np.asarray(shap_vals_raw[1])
    elif isinstance(shap_vals_raw, np.ndarray) and shap_vals_raw.ndim == 3:
        sv_batal = shap_vals_raw[:, :, 1]
    else:
        sv_batal = np.asarray(shap_vals_raw)

    return (
        pd.DataFrame({
            "fitur_raw": feature_names,
            "fitur": [humanize_feature_name(f) for f in feature_names],
            "mean_abs_shap": np.abs(sv_batal).mean(axis=0),
        })
        .sort_values("mean_abs_shap", ascending=False)
        .reset_index(drop=True)
    )


def render_sidebar(df_orders: pd.DataFrame) -> tuple[str, str, list[str], list[str]]:
    """Render clean sidebar with tab guide, global filters for Tab 1, and data notes."""
    with st.sidebar:
        st.markdown("### 🧭 Panduan Singkat")
        st.markdown(
            """
            <div class="sidebar-guide">
                <b>1. Ringkasan Eksekutif</b><br>Pantau rasio batal, omzet hilang & wilayah rawan.<br>
                <b>2. Cek Risiko Pesanan</b><br>Uji 1 pesanan baru sebelum diproses tim CS.<br>
                <b>3. Simulasi Budget & ROI</b><br>Hitung untung-rugi promo penyelamatan.<br>
                <b>4. Uji Akurasi Sistem</b><br>Cek keandalan model & beban kerja tim CS.
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.markdown("---")
        st.header("Filter Data (Tab 1)")
        st.caption("Biarkan pilihan kosong untuk menampilkan **semua provinsi & metode pembayaran**.")

        months = sorted(df_orders["tahun_bulan_pesanan"].unique())
        start_m, end_m = st.select_slider(
            "Rentang Bulan Pesanan",
            options=months,
            value=(months[0], months[-1]),
            help="Geser untuk memfokuskan periode bulan pada grafik dan KPI di Tab 1.",
        )
        provinces = sorted(df_orders["provinsi"].dropna().unique())
        selected_provs = st.multiselect(
            "Provinsi Tujuan",
            options=provinces,
            default=[],
            placeholder="Semua provinsi (default)",
        )
        pay_methods = sorted(df_orders["metode_pembayaran"].dropna().unique())
        selected_pays = st.multiselect(
            "Metode Pembayaran",
            options=pay_methods,
            default=[],
            placeholder="Semua metode bayar (default)",
        )
        st.markdown("---")
        with st.expander("ℹ️ Catatan Penting Data"):
            st.caption(
                "- **Periode Data:** Des 2023 – Nov 2025 (20.848 pesanan).\n"
                "- **Jam Pesan Kosong:** Pada `2024-12` dan `2025-07`, jam transaksi tidak tersedia di data asli sehingga dikelompokkan berdasarkan nama file laporan.\n"
                "- **Asumsi Nilai Omzet:** Karena data asli tidak mencatat ID pelanggan tetap maupun harga barang setelah dibatalkan, perkiraan omzet hilang memakai nilai belanja tengah (median) dari pesanan yang berhasil selesai."
            )
    return start_m, end_m, selected_provs, selected_pays


def render_tab_overview(
    df_orders: pd.DataFrame,
    df_segments: pd.DataFrame,
    start_m: str,
    end_m: str,
    selected_provs: list[str],
    selected_pays: list[str],
) -> None:
    """Render Tab 1: Executive Overview."""
    st.markdown(
        "**Ringkasan Eksekutif & Kesehatan Operasional:** Gambaran cepat performa toko untuk membantu pemilik bisnis, "
        "tim operasional, dan marketing melihat kapan, di mana, dan mengapa pesanan paling sering dibatalkan."
    )

    mask = (df_orders["tahun_bulan_pesanan"] >= start_m) & (df_orders["tahun_bulan_pesanan"] <= end_m)
    if selected_provs:
        mask &= df_orders["provinsi"].isin(selected_provs)
    if selected_pays:
        mask &= df_orders["metode_pembayaran"].isin(selected_pays)

    dff = df_orders[mask].copy()
    if dff.empty:
        st.warning("Tidak ada pesanan yang cocok dengan filter saat ini. Silakan longgarkan filter di sidebar.")
        return

    dff_final = dff[dff["is_status_final"] == 1]
    n_total = len(dff)
    n_final = len(dff_final)
    n_batal = int((dff["status_pesanan"] == "Batal").sum())
    cancel_rate = (n_batal / n_final * 100) if n_final > 0 else 0.0

    selesai_pos = dff.loc[(dff["status_pesanan"] == "Selesai") & (dff["total_pembayaran"] > 0), "total_pembayaran"]
    median_val = float(selesai_pos.median()) if not selesai_pos.empty else 0.0
    rev_lost = n_batal * median_val
    total_subsidi_selesai = float(dff.loc[dff["status_pesanan"] == "Selesai", "subsidi_ongkir"].sum())

    c1, c2, c3, c4 = st.columns(4)
    c1.metric(
        "Total Pesanan Masuk",
        f"{n_total:,}".replace(",", "."),
        f"{n_final:,} sudah selesai/batal".replace(",", "."),
        delta_color="off",
        help="Jumlah seluruh pesanan yang masuk pada periode & filter terpilih.",
    )
    c2.metric(
        "Rasio Pembatalan",
        f"{cancel_rate:.2f}%",
        f"{n_batal:,} pesanan batal".replace(",", "."),
        delta_color="inverse" if n_batal > 0 else "off",
        help="Dari setiap 100 pesanan yang sudah berstatus akhir, berapa persen yang berakhir batal.",
    )
    c3.metric(
        "Perkiraan Omzet Hilang",
        fmt_rp(rev_lost),
        f"Acuan {fmt_rp(median_val)}/pesanan",
        delta_color="inverse" if rev_lost > 0 else "off",
        help="Estimasi konservatif pemasukan yang lepas akibat pesanan dibatalkan.",
    )
    c4.metric(
        "Total Subsidi Ongkir",
        fmt_rp(total_subsidi_selesai),
        "Untuk pesanan berhasil",
        delta_color="off",
        help="Akumulasi potongan ongkir yang sudah diberikan pada pesanan sukses terkirim.",
    )

    # Dynamic Insight Box
    monthly = (
        dff.groupby("tahun_bulan_pesanan", as_index=False)
        .agg(
            total_pesanan=("id_pesanan", "count"),
            pesanan_final=("is_status_final", "sum"),
            pesanan_batal=("is_batal", lambda s: int(s.fillna(0).sum())),
            is_tanggal_kosong=("is_tanggal_kosong", "max"),
        )
        .sort_values("tahun_bulan_pesanan")
    )
    monthly["rasio_batal_pct"] = np.where(
        monthly["pesanan_final"] > 0,
        (monthly["pesanan_batal"] / monthly["pesanan_final"] * 100).round(2),
        0.0,
    )

    peak_month_row = monthly.loc[monthly["rasio_batal_pct"].idxmax()]
    pay_stats = (
        dff_final.groupby("metode_pembayaran", as_index=False)
        .agg(total=("id_pesanan", "count"), batal=("is_batal", "sum"))
    )
    if not pay_stats.empty:
        pay_stats["rasio_batal_pct"] = (pay_stats["batal"] / pay_stats["total"] * 100).round(2)
        pay_eligible = pay_stats[pay_stats["total"] >= 20]
        risky_pay = (pay_eligible if not pay_eligible.empty else pay_stats).sort_values("rasio_batal_pct", ascending=False).iloc[0]
        st.markdown(
            f"""
            <div class="insight-box">
                <div class="insight-title">💡 Apa Artinya untuk Bisnis?</div>
                Puncak rasio pembatalan terjadi pada bulan <b>{peak_month_row['tahun_bulan_pesanan']}</b> (<b>{peak_month_row['rasio_batal_pct']:.1f}%</b>).
                Metode pembayaran paling rawan batal adalah <b>{risky_pay['metode_pembayaran']}</b> (<b>{risky_pay['rasio_batal_pct']:.1f}%</b> dari {int(risky_pay['total']):,} pesanan).
                Total estimasi omzet yang lepas akibat pembatalan pada filter ini sekitar <b>{fmt_rp(rev_lost)}</b>.
            </div>
            """.replace(",", "."),
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            f"""
            <div class="insight-box">
                <div class="insight-title">💡 Ringkasan Filter Saat Ini</div>
                Terdapat <b>{n_total:,} pesanan</b> pada pilihan filter ini, namun belum ada pesanan yang berstatus akhir (<i>Selesai</i> atau <i>Batal</i>).
            </div>
            """.replace(",", "."),
            unsafe_allow_html=True,
        )

    # Row 1: Monthly Trend (Dual-Axis)
    fig_trend = make_subplots(specs=[[{"secondary_y": True}]])
    bar_colors = [COLOR_WARN if f == 1 else COLOR_INFO for f in monthly["is_tanggal_kosong"]]
    fig_trend.add_trace(
        go.Bar(
            x=monthly["tahun_bulan_pesanan"],
            y=monthly["total_pesanan"],
            name="Jumlah Pesanan",
            marker_color=bar_colors,
            opacity=0.88,
            hovertemplate="Bulan: %{x}<br>Total Pesanan: %{y:,}<extra></extra>",
        ),
        secondary_y=False,
    )
    fig_trend.add_trace(
        go.Scatter(
            x=monthly["tahun_bulan_pesanan"],
            y=monthly["rasio_batal_pct"],
            name="Rasio Batal (%)",
            mode="lines+markers",
            line=dict(color=COLOR_RISK, width=2.8),
            marker=dict(size=7, color=COLOR_RISK),
            hovertemplate="Bulan: %{x}<br>Rasio Batal: %{y:.2f}%<extra></extra>",
        ),
        secondary_y=True,
    )
    fig_trend.update_layout(
        template="plotly_white",
        title="Tren Bulanan: Volume Pesanan vs Rasio Pembatalan",
        xaxis_title="Bulan Pemesanan",
        xaxis_tickangle=-45,
        legend=dict(orientation="h", y=1.12),
        hovermode="x unified",
        height=400,
    )
    fig_trend.update_yaxes(title_text="Jumlah Pesanan", secondary_y=False, showgrid=True, gridcolor="#E2E8F0")
    fig_trend.update_yaxes(title_text="Rasio Batal (%)", secondary_y=True, showgrid=False)
    st.plotly_chart(fig_trend, width="stretch")
    st.caption("Keterangan warna: **Biru** = data waktu normal, **Amber** (`2024-12` & `2025-07`) = bulan diekstrak dari nama file karena jam transaksi kosong di data asli.")

    # Row 2: Payment Method & Top Cancellation Reasons
    col_pay, col_reason = st.columns(2, gap="large")
    with col_pay:
        if pay_stats.empty:
            st.info("Belum ada pesanan berstatus akhir untuk menghitung rasio batal per metode pembayaran.")
        else:
            pay_plot = pay_stats[pay_stats["total"] >= 10].sort_values("rasio_batal_pct")
            if pay_plot.empty:
                pay_plot = pay_stats.sort_values("rasio_batal_pct")
            fig_pay = px.bar(
                pay_plot,
                x="rasio_batal_pct",
                y="metode_pembayaran",
                orientation="h",
                text=pay_plot["rasio_batal_pct"].apply(lambda v: f"{v:.1f}%"),
                color="rasio_batal_pct",
                color_continuous_scale=[COLOR_SAFE, COLOR_WARN, COLOR_RISK],
                title="Rasio Pembatalan per Metode Pembayaran",
                labels={"rasio_batal_pct": "Rasio Batal (%)", "metode_pembayaran": "Metode Pembayaran"},
                template="plotly_white",
            )
            fig_pay.update_layout(
                coloraxis_showscale=False,
                yaxis_title="",
                xaxis_range=[0, max(pay_plot["rasio_batal_pct"].max() * 1.2, 10)],
                xaxis=dict(gridcolor="#E2E8F0"),
            )
            fig_pay.update_traces(textposition="outside", hovertemplate="%{y}<br>Rasio Batal: %{x:.2f}%<extra></extra>")
            st.plotly_chart(fig_pay, width="stretch")
            st.caption("Minimal 10 pesanan. Metode di bagian atas biasanya rawan karena pembeli menunda atau lupa melunasi tagihan.")

    with col_reason:
        batal_only = dff[dff["status_pesanan"] == "Batal"]
        if batal_only.empty:
            st.info("Bagus! Tidak ada pesanan batal pada filter ini.")
        else:
            reason_df = (
                batal_only["alasan_pembatalan"]
                .fillna("Tidak Diketahui")
                .value_counts()
                .head(8)
                .rename_axis("alasan")
                .reset_index(name="jumlah")
            )
            reason_df["persen"] = (reason_df["jumlah"] / len(batal_only) * 100).round(1)
            reason_df["alasan_pendek"] = reason_df["alasan"].str.replace(
                r"^Dibatalkan (oleh Pembeli|secara otomatis oleh sistem|oleh Penjual)\. Alasan:\s*",
                "",
                regex=True,
            )
            reason_df = reason_df.sort_values("jumlah")
            fig_reason = px.bar(
                reason_df,
                x="jumlah",
                y="alasan_pendek",
                orientation="h",
                text=reason_df["persen"].apply(lambda v: f"{v:.1f}%"),
                color_discrete_sequence=[COLOR_RISK],
                title="Top 8 Alasan Pembatalan Pesanan",
                labels={"jumlah": "Jumlah Pesanan Batal", "alasan_pendek": "Alasan"},
                template="plotly_white",
            )
            fig_reason.update_layout(
                yaxis_title="",
                xaxis_range=[0, reason_df["jumlah"].max() * 1.22],
                xaxis=dict(gridcolor="#E2E8F0"),
            )
            fig_reason.update_traces(textposition="outside", hovertemplate="%{y}<br>Jumlah: %{x:,}<extra></extra>")
            st.plotly_chart(fig_reason, width="stretch")
            st.caption("Mayoritas pembatalan biasanya berasal dari pembeli yang berubah pikiran atau ingin mengganti isi pesanan/voucher.")

    # Row 3: Regional Segments Bar + Scatter Plot
    st.markdown("---")
    st.subheader("Peta Risiko Wilayah & Faktor Utama Pembatalan")
    st.caption("Dua bagian di bawah menampilkan **pola keseluruhan sistem** (global), sehingga tetap konsisten meski filter sidebar diubah.")

    col_seg_bar, col_seg_scat = st.columns(2, gap="large")
    with col_seg_bar:
        seg_counts = (
            df_segments["segmen_wilayah"]
            .value_counts()
            .rename_axis("segmen_wilayah")
            .reset_index(name="jumlah_kota")
            .sort_values("jumlah_kota")
        )
        fig_seg = px.bar(
            seg_counts,
            x="jumlah_kota",
            y="segmen_wilayah",
            orientation="h",
            text="jumlah_kota",
            color="segmen_wilayah",
            color_discrete_map=SEGMENT_COLORS,
            title="Distribusi Kota/Kabupaten per Segmen Wilayah",
            labels={"jumlah_kota": "Jumlah Kota", "segmen_wilayah": "Segmen Wilayah"},
            template="plotly_white",
        )
        fig_seg.update_layout(
            showlegend=False,
            yaxis_title="",
            xaxis_range=[0, seg_counts["jumlah_kota"].max() * 1.18],
            xaxis=dict(gridcolor="#E2E8F0"),
        )
        fig_seg.update_traces(textposition="outside")
        st.plotly_chart(fig_seg, width="stretch")
        st.caption("Kota dengan kurang dari 20 pesanan dipisahkan ke kelompok *Volume Rendah* agar tidak membiaskan analisis kota besar.")

    with col_seg_scat:
        clustered_df = df_segments[df_segments["cluster"] != -1].copy()
        clustered_df["rasio_batal_pct"] = (clustered_df["rasio_batal"] * 100).round(2)
        fig_scat = px.scatter(
            clustered_df,
            x="total_pesanan",
            y="rasio_batal_pct",
            size="total_pesanan",
            color="segmen_wilayah",
            color_discrete_map=SEGMENT_COLORS,
            hover_name="kota_kabupaten",
            hover_data={"provinsi": True, "total_pesanan": ":,", "rasio_batal_pct": ":.2f", "segmen_wilayah": False},
            title="Peta Risiko Kota: Volume Pesanan vs Rasio Batal",
            labels={"total_pesanan": "Total Pesanan", "rasio_batal_pct": "Rasio Batal (%)", "segmen_wilayah": "Segmen"},
            template="plotly_white",
        )
        fig_scat.update_layout(legend=dict(orientation="h", y=-0.24), yaxis=dict(gridcolor="#E2E8F0"))
        st.plotly_chart(fig_scat, width="stretch")
        st.caption("Arahkan kursor ke titik untuk melihat detail kota; titik merah di kiri atas adalah area paling rawan batal.")

    # Row 4: Global SHAP Importance
    shap_df = compute_global_shap(sample_size=500).head(12).sort_values("mean_abs_shap")
    fig_shap = px.bar(
        shap_df,
        x="mean_abs_shap",
        y="fitur",
        orientation="h",
        text=shap_df["mean_abs_shap"].apply(lambda v: f"{v:.3f}"),
        color_discrete_sequence=[COLOR_NAVY],
        title="12 Faktor yang Paling Memengaruhi Risiko Pembatalan",
        labels={"mean_abs_shap": "Tingkat Pengaruh", "fitur": "Faktor Pesanan"},
        template="plotly_white",
    )
    fig_shap.update_layout(
        yaxis_title="",
        xaxis_range=[0, shap_df["mean_abs_shap"].max() * 1.18],
        height=420,
        xaxis=dict(gridcolor="#E2E8F0"),
    )
    fig_shap.update_traces(textposition="outside")
    st.plotly_chart(fig_shap, width="stretch")
    st.caption("Semakin panjang batang ke kanan, semakin besar pengaruh faktor tersebut dalam membedakan pesanan yang cenderung selesai vs batal.")


def _apply_preset(preset_dict: dict) -> None:
    """Apply preset values into session_state for the Order Risk Checker form."""
    for key, val in preset_dict.items():
        st.session_state[key] = val


def render_tab_checker(df_orders: pd.DataFrame) -> None:
    """Render Tab 2: Order Risk Checker."""
    st.markdown(
        "**Cek Risiko Pesanan Baru:** Dirancang untuk tim CS dan admin sebelum memproses pengiriman. "
        "Cukup masukkan detail 1 pesanan, lalu sistem akan memperkirakan peluang batal beserta saran tindakan cepatnya."
    )
    st.markdown(
        """
        <div class="insight-box">
            <div class="insight-title">💡 Pola Cepat yang Perlu Diingat CS</div>
            Pesanan dengan <b>ongkos kirim mahal di luar Jawa</b> atau layanan <i>Hemat Kargo</i> umumnya punya peluang batal lebih tinggi.
            Sebaliknya, pembayaran memakai <b>Saldo ShopeePay</b> dan tujuan area <b>Jabodetabek</b> cenderung lebih aman.
        </div>
        """,
        unsafe_allow_html=True,
    )

    cities = sorted(df_orders["kota_kabupaten"].dropna().unique())
    provinces = sorted(df_orders["provinsi"].dropna().unique())
    pay_methods = sorted(df_orders["metode_pembayaran"].dropna().unique())
    ship_options = sorted(df_orders["opsi_pengiriman"].dropna().unique())
    categories = sorted(df_orders["kategori_produk"].dropna().unique())

    empty_defaults = {
        "chk_city": "-- Pilih Kota/Kabupaten --",
        "chk_custom_city": "",
        "chk_prov": "-- Pilih Provinsi --",
        "chk_pay": "-- Pilih Metode Pembayaran --",
        "chk_ship": "-- Pilih Layanan Pengiriman --",
        "chk_cat": "-- Pilih Kategori Produk --",
        "chk_qty": None,
        "chk_weight": None,
        "chk_ongkir": None,
        "chk_diskon": None,
        "chk_num_cat": None,
        "chk_missing_dt": False,
        "chk_bulan": "-- Pilih Bulan --",
        "chk_hari": "-- Pilih Hari --",
        "chk_jam": None,
    }
    for k, v in empty_defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v

    st.markdown("**Coba Cepat dengan Contoh Kasus (atau isi manual di bawah):**")
    p1, p2, p3, p4 = st.columns([1, 1, 1, 0.7])
    with p1:
        if st.button("✅ Contoh Aman (Jakarta)", width="stretch"):
            _apply_preset({
                "chk_city": "KOTA JAKARTA SELATAN" if "KOTA JAKARTA SELATAN" in cities else cities[0],
                "chk_custom_city": "",
                "chk_prov": "DKI JAKARTA" if "DKI JAKARTA" in provinces else provinces[0],
                "chk_pay": "Saldo ShopeePay" if "Saldo ShopeePay" in pay_methods else pay_methods[0],
                "chk_ship": "Reguler (Cashless)-JNE Reguler" if "Reguler (Cashless)-JNE Reguler" in ship_options else ship_options[0],
                "chk_cat": "Celengan" if "Celengan" in categories else categories[0],
                "chk_qty": 1,
                "chk_weight": 500,
                "chk_ongkir": 9000,
                "chk_diskon": 0,
                "chk_num_cat": 1,
                "chk_missing_dt": False,
                "chk_bulan": 10,
                "chk_hari": "Senin",
                "chk_jam": 11,
            })
    with p2:
        if st.button("⚠️ Contoh Sedang (Semarang)", width="stretch"):
            _apply_preset({
                "chk_city": "KOTA SEMARANG" if "KOTA SEMARANG" in cities else cities[0],
                "chk_custom_city": "",
                "chk_prov": "JAWA TENGAH" if "JAWA TENGAH" in provinces else provinces[0],
                "chk_pay": "Online Payment" if "Online Payment" in pay_methods else pay_methods[0],
                "chk_ship": "Hemat Kargo" if "Hemat Kargo" in ship_options else ship_options[0],
                "chk_cat": "Mangkok Sambal / Saus" if "Mangkok Sambal / Saus" in categories else categories[0],
                "chk_qty": 2,
                "chk_weight": 2500,
                "chk_ongkir": 18000,
                "chk_diskon": 0,
                "chk_num_cat": 1,
                "chk_missing_dt": False,
                "chk_bulan": 10,
                "chk_hari": "Jumat",
                "chk_jam": 19,
            })
    with p3:
        if st.button("🚨 Contoh Tinggi (Balikpapan)", width="stretch"):
            _apply_preset({
                "chk_city": "KOTA BALIKPAPAN" if "KOTA BALIKPAPAN" in cities else cities[0],
                "chk_custom_city": "",
                "chk_prov": "KALIMANTAN TIMUR" if "KALIMANTAN TIMUR" in provinces else provinces[0],
                "chk_pay": "COD (Bayar di Tempat)" if "COD (Bayar di Tempat)" in pay_methods else pay_methods[0],
                "chk_ship": "Hemat Kargo" if "Hemat Kargo" in ship_options else ship_options[0],
                "chk_cat": "Keranjang" if "Keranjang" in categories else categories[0],
                "chk_qty": 3,
                "chk_weight": 15000,
                "chk_ongkir": 52000,
                "chk_diskon": 0,
                "chk_num_cat": 2,
                "chk_missing_dt": False,
                "chk_bulan": 10,
                "chk_hari": "Minggu",
                "chk_jam": 22,
            })
    with p4:
        if st.button("🔄 Kosongkan Form", width="stretch"):
            _apply_preset(empty_defaults)

    hari_map = {"Senin": 0, "Selasa": 1, "Rabu": 2, "Kamis": 3, "Jumat": 4, "Sabtu": 5, "Minggu": 6}

    with st.container(border=True):
        c1, c2, c3 = st.columns(3, gap="medium")
        with c1:
            st.markdown("##### 1. Tujuan Pengiriman")
            city_options = ["-- Pilih Kota/Kabupaten --", "[Ketik manual kota baru...]"] + cities
            city_choice = st.selectbox("Kota / Kabupaten Tujuan :red[*]", options=city_options, key="chk_city")
            custom_city = st.text_input("Ketik Nama Kota Baru", key="chk_custom_city", placeholder="Misal: KOTA BARU", help="Isi jika memilih '[Ketik manual kota baru...]'.")
            prov_options = ["-- Pilih Provinsi --"] + provinces
            provinsi = st.selectbox("Provinsi :red[*]", options=prov_options, key="chk_prov")

        with c2:
            st.markdown("##### 2. Produk & Ongkos Kirim")
            cat_options = ["-- Pilih Kategori Produk --"] + categories
            kategori = st.selectbox("Kategori Produk Utama :red[*]", options=cat_options, key="chk_cat")
            ship_options_ui = ["-- Pilih Layanan Pengiriman --"] + ship_options
            opsi_kirim = st.selectbox("Layanan Pengiriman :red[*]", options=ship_options_ui, key="chk_ship")
            total_qty = st.number_input("Jumlah Item :red[*]", min_value=1, max_value=500, step=1, placeholder="Contoh: 2", key="chk_qty")
            total_berat = st.number_input("Berat Paket (gram) :red[*]", min_value=1, max_value=500000, step=100, placeholder="Contoh: 1000", key="chk_weight")
            estimasi_ongkir = st.number_input("Perkiraan Ongkir (Rp) :red[*]", min_value=0, max_value=2000000, step=1000, placeholder="Contoh: 15000", key="chk_ongkir")

        with c3:
            st.markdown("##### 3. Pembayaran & Waktu Pesan")
            pay_options = ["-- Pilih Metode Pembayaran --"] + pay_methods
            metode_bayar = st.selectbox("Metode Pembayaran :red[*]", options=pay_options, key="chk_pay")
            total_diskon = st.number_input("Nominal Diskon (Rp) :red[*]", min_value=0, max_value=2000000, step=1000, placeholder="Contoh: 0", key="chk_diskon")
            jumlah_kat = st.number_input("Jumlah Kategori Berbeda :red[*]", min_value=1, max_value=20, step=1, placeholder="Contoh: 1", key="chk_num_cat")
            is_missing_date = st.checkbox("Jam pesan tidak diketahui (simulasi data kosong)", key="chk_missing_dt")
            bulan_input = st.selectbox("Bulan Pesan :red[*]", options=["-- Pilih Bulan --"] + list(range(1, 13)), key="chk_bulan", disabled=is_missing_date)
            hari_nama = st.selectbox("Hari Pesan :red[*]", options=["-- Pilih Hari --"] + list(hari_map.keys()), key="chk_hari", disabled=is_missing_date)
            jam_input = st.number_input("Jam Pesan (0–23 WIB) :red[*]", min_value=0, max_value=23, step=1, placeholder="Contoh: 14", key="chk_jam", disabled=is_missing_date)

        missing_fields = []
        if city_choice == "-- Pilih Kota/Kabupaten --":
            missing_fields.append("Kota / Kabupaten Tujuan")
        elif city_choice == "[Ketik manual kota baru...]" and not custom_city.strip():
            missing_fields.append("Nama Kota Baru (karena memilih ketik manual)")
        if provinsi == "-- Pilih Provinsi --":
            missing_fields.append("Provinsi")
        if kategori == "-- Pilih Kategori Produk --":
            missing_fields.append("Kategori Produk Utama")
        if opsi_kirim == "-- Pilih Layanan Pengiriman --":
            missing_fields.append("Layanan Pengiriman")
        if total_qty is None:
            missing_fields.append("Jumlah Item")
        if total_berat is None:
            missing_fields.append("Berat Paket (gram)")
        if estimasi_ongkir is None:
            missing_fields.append("Perkiraan Ongkir (Rp)")
        if metode_bayar == "-- Pilih Metode Pembayaran --":
            missing_fields.append("Metode Pembayaran")
        if total_diskon is None:
            missing_fields.append("Nominal Diskon (Rp)")
        if jumlah_kat is None:
            missing_fields.append("Jumlah Kategori Berbeda")
        if not is_missing_date:
            if bulan_input == "-- Pilih Bulan --":
                missing_fields.append("Bulan Pesan")
            if hari_nama == "-- Pilih Hari --":
                missing_fields.append("Hari Pesan")
            if jam_input is None:
                missing_fields.append("Jam Pesan (WIB)")

        submitted = st.button(
            "🔎 Cek Risiko Pembatalan",
            type="primary",
            width="stretch",
        )

        if submitted and missing_fields:
            st.info(
                "**Lengkapi kolom berikut terlebih dahulu untuk melihat prediksi:**\n"
                + "\n".join(f"- {col}" for col in missing_fields)
            )

    if submitted and not missing_fields:
        kota_final = custom_city.strip() if city_choice == "[Ketik manual kota baru...]" else city_choice
        if is_missing_date:
            waktu_str = None
            bulan_val = 1
        else:
            bulan_val = int(bulan_input)
            hari_idx = hari_map[hari_nama]
            base_day = 1 + ((hari_idx - datetime(2025, bulan_val, 1).weekday()) % 7)
            waktu_str = f"2025-{bulan_val:02d}-{base_day:02d} {int(jam_input):02d}:00"

        raw_order = {
            "total_jumlah_item": total_qty,
            "total_berat_gr": total_berat,
            "total_diskon": total_diskon,
            "jumlah_kategori_produk": jumlah_kat,
            "estimasi_ongkir": estimasi_ongkir,
            "waktu_pesanan_dibuat": waktu_str,
            "bulan_pesanan": bulan_val,
            "kategori_produk": kategori,
            "opsi_pengiriman": opsi_kirim,
            "metode_pembayaran": metode_bayar,
            "kota_kabupaten": kota_final,
            "provinsi": provinsi,
        }
        res = predict_single_order(raw_order, top_n_shap=5)
        prob_pct = res["cancel_probability"] * 100
        rec = res["recommendation"]

        st.markdown("---")
        col_gauge, col_card = st.columns([1, 1.4], gap="large")
        with col_gauge:
            bar_color = COLOR_RISK if rec["risk_level"] == "Tinggi" else (COLOR_WARN if rec["risk_level"] == "Sedang" else COLOR_SAFE)
            fig_gauge = go.Figure(
                go.Indicator(
                    mode="gauge+number",
                    value=prob_pct,
                    number={"suffix": "%", "valueformat": ".1f"},
                    title={"text": "Peluang Pesanan Batal"},
                    gauge={
                        "axis": {"range": [0, 100]},
                        "bar": {"color": bar_color},
                        "steps": [
                            {"range": [0, MEDIUM_RISK_THRESHOLD * 100], "color": "#D1FAE5"},
                            {"range": [MEDIUM_RISK_THRESHOLD * 100, HIGH_RISK_THRESHOLD * 100], "color": "#FEF3C7"},
                            {"range": [HIGH_RISK_THRESHOLD * 100, 100], "color": "#FEE2E2"},
                        ],
                        "threshold": {
                            "line": {"color": "#0F172A", "width": 3},
                            "thickness": 0.75,
                            "value": HIGH_RISK_THRESHOLD * 100,
                        },
                    },
                )
            )
            fig_gauge.update_layout(height=280, margin=dict(l=20, r=20, t=50, b=10))
            st.plotly_chart(fig_gauge, width="stretch")

        with col_card:
            badge_cls = "risk-badge-high" if rec["risk_level"] == "Tinggi" else ("risk-badge-med" if rec["risk_level"] == "Sedang" else "risk-badge-low")
            bg_col = "#FEF2F2" if rec["risk_level"] == "Tinggi" else ("#FFFBEB" if rec["risk_level"] == "Sedang" else "#ECFDF5")
            bd_col = COLOR_RISK if rec["risk_level"] == "Tinggi" else (COLOR_WARN if rec["risk_level"] == "Sedang" else COLOR_SAFE)
            st.markdown(
                f"<span class='{badge_cls}'>Risiko {rec['risk_level']}</span>   "
                f"<span style='font-size:0.9rem;color:#475569;'>Segmen Wilayah: <b>{res['region_segment']}</b></span>"
                f"<div class='action-card' style='background:{bg_col};border:1px solid {bd_col};border-left:5px solid {bd_col};'>"
                f"<div style='font-weight:700;font-size:1.05rem;color:#0F172A;margin-bottom:0.35rem;'>Saran Tindakan: {rec['action_title']}</div>"
                f"<div style='font-size:0.94rem;color:#334155;'>{rec['action_detail']}</div>"
                f"</div>",
                unsafe_allow_html=True,
            )

        reasons_df = pd.DataFrame(res["top_reasons"]).copy()
        reasons_df["label"] = reasons_df["feature"].apply(humanize_feature_name)
        top_driver = reasons_df.iloc[0]
        reasons_df = reasons_df.sort_values("shap_value")

        fig_local = px.bar(
            reasons_df,
            x="shap_value",
            y="label",
            color="direction",
            orientation="h",
            color_discrete_map={"Meningkatkan Risiko": COLOR_RISK, "Menurunkan Risiko": COLOR_SAFE},
            title="5 Alasan Utama di Balik Skor Risiko Pesanan Ini",
            labels={"shap_value": "Besarnya Pengaruh", "label": "Faktor", "direction": "Arah Pengaruh"},
            template="plotly_white",
        )
        fig_local.update_layout(yaxis_title="", legend=dict(orientation="h", y=1.12), xaxis=dict(gridcolor="#E2E8F0"))
        st.plotly_chart(fig_local, width="stretch")
        st.markdown(
            f"""
            <div class="insight-box">
                <div class="insight-title">💡 Kesimpulan Cepat</div>
                Faktor paling dominan pada pesanan ini adalah <b>{top_driver['label']}</b>
                (efek: <b>{top_driver['direction'].lower()}</b>). Gunakan informasi ini sebagai bahan obrolan saat menghubungi pembeli.
            </div>
            """,
            unsafe_allow_html=True,
        )


def render_tab_roi() -> None:
    """Render Tab 3: Subsidy & ROI Simulator."""
    st.markdown(
        "**Simulasi Budget & ROI Promo Penyelamatan:** Bantu tim marketing dan keuangan menguji apakah pemberian "
        "subsidi ongkir atau konfirmasi CS pada pesanan berisiko benar-benar menghasilkan untung bersih—bukan malah boncos."
    )

    _, test_probs = compute_test_predictions()
    if "roi_threshold" not in st.session_state:
        st.session_state["roi_threshold"] = float(HIGH_RISK_THRESHOLD)

    col_ctrl, col_out = st.columns([1, 2], gap="large")
    with col_ctrl:
        st.markdown("**Pilih Mode Target Cepat:**")
        b1, b2 = st.columns(2)
        with b1:
            if st.button("Mode Hemat (0,60)", width="stretch", help="Fokus hanya pada pesanan yang sangat rawan batal agar budget tetap irit."):
                st.session_state["roi_threshold"] = 0.60
        with b2:
            if st.button("Mode Luas (0,45)", width="stretch", help="Jangkau lebih banyak pesanan yang mulai ragu-ragu dengan pengingat atau subsidi kecil."):
                st.session_state["roi_threshold"] = 0.45

        threshold = st.slider(
            "Batas Minimal Skor Risiko untuk Intervensi",
            min_value=0.30,
            max_value=0.75,
            step=0.05,
            key="roi_threshold",
        )
        promo_budget = st.number_input("Total Budget Promo (Rp)", min_value=0, max_value=100_000_000, value=3_000_000, step=250_000)
        subsidy_per_order = st.number_input("Biaya Intervensi per Pesanan (Rp)", min_value=0, max_value=100_000, value=10_000, step=1_000)
        save_rate_pct = st.slider(
            "Perkiraan Tingkat Keberhasilan (%)",
            min_value=5,
            max_value=100,
            value=35,
            step=5,
            help="Dari pesanan yang diberi promo atau dihubungi CS, berapa persen yang akhirnya tetap lanjut selesai?",
        )
        median_order_val = st.number_input("Perkiraan Nilai per Pesanan (Rp)", min_value=0, max_value=500_000, value=26_398, step=1_000)
        st.caption("Default Rp26.398 diambil dari nilai belanja wajar (median) pesanan selesai. Ubah sesuai harga rata-rata produk Anda.")

    sim = simulate_subsidy_roi(
        probs=test_probs,
        threshold=threshold,
        promo_budget=float(promo_budget),
        subsidy_per_order=float(subsidy_per_order),
        save_rate=save_rate_pct / 100.0,
        median_order_value=float(median_order_val),
    )

    with col_out:
        k1, k2, k3 = st.columns(3)
        net_delta_color = "normal" if sim["net_benefit"] >= 0 else "inverse"
        k1.metric("Untung Bersih (Net Benefit)", fmt_rp(sim["net_benefit"]), f"ROI: {sim['roi_pct']:,.1f}%", delta_color=net_delta_color)
        k2.metric(
            "Pesanan Terselamatkan",
            f"{sim['orders_saved']:,.1f}".replace(",", "."),
            f"Dari {sim['targeted_orders']:,} ditargetkan (terdeteksi: {sim['flagged_orders']:,})".replace(",", "."),
            delta_color="off",
        )
        k3.metric("Omzet Diselamatkan vs Biaya", fmt_rp(sim["estimated_revenue_saved"]), f"Biaya: {fmt_rp(sim['total_cost'])}", delta_color="off")

        comp_df = pd.DataFrame({
            "Komponen": ["Total Biaya Subsidi", "Omzet Berhasil Diselamatkan"],
            "Nilai (Rp)": [sim["total_cost"], sim["estimated_revenue_saved"]],
        })
        fig_roi = px.bar(
            comp_df,
            x="Komponen",
            y="Nilai (Rp)",
            color="Komponen",
            text=comp_df["Nilai (Rp)"].apply(fmt_rp),
            color_discrete_map={"Total Biaya Subsidi": COLOR_INFO, "Omzet Berhasil Diselamatkan": COLOR_SAFE},
            title="Perbandingan Biaya yang Keluar vs Omzet yang Diselamatkan",
            template="plotly_white",
        )
        fig_roi.update_layout(
            showlegend=False,
            xaxis_title="",
            yaxis_range=[0, max(comp_df["Nilai (Rp)"].max() * 1.24, 1000)],
            yaxis=dict(gridcolor="#E2E8F0"),
        )
        fig_roi.update_traces(textposition="outside")
        st.plotly_chart(fig_roi, width="stretch")

        sens_rows = []
        for th_val in np.arange(0.30, 0.76, 0.05):
            th_val = round(float(th_val), 2)
            s_res = simulate_subsidy_roi(
                probs=test_probs,
                threshold=th_val,
                promo_budget=float(promo_budget),
                subsidy_per_order=float(subsidy_per_order),
                save_rate=save_rate_pct / 100.0,
                median_order_value=float(median_order_val),
            )
            sens_rows.append({
                "threshold": th_val,
                "net_benefit": s_res["net_benefit"],
                "roi_pct": s_res["roi_pct"],
            })
        sens_df = pd.DataFrame(sens_rows)
        fig_sens = go.Figure()
        fig_sens.add_trace(
            go.Scatter(
                x=sens_df["threshold"],
                y=sens_df["net_benefit"],
                mode="lines+markers",
                name="Untung Bersih",
                line=dict(color=COLOR_NAVY, width=2.5),
                marker=dict(size=7, color=COLOR_INFO),
                customdata=sens_df["roi_pct"],
                hovertemplate="Batas Risiko: %{x:.2f}<br>Untung Bersih: Rp%{y:,.0f}<br>ROI: %{customdata:.1f}%<extra></extra>",
            )
        )
        fig_sens.add_trace(
            go.Scatter(
                x=[threshold],
                y=[sim["net_benefit"]],
                mode="markers",
                name=f"Pilihan Saat Ini ({threshold:.2f})",
                marker=dict(color=COLOR_RISK if sim["net_benefit"] < 0 else COLOR_SAFE, size=13, symbol="diamond"),
            )
        )
        fig_sens.add_hline(y=0, line_dash="dash", line_color="#64748B")
        fig_sens.update_layout(
            template="plotly_white",
            title="Simulasi Untung Bersih di Berbagai Batas Risiko",
            xaxis_title="Batas Risiko (Threshold)",
            yaxis_title="Untung Bersih (Rp)",
            legend=dict(orientation="h", y=1.12),
            height=340,
            yaxis=dict(gridcolor="#E2E8F0"),
        )
        st.plotly_chart(fig_sens, width="stretch")

        if sim["net_benefit"] > 0:
            st.success(
                f"**Kesimpulan Simulasi:** Pada batas risiko `{threshold:.2f}` dengan tingkat keberhasilan **{save_rate_pct}%**, "
                f"strategi intervensi ini diperkirakan menghasilkan **untung bersih {fmt_rp(sim['net_benefit'])}** (ROI **{sim['roi_pct']:.1f}%**)."
            )
        else:
            st.warning(
                f"**Kesimpulan Simulasi:** Pada pengaturan ini, biaya promo lebih besar dari omzet yang terselamatkan "
                f"(selisih rugi **{fmt_rp(abs(sim['net_benefit']))}**). Coba geser batas risiko ke `0,60` atau turunkan biaya per pesanan."
            )


def render_tab_model_lab() -> None:
    """Render Tab 4: Model Lab / Test Modeling."""
    st.markdown(
        "**Uji Akurasi & Kalibrasi Sistem Prediksi:** Halaman validasi untuk memastikan sistem benar-benar bisa diandalkan "
        "pada data pesanan masa depan—bukan sekadar hafalan—sekaligus mengatur seberapa sibuk beban kerja tim CS."
    )
    st.markdown(
        """
        <div class="insight-box">
            <div class="insight-title">💡 Ringkasan Keandalan Sistem</div>
            Model terpilih (<b>Random Forest</b>) bekerja sekitar <b>4,2× lebih baik</b> dalam menangkap kasus pembatalan dibanding tebakan acak.
            Pada batas operasional standar <b><code>0,60</code></b>, sistem hanya menandai <b>3,58% pesanan</b> namun ketepatannya mencapai <b>71,14%</b>
            (sekitar 7 dari 10 pesanan yang ditandai memang berisiko batal), sehingga waktu tim CS tidak terbuang sia-sia.
        </div>
        """,
        unsafe_allow_html=True,
    )

    with st.expander("📖 Penjelasan Sederhana Istilah di Tabel & Grafik"):
        st.markdown(
            "- **Daya Tangkap Pembatalan (PR-AUC):** Ukuran utama saat kasus batal tergolong minoritas (~10%). Tebakan acak bernilai `0,1000`; sistem kita mencapai `0,4183` (**~4,2× lebih tajam**).\n"
            "- **Pemisah Risiko (ROC-AUC):** Skor di atas `0,70` menandakan sistem sudah layak dipakai untuk mengurutkan mana pesanan paling rawan batal.\n"
            "- **Ketepatan Tebakan (Precision):** Dari semua pesanan yang diberi tanda merah, berapa persen yang benar-benar berakhir batal.\n"
            "- **Cakupan Batal Tertangkap (Recall):** Dari seluruh pesanan yang batal di lapangan, berapa persen yang berhasil dideteksi lebih awal oleh sistem."
        )

    benchmark_df = pd.DataFrame([
        {"Metode": "Random Forest (Dipakai)", "Skor Latihan": "0,5406 ± 0,0220", "Daya Tangkap (PR-AUC)": 0.4183, "Pemisah Risiko (ROC-AUC)": 0.7255, "Akurasi Umum (0,50)": "83,55%", "Keseimbangan (F1 Macro)": 0.6260},
        {"Metode": "Extra Trees", "Skor Latihan": "0,5454 ± 0,0161", "Daya Tangkap (PR-AUC)": 0.4178, "Pemisah Risiko (ROC-AUC)": 0.7278, "Akurasi Umum (0,50)": "77,40%", "Keseimbangan (F1 Macro)": 0.5917},
        {"Metode": "XGBoost", "Skor Latihan": "0,5654 ± 0,0169", "Daya Tangkap (PR-AUC)": 0.4052, "Pemisah Risiko (ROC-AUC)": 0.7115, "Akurasi Umum (0,50)": "84,83%", "Keseimbangan (F1 Macro)": 0.6212},
        {"Metode": "HistGradientBoosting", "Skor Latihan": "0,5537 ± 0,0205", "Daya Tangkap (PR-AUC)": 0.3949, "Pemisah Risiko (ROC-AUC)": 0.6835, "Akurasi Umum (0,50)": "82,52%", "Keseimbangan (F1 Macro)": 0.6079},
        {"Metode": "LightGBM", "Skor Latihan": "0,5464 ± 0,0156", "Daya Tangkap (PR-AUC)": 0.3891, "Pemisah Risiko (ROC-AUC)": 0.6868, "Akurasi Umum (0,50)": "84,35%", "Keseimbangan (F1 Macro)": 0.6191},
    ])
    st.dataframe(benchmark_df, width="stretch", hide_index=True)

    y_true, y_prob = compute_test_predictions()
    roc_auc = roc_auc_score(y_true, y_prob)
    pr_auc = average_precision_score(y_true, y_prob)
    baseline_pr = float(y_true.mean())

    col_roc, col_pr = st.columns(2, gap="large")
    with col_roc:
        fpr, tpr, _ = roc_curve(y_true, y_prob)
        fig_roc = go.Figure()
        fig_roc.add_trace(go.Scatter(x=fpr, y=tpr, mode="lines", name=f"Random Forest (AUC={roc_auc:.4f})", line=dict(color=COLOR_NAVY, width=2.8)))
        fig_roc.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="Tebakan Acak (0.5000)", line=dict(color="#94A3B8", dash="dash")))
        fig_roc.update_layout(
            template="plotly_white",
            title="Kurva ROC (Data Uji Masa Depan)",
            xaxis_title="Tingkat Alarm Palsu",
            yaxis_title="Cakupan Batal Tertangkap (Recall)",
            xaxis=dict(gridcolor="#E2E8F0"),
            yaxis=dict(gridcolor="#E2E8F0"),
        )
        st.plotly_chart(fig_roc, width="stretch")

    with col_pr:
        prec, rec, _ = precision_recall_curve(y_true, y_prob)
        fig_pr = go.Figure()
        fig_pr.add_trace(go.Scatter(x=rec, y=prec, mode="lines", name=f"Random Forest (PR-AUC={pr_auc:.4f})", line=dict(color=COLOR_INFO, width=2.8)))
        fig_pr.add_trace(go.Scatter(x=[0, 1], y=[baseline_pr, baseline_pr], mode="lines", name=f"Tebakan Acak ({baseline_pr:.4f})", line=dict(color="#94A3B8", dash="dash")))
        fig_pr.update_layout(
            template="plotly_white",
            title="Kurva Precision-Recall (Data Uji Masa Depan)",
            xaxis_title="Cakupan Batal Tertangkap (Recall)",
            yaxis_title="Ketepatan Tebakan (Precision)",
            xaxis=dict(gridcolor="#E2E8F0"),
            yaxis=dict(gridcolor="#E2E8F0"),
        )
        st.plotly_chart(fig_pr, width="stretch")

    st.markdown("---")
    dyn_th = st.slider(
        "Geser Batas Risiko untuk Melihat Dampaknya pada Beban Kerja Tim CS",
        min_value=0.15,
        max_value=0.75,
        value=float(HIGH_RISK_THRESHOLD),
        step=0.05,
    )
    y_pred = (y_prob >= dyn_th).astype(int)

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Ketepatan (Precision)", f"{precision_score(y_true, y_pred, zero_division=0) * 100:.2f}%", "Tebakan benar", delta_color="off")
    k2.metric("Cakupan Batal (Recall)", f"{recall_score(y_true, y_pred, zero_division=0) * 100:.2f}%", "Kasus terdeteksi", delta_color="off")
    k3.metric("Keseimbangan (F1 Batal)", f"{f1_score(y_true, y_pred, zero_division=0):.4f}", "Kombinasi P & R", delta_color="off")
    k4.metric("Pesanan Ditandai CS", f"{int(y_pred.sum()):,}".replace(",", "."), f"{y_pred.mean() * 100:.2f}% dari data uji", delta_color="off")

    cm = confusion_matrix(y_true, y_pred)
    fig_cm = px.imshow(
        cm,
        text_auto=True,
        x=["Tebakan: Aman (0)", "Tebakan: Berisiko Batal (1)"],
        y=["Asli: Selesai (0)", "Asli: Batal (1)"],
        color_continuous_scale="Blues",
        title=f"Matriks Ketepatan Tebakan pada Threshold = {dyn_th:.2f}",
        template="plotly_white",
    )
    fig_cm.update_layout(coloraxis_showscale=False)
    st.plotly_chart(fig_cm, width="stretch")


def main() -> None:
    st.markdown(
        """
        <div class="hero-box">
            <div class="hero-title">E-Commerce Order Intelligence & Profit Protection</div>
            <div class="hero-subtitle">
                Bantu tim bisnis mengurangi kerugian akibat pesanan batal. Pantau tren & wilayah rawan,
                uji risiko 1 pesanan baru secara instan, dan hitung ROI promo penyelamatan sebelum anggaran dikeluarkan.
            </div>
            <span class="model-badge">Model Tervalidasi • 18 Indikator Pesanan • Siap Operasional</span>
        </div>
        """,
        unsafe_allow_html=True,
    )

    df_orders = load_orders_df()
    df_segments = load_segments_df()
    start_m, end_m, selected_provs, selected_pays = render_sidebar(df_orders)

    tab1, tab2, tab3, tab4 = st.tabs([
            "1. Ringkasan Eksekutif",
            "2. Cek Risiko Pesanan",
            "3. Simulasi Budget & ROI",
            "4. Uji Akurasi Sistem",
        ])
    with tab1:
        render_tab_overview(df_orders, df_segments, start_m, end_m, selected_provs, selected_pays)
    with tab2:
        render_tab_checker(df_orders)
    with tab3:
        render_tab_roi()
    with tab4:
        render_tab_model_lab()


if __name__ == "__main__":
    main()
