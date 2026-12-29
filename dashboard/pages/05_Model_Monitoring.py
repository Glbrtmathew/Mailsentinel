"""Halaman 05: Kesehatan Model AI, Kecepatan Proses, Matriks Kesalahan & Pergeseran Data."""

from __future__ import annotations

import sys
from pathlib import Path

_DASH_DIR = Path(__file__).resolve().parent.parent
if str(_DASH_DIR) not in sys.path:
    sys.path.insert(0, str(_DASH_DIR))
import _bootstrap  # noqa: F401

import pandas as pd
import plotly.express as px
import streamlit as st

from dashboard.utils import (
    PALETTE,
    apply_cybersecurity_theme,
    configure_page,
    humanize_feature,
    load_metrics_data,
    render_page_header,
    render_section_intro,
    render_stat_strip,
    style_figure,
)

configure_page("05 Kesehatan Model | MailSentinel", ":material/speed:")
apply_cybersecurity_theme()

metrics_payload = load_metrics_data()
models_meta = metrics_payload.get("models", [])
drift_report = metrics_payload.get("drift_report", [])

order_map = {"logreg": 0, "xgboost": 1, "bert": 2}
models_meta = sorted(models_meta, key=lambda x: order_map.get(x.get("model_name", ""), 99))

render_page_header(
    kicker="TATA KELOLA • PEMANTAUAN",
    title="Kesehatan Sistem, Kecepatan & Stabilitas Data",
    subtitle=(
        "Memantau apakah model cepat, minim salah blokir (False Positive), tidak melewatkan penipuan (False Negative), "
        "dan apakah pola data baru masih stabil dibanding data latih."
    ),
    status_text="KONDISI DATA: STABIL",
    status_kind="safe",
)

if models_meta:
    strip_items = []
    latency_rows = []
    cm_rows = []
    for meta in models_meta:
        name = meta.get("model_name", "model").upper()
        m = meta.get("metrics", {})
        cm = m.get("confusion_matrix", {})
        f1_ci = m.get("f1_ci_95", [0, 0])
        lat = m.get("latency_ms_per_email", 0.0)
        accent = PALETTE["accent"] if name == "LOGREG" else PALETTE["warn"] if name == "XGBOOST" else PALETTE["teal"]
        strip_items.append(
            {
                "label": f"MODEL {name}",
                "value": f"{m.get('f1', 0) * 100:.2f}% F1",
                "accent": accent,
            }
        )
        latency_rows.append({"Model": name, "Waktu per Email (ms)": lat})
        cm_rows.append(
            {
                "Model": name,
                "Benar Aman (TN)": cm.get("tn", 0),
                "Salah Blokir (FP)": cm.get("fp", 0),
                "Penipuan Lolos (FN)": cm.get("fn", 0),
                "Benar Penipuan (TP)": cm.get("tp", 0),
                "Rasio Salah Blokir (%)": round(m.get("false_positive_rate", 0) * 100.0, 3),
                "Rasio Lolos (%)": round(m.get("false_negative_rate", 0) * 100.0, 3),
                "Total Diuji": cm.get("tn", 0) + cm.get("fp", 0) + cm.get("fn", 0) + cm.get("tp", 0),
            }
        )

    render_stat_strip(strip_items)

    render_section_intro(
        "Kecepatan Proses per Email & Tingkat Kesalahan Model",
        "Target kecepatan model klasik adalah di bawah 100 ms per email dan BERT di bawah 1.000 ms (1 detik) di CPU. Di sebelah kanan adalah perbandingan tingkat salah blokir vs penipuan yang lolos.",
    )
    l1, l2 = st.columns(2, gap="large")
    with l1:
        lat_df = pd.DataFrame(latency_rows)
        fig_lat = px.bar(
            lat_df,
            x="Model",
            y="Waktu per Email (ms)",
            color="Model",
            text="Waktu per Email (ms)",
            color_discrete_sequence=[PALETTE["accent"], PALETTE["warn"], PALETTE["teal"]],
            title="Kecepatan Inferensi per Email (ms) vs Batas SLA 100 ms",
        )
        fig_lat.update_traces(texttemplate="%{text:.3f} ms", textposition="outside")
        fig_lat.add_hline(y=100, line_dash="dash", line_color=PALETTE["warn"], annotation_text="Batas Maksimal Model Klasik (100 ms)")
        fig_lat.update_layout(yaxis_range=[0, max(115, lat_df["Waktu per Email (ms)"].max() * 1.2)], xaxis_title="")
        st.plotly_chart(style_figure(fig_lat, height=360, show_legend=False), width="stretch")

    with l2:
        err_melt = pd.DataFrame(cm_rows).melt(
            id_vars="Model",
            value_vars=["Rasio Salah Blokir (%)", "Rasio Lolos (%)"],
            var_name="Jenis Kesalahan",
            value_name="Persentase (%)",
        )
        fig_err = px.bar(
            err_melt,
            x="Model",
            y="Persentase (%)",
            color="Jenis Kesalahan",
            barmode="group",
            text="Persentase (%)",
            color_discrete_map={"Rasio Salah Blokir (%)": PALETTE["warn"], "Rasio Lolos (%)": PALETTE["danger"]},
            title="Perbandingan Tingkat Kesalahan: Salah Blokir vs Penipuan Lolos",
        )
        fig_err.update_traces(texttemplate="%{text:.2f}%", textposition="outside")
        fig_err.update_layout(yaxis_range=[0, max(6, err_melt["Persentase (%)"].max() * 1.25)], xaxis_title="")
        st.plotly_chart(style_figure(fig_err, height=360, legend_pos="top"), width="stretch")

    render_section_intro(
        "Tabel Akurasi Prediksi Tiap Model (Confusion Matrix)",
        "Diagonal utama menunjukkan prediksi yang tepat. Semakin kecil angka pojok kanan atas (Salah Blokir) dan kiri bawah (Penipuan Lolos), semakin baik performa model.",
    )
    cm_cols = st.columns(len(models_meta), gap="medium")
    for idx, meta in enumerate(models_meta):
        name = meta.get("model_name", "model").upper()
        cm = meta.get("metrics", {}).get("confusion_matrix", {})
        mat = [
            [cm.get("tn", 0), cm.get("fp", 0)],
            [cm.get("fn", 0), cm.get("tp", 0)],
        ]
        fig_cm = px.imshow(
            mat,
            text_auto=",d",
            x=["Tebakan: Aman", "Tebakan: Penipuan"],
            y=["Asli: Aman", "Asli: Penipuan"],
            color_continuous_scale="Blues",
            title=f"Matriks Prediksi {name}",
        )
        fig_cm.update_layout(coloraxis_showscale=False)
        with cm_cols[idx]:
            st.plotly_chart(style_figure(fig_cm, height=310, show_legend=False), width="stretch")

    st.dataframe(pd.DataFrame(cm_rows), width="stretch", hide_index=True)
else:
    st.info("File metadata model belum ditemukan di `models/metadata/`.")

render_section_intro(
    "Pemantauan Pergeseran Karakteristik Data (Data Drift: PSI & KS-Test)",
    "Memeriksa apakah karakteristik email yang baru masuk bergeser jauh dibanding data saat model dilatih. Nilai PSI di bawah 0.10 menandakan data masih sangat stabil.",
)

if drift_report:
    drift_df = pd.DataFrame(drift_report).copy()
    drift_df["Ciri Email"] = drift_df["feature"].map(humanize_feature)
    drift_df["Status"] = drift_df["status"].map(
        {"stable": "Stabil", "moderate_shift": "Pergeseran Sedang", "drift_detected": "Pergeseran Tinggi"}
    ).fillna(drift_df["status"])

    d1, d2 = st.columns(2, gap="large")
    with d1:
        fig_psi = px.bar(
            drift_df,
            x="Ciri Email",
            y="psi",
            color="Status",
            color_discrete_map={
                "Stabil": PALETTE["safe"],
                "Pergeseran Sedang": PALETTE["warn"],
                "Pergeseran Tinggi": PALETTE["danger"],
            },
            title="Indeks Stabilitas Populasi (PSI) Tiap Ciri Utama",
        )
        fig_psi.add_hline(y=0.1, line_dash="dot", line_color=PALETTE["warn"], annotation_text="Batas Waspada (0.10)")
        fig_psi.add_hline(y=0.2, line_dash="dash", line_color=PALETTE["danger"], annotation_text="Batas Kritis (0.20)")
        fig_psi.update_yaxes(range=[0, max(0.24, drift_df["psi"].max() * 1.25)], title_text="Nilai PSI")
        fig_psi.update_xaxes(tickangle=-20, title_text="")
        st.plotly_chart(style_figure(fig_psi, height=370, legend_pos="top"), width="stretch")

    with d2:
        fig_ks = px.bar(
            drift_df,
            x="Ciri Email",
            y="ks_statistic",
            color="p_value",
            color_continuous_scale=["#F85149", "#D29922", "#2EA043"],
            title="Uji Statistik Kolmogorov-Smirnov (KS) & Nilai-P",
        )
        fig_ks.update_yaxes(title_text="Statistik KS")
        fig_ks.update_xaxes(tickangle=-20, title_text="")
        st.plotly_chart(style_figure(fig_ks, height=370, show_legend=False), width="stretch")

    tbl_drift = drift_df[["Ciri Email", "psi", "ks_statistic", "p_value", "ref_mean", "cur_mean", "Status"]].rename(
        columns={
            "psi": "Nilai PSI",
            "ks_statistic": "Statistik KS",
            "p_value": "Nilai-P (p-value)",
            "ref_mean": "Rata-Rata Data Latih",
            "cur_mean": "Rata-Rata Data Uji",
        }
    )
    st.dataframe(tbl_drift, width="stretch", hide_index=True)
else:
    st.info("Laporan pergeseran data (drift) belum dibuat.")
