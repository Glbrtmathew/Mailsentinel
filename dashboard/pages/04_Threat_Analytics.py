"""Halaman 04: Analitik Tautan (URL), Entitas Penting & Perbandingan Model AI."""

from __future__ import annotations

import sys
from pathlib import Path

_DASH_DIR = Path(__file__).resolve().parent.parent
if str(_DASH_DIR) not in sys.path:
    sys.path.insert(0, str(_DASH_DIR))
import _bootstrap  # noqa: F401

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from dashboard.utils import (
    ENTITY_LABELS_ID,
    PALETTE,
    apply_cybersecurity_theme,
    configure_page,
    humanize_feature,
    load_evaluation_json,
    load_features_summary_data,
    load_metrics_data,
    load_overview_data,
    load_urls_data,
    render_page_header,
    render_section_intro,
    render_stat_strip,
    style_figure,
)

configure_page("04 Analitik Tautan & AI | MailSentinel", ":material/analytics:")
apply_cybersecurity_theme()

df = load_overview_data()
fdf = load_features_summary_data()
udf = load_urls_data()
metrics_payload = load_metrics_data()
ner_summary = load_evaluation_json("ner_summary.json") or {}
shap_global = load_evaluation_json("shap_global_top20.json") or []

render_page_header(
    kicker="INTELIJEN & POLA • ANALITIK MENDALAM",
    title="Analitik Tautan (URL), Data Penting & Perbandingan Model",
    subtitle=(
        "Analisis tautan yang diekstrak dari email, perbandingan isi entitas keuangan (BEC), "
        "faktor penentu (SHAP), dan evaluasi tiga model deteksi."
    ),
    status_text="LAPORAN ANALITIK",
    status_kind="info",
)

total_urls = len(udf) if not udf.empty else 0
suspicious_tld_urls = int(udf["has_suspicious_tld"].sum()) if (not udf.empty and "has_suspicious_tld" in udf) else 0
ip_short_urls = int((udf["is_ip_based"] | udf["is_shortened"]).sum()) if (not udf.empty and "is_ip_based" in udf) else 0
phish_fin_rate = ner_summary.get("phishing_financial_entity_rate", 0.0) * 100.0

render_stat_strip(
    [
        {"label": "Total Tautan (URL) Terekstrak", "value": f"{total_urls:,}", "note": "Ditemukan dan dianalisis dari isi email", "accent": PALETTE["accent"]},
        {"label": "Tautan Berakhiran Berisiko", "value": f"{suspicious_tld_urls:,}", "note": "Domain seperti .xyz, .tk, .top, dll", "accent": PALETTE["warn"]},
        {"label": "Tautan IP / Pemendek Link", "value": f"{ip_short_urls:,}", "note": "Menyembunyikan alamat situs asli", "accent": PALETTE["danger"]},
        {"label": "Penipuan Bermuatan Finansial", "value": f"{phish_fin_rate:.1f}%", "note": "Menyebut uang, rekening, atau invoice", "accent": PALETTE["teal"]},
    ]
)

render_section_intro(
    "Keseimbangan Data & Perbandingan Ciri Mencurigakan",
    "Memastikan jumlah email aman dan penipuan seimbang, lalu melihat ciri apa yang paling membedakan email penipuan dari email kerja normal.",
)
c1, c2 = st.columns([0.85, 1.35], gap="large")
with c1:
    if not df.empty and "label" in df.columns:
        counts = df["label"].value_counts().reset_index()
        counts.columns = ["label", "count"]
        counts["Jenis Email"] = counts["label"].map({0: "Email Aman", 1: "Email Penipuan"})
        fig_cls = px.pie(
            counts,
            names="Jenis Email",
            values="count",
            hole=0.60,
            color="Jenis Email",
            color_discrete_map={"Email Aman": PALETTE["safe"], "Email Penipuan": PALETTE["danger"]},
            title="Proporsi Email Aman vs Penipuan",
        )
        fig_cls.update_traces(textposition="inside", textinfo="percent")
        st.plotly_chart(style_figure(fig_cls, height=380, legend_pos="bottom"), width="stretch")

with c2:
    if not fdf.empty and "label" in fdf.columns:
        bool_cols = [
            c
            for c in [
                "has_urgent_words",
                "has_bec_keywords",
                "has_exec_impersonation",
                "has_html_tags",
                "has_suspicious_tld",
                "has_shortened_url",
                "has_ip_url",
                "risky_attachment",
                "sender_reply_mismatch",
            ]
            if c in fdf.columns
        ]
        rates = (fdf.groupby("label")[bool_cols].mean() * 100.0).T.reset_index()
        rates.columns = ["Kode", "Email Aman (%)", "Email Penipuan (%)"]
        rates["Ciri Pemeriksaan"] = rates["Kode"].map(humanize_feature)
        melted = rates.melt(id_vars="Ciri Pemeriksaan", value_vars=["Email Aman (%)", "Email Penipuan (%)"], var_name="Jenis", value_name="Persentase (%)")
        fig_sig = px.bar(
            melted,
            x="Ciri Pemeriksaan",
            y="Persentase (%)",
            color="Jenis",
            barmode="group",
            color_discrete_map={"Email Aman (%)": PALETTE["safe"], "Email Penipuan (%)": PALETTE["danger"]},
            title="Perbandingan Kemunculan Ciri Mencurigakan (%)",
        )
        fig_sig.update_xaxes(tickangle=-25)
        st.plotly_chart(style_figure(fig_sig, height=380, legend_pos="top"), width="stretch")

if not udf.empty:
    render_section_intro(
        "Domain Terbanyak & Trik Penyembunyian Link",
        "Pelaku penipuan sering menyamarkan tautan menggunakan pemendek URL, alamat IP angka, simbol '@', atau domain berisiko tinggi.",
    )
    u1, u2 = st.columns([1.15, 0.95], gap="large")
    with u1:
        top_doms = udf["domain"].value_counts().head(15).reset_index()
        top_doms.columns = ["domain", "count"]
        fig_udom = px.bar(
            top_doms.sort_values("count"),
            x="count",
            y="domain",
            orientation="h",
            text="count",
            color_discrete_sequence=[PALETTE["accent"]],
            title="15 Domain Tautan yang Paling Sering Muncul",
        )
        fig_udom.update_traces(texttemplate="%{text:,}", textposition="outside")
        fig_udom.update_layout(yaxis_title="", xaxis_title="Jumlah Kemunculan", xaxis_range=[0, top_doms["count"].max() * 1.18])
        st.plotly_chart(style_figure(fig_udom, height=380, show_legend=False), width="stretch")

    with u2:
        u_flags = pd.DataFrame(
            [
                {"Trik Tautan": "Akhiran Domain Berisiko (.xyz/.tk/dll)", "Jumlah": int(udf["has_suspicious_tld"].sum())},
                {"Trik Tautan": "Memakai Pemendek Link (bit.ly/dll)", "Jumlah": int(udf["is_shortened"].sum())},
                {"Trik Tautan": "Menyisipkan Simbol '@' di Link", "Jumlah": int(udf["has_at_symbol"].sum())},
                {"Trik Tautan": "Memakai Alamat IP Angka Langsung", "Jumlah": int(udf["is_ip_based"].sum())},
                {"Trik Tautan": "Subdomain Berlapis (>=3 tingkat)", "Jumlah": int((udf["num_subdomains"] >= 3).sum())},
            ]
        ).sort_values("Jumlah")
        fig_uind = px.bar(
            u_flags,
            x="Jumlah",
            y="Trik Tautan",
            orientation="h",
            text="Jumlah",
            color_discrete_sequence=[PALETTE["danger"]],
            title="Jumlah Anomali Tautan Berbahaya",
        )
        fig_uind.update_traces(texttemplate="%{text:,}", textposition="outside")
        fig_uind.update_layout(yaxis_title="", xaxis_title="Jumlah Tautan", xaxis_range=[0, max(10, u_flags["Jumlah"].max() * 1.2)])
        st.plotly_chart(style_figure(fig_uind, height=380, show_legend=False), width="stretch")

render_section_intro(
    "Informasi Penting yang Diincar Penipu (NER) & Faktor Penentu Utama (SHAP)",
    "Grafik kiri menunjukkan seberapa sering nominal uang, rekening, atau invoice muncul di email penipuan. Grafik kanan menunjukkan 15 faktor terkuat yang memengaruhi keputusan model",
)
n1, n2 = st.columns(2, gap="large")
with n1:
    if ner_summary:
        p_cnt = ner_summary.get("phishing_entity_counts", {})
        l_cnt = ner_summary.get("legitimate_entity_counts", {})
        p_n = max(1, ner_summary.get("phishing_sample_size", 1))
        l_n = max(1, ner_summary.get("legitimate_sample_size", 1))
        ent_rows = []
        for etype in ("ORG", "PERSON", "MONEY", "DATE", "INVOICE_ID", "DUE_DATE", "BANK_ACCOUNT"):
            nice_name = ENTITY_LABELS_ID.get(etype, etype)
            ent_rows.append({"Informasi": nice_name, "Jenis": "Email Penipuan", "Per 100 Email": round(p_cnt.get(etype, 0) / p_n * 100, 1)})
            ent_rows.append({"Informasi": nice_name, "Jenis": "Email Aman", "Per 100 Email": round(l_cnt.get(etype, 0) / l_n * 100, 1)})
        fig_ner = px.bar(
            pd.DataFrame(ent_rows),
            x="Informasi",
            y="Per 100 Email",
            color="Jenis",
            barmode="group",
            color_discrete_map={"Email Aman": PALETTE["safe"], "Email Penipuan": PALETTE["danger"]},
            title="Kepadatan Entitas Penting (per 100 Email)",
        )
        fig_ner.update_xaxes(tickangle=-22)
        st.plotly_chart(style_figure(fig_ner, height=380, legend_pos="top"), width="stretch")

with n2:
    if shap_global:
        sh_df = pd.DataFrame(shap_global).head(15).iloc[::-1].copy()
        sh_df["Faktor Mudah Dipahami"] = sh_df["feature"].map(humanize_feature)
        fig_sh = px.bar(
            sh_df,
            x="mean_abs_shap",
            y="Faktor Mudah Dipahami",
            orientation="h",
            text="mean_abs_shap",
            color_discrete_sequence=[PALETTE["teal"]],
            title="15 Faktor Penentu Terkuat Model (SHAP Global)",
        )
        fig_sh.update_traces(texttemplate="%{text:.3f}", textposition="outside")
        fig_sh.update_layout(yaxis_title="", xaxis_title="Rata-Rata Kekuatan Pengaruh", xaxis_range=[0, sh_df["mean_abs_shap"].max() * 1.2])
        st.plotly_chart(style_figure(fig_sh, height=380, show_legend=False), width="stretch")

render_section_intro(
    "Perbandingan Lengkap Tiga Model",
    "Membandingkan performa Logistic Regression, XGBoost, dan DistilBERT pada data uji yang sama.",
)
comp = metrics_payload.get("comparison", [])
if comp:
    rows = []
    for item in comp:
        m = item.get("metrics", item)
        rows.append(
            {
                "Model": item.get("model_name", "unknown").upper(),
                "Akurasi": m.get("accuracy", 0.0),
                "Ketepatan (Precision)": m.get("precision", 0.0),
                "Daya Tangkap (Recall)": m.get("recall", 0.0),
                "Skor F1": m.get("f1", 0.0),
                "ROC-AUC": m.get("roc_auc", 0.0),
                "PR-AUC": m.get("pr_auc", 0.0),
                "Kecepatan (ms/email)": m.get("latency_ms_per_email", 0.0),
            }
        )
    comp_df = pd.DataFrame(rows)

    m1, m2 = st.columns([1.25, 0.95], gap="large")
    with m1:
        melted_m = comp_df.melt(
            id_vars="Model",
            value_vars=["Akurasi", "Ketepatan (Precision)", "Daya Tangkap (Recall)", "Skor F1", "ROC-AUC", "PR-AUC"],
            var_name="Metrik",
            value_name="Skor",
        )
        fig_cmp = px.bar(
            melted_m,
            x="Metrik",
            y="Skor",
            color="Model",
            barmode="group",
            range_y=[0.8, 1.03],
            color_discrete_sequence=[PALETTE["accent"], PALETTE["warn"], PALETTE["teal"]],
            title="Perbandingan Metrik Evaluasi pada Data Uji",
        )
        fig_cmp.update_xaxes(tickangle=-15)
        st.plotly_chart(style_figure(fig_cmp, height=390, legend_pos="top"), width="stretch")

    with m2:
        radar_metrics = ["Akurasi", "Ketepatan (Precision)", "Daya Tangkap (Recall)", "Skor F1", "ROC-AUC", "PR-AUC"]
        fig_rad = go.Figure()
        colors = [PALETTE["accent"], PALETTE["warn"], PALETTE["teal"]]
        for idx, row in comp_df.iterrows():
            vals = [row[m] for m in radar_metrics]
            fig_rad.add_trace(
                go.Scatterpolar(
                    r=vals + [vals[0]],
                    theta=radar_metrics + [radar_metrics[0]],
                    fill="toself",
                    name=row["Model"],
                    line_color=colors[idx % len(colors)],
                    opacity=0.58,
                )
            )
        fig_rad.update_layout(
            polar=dict(
                bgcolor="rgba(17, 22, 30, 0.72)",
                radialaxis=dict(visible=True, range=[0.85, 1.0], gridcolor="rgba(240,246,252,0.14)"),
            ),
            title="Radar Kemampuan Multi-Metrik Model",
        )
        st.plotly_chart(style_figure(fig_rad, height=390, legend_pos="bottom"), width="stretch")

    st.dataframe(comp_df, width="stretch", hide_index=True)
