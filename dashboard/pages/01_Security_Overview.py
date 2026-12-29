"""Halaman 01: Statistik Keamanan & Eksplorasi Data Email."""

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
    load_overview_data,
    render_page_header,
    render_section_intro,
    render_stat_strip,
    style_figure,
)

configure_page("01 Statistik Keamanan | MailSentinel", ":material/monitoring:")
apply_cybersecurity_theme()

df = load_overview_data()

render_page_header(
    kicker="OPERASI KEAMANAN • STATISTIK",
    title="Statistik Keamanan & Pola Lalu Lintas Email",
    subtitle=(
        "Pantau proporsi email aman vs penipuan, sebaran skor bahaya, serta domain pengirim yang paling sering dipakai menyerang. "
    ),
    status_text="DATA TERKINI",
    status_kind="safe",
)

if df.empty:
    st.warning("Belum ada data telemetri yang tersedia. Jalankan pipeline pembersihan dan skoring data terlebih dahulu.")
    st.stop()

# Filter Rapi (termasuk pemisahan Sumber Data: Real-Time Baru Masuk vs Dataset Historis)
f0, f1, f2, f3 = st.columns(4, gap="medium")
source_opts = ["Semua Sumber (Gabungan)", "Data Real-Time", "Dataset Historis (CSV)"]
sel_source_lbl = f0.selectbox("Sumber Data", source_opts, index=0)

split_map = {"train": "Data Latih (Train)", "val": "Data Validasi (Val)", "test": "Data Uji (Test)", "realtime": "Data Real-Time"}
split_vals = sorted(df["split"].dropna().unique().tolist()) if "split" in df.columns else []
split_opts = ["Semua Bagian Data"] + [split_map.get(s, s) for s in split_vals]
sel_split_label = f1.selectbox("Cakupan Data", split_opts, index=0)

action_map_lbl = {"allow": "Diizinkan (Allow)", "flag": "Perlu Dicek (Flag)", "quarantine": "Diblokir (Quarantine)"}
action_opts = ["Semua Keputusan"] + [action_map_lbl[a] for a in ["quarantine", "flag", "allow"]] if "action" in df.columns else ["Semua Keputusan"]
sel_action_lbl = f2.selectbox("Filter Keputusan", action_opts, index=0)

class_opt = f3.selectbox("Jenis Email", ["Semua Email", "Email Penipuan Saja", "Email Aman Saja"], index=0)

rev_split = {v: k for k, v in split_map.items()}
rev_action = {v: k for k, v in action_map_lbl.items()}

mask = pd.Series(True, index=df.index)
if sel_source_lbl == "Data Real-Time" and "is_realtime" in df.columns:
    mask &= df["is_realtime"] == True  # noqa: E712
elif sel_source_lbl == "Dataset Historis (CSV)" and "is_realtime" in df.columns:
    mask &= df["is_realtime"] == False  # noqa: E712
if sel_split_label != "Semua Bagian Data" and "split" in df.columns:
    mask &= df["split"] == rev_split.get(sel_split_label, sel_split_label)
if sel_action_lbl != "Semua Keputusan" and "action" in df.columns:
    mask &= df["action"] == rev_action.get(sel_action_lbl, sel_action_lbl)
if class_opt == "Email Penipuan Saja":
    mask &= df["label"] == 1
elif class_opt == "Email Aman Saja":
    mask &= df["label"] == 0

filtered = df.loc[mask].copy()
if filtered.empty and sel_source_lbl == "Data Real-Time Baru Masuk":
    st.info("Belum ada data email real-time yang baru masuk. Silakan lakukan pemeriksaan email di halaman '02 Uji & Cek Email'.")

total_emails = len(filtered)
rt_filtered = int(filtered["is_realtime"].sum()) if "is_realtime" in filtered.columns else 0
hist_filtered = total_emails - rt_filtered
phishing_count = int((filtered["label"] == 1).sum()) if "label" in filtered.columns else 0
legit_count = int((filtered["label"] == 0).sum()) if "label" in filtered.columns else 0
threat_rate = (phishing_count / total_emails * 100.0) if total_emails else 0.0
quarantine_cnt = int((filtered["action"] == "quarantine").sum()) if "action" in filtered.columns else 0
flag_cnt = int((filtered["action"] == "flag").sum()) if "action" in filtered.columns else 0
allow_cnt = int((filtered["action"] == "allow").sum()) if "action" in filtered.columns else 0
short_cnt = int(filtered["is_short"].sum()) if "is_short" in filtered.columns else 0

render_stat_strip(
    [
        {
            "label": "Total Email",
            "value": f"{total_emails:,}",
            "accent": PALETTE["accent"],
        },
        {
            "label": "Data Real-Time",
            "value": f"{rt_filtered:,}",
            "accent": PALETTE["teal"],
        },
        {
            "label": "Diizinkan (Allow)",
            "value": f"{allow_cnt:,}",
            "accent": PALETTE["safe"],
        },
        {
            "label": "Perlu Dicek (Flag)",
            "value": f"{flag_cnt:,}",
            "accent": PALETTE["warn"],
        },
        {
            "label": "Bahaya (Quarantine)",
            "value": f"{quarantine_cnt:,}",
            "accent": PALETTE["danger"],
        },
    ]
)

render_section_intro(
    "Ketepatan Keputusan Sistem & Sebaran Skor Risiko",
    "Grafik kiri memperlihatkan seberapa tepat keputusan Allow/Flag/Quarantine dibanding label asli. Grafik kanan menunjukkan distribusi skor 0-100 beserta batas zona risikonya.",
)
c1, c2 = st.columns([0.95, 1.25], gap="large")
with c1:
    if "action" in filtered.columns and "label" in filtered.columns and not filtered.empty:
        crosstab = (
            filtered.assign(
                Jenis=filtered["label"].map({0: "Email Aman", 1: "Email Penipuan"}),
                Keputusan=filtered["action"].map({"allow": "Loloskan (Allow)", "flag": "Cek Manual (Flag)", "quarantine": "Blokir (Quarantine)"}),
            )
            .groupby(["Keputusan", "Jenis"])
            .size()
            .reset_index(name="Jumlah")
        )
        fig_act = px.bar(
            crosstab,
            x="Keputusan",
            y="Jumlah",
            color="Jenis",
            barmode="group",
            category_orders={"Keputusan": ["Loloskan (Allow)", "Cek Manual (Flag)", "Blokir (Quarantine)"]},
            color_discrete_map={"Email Aman": PALETTE["safe"], "Email Penipuan": PALETTE["danger"]},
            title="Perbandingan Keputusan Sistem vs Label Asli",
        )
        fig_act.update_layout(xaxis_title="Keputusan Sistem", yaxis_title="Jumlah Email")
        st.plotly_chart(style_figure(fig_act, height=380, legend_pos="top"), width="stretch")

with c2:
    if "risk_score" in filtered.columns and filtered["risk_score"].notna().any():
        sample_scores = filtered[["risk_score", "label"]].dropna().sample(min(20000, len(filtered)), random_state=42)
        sample_scores["Jenis Email"] = sample_scores["label"].map({0: "Email Aman", 1: "Email Penipuan"})
        fig_hist = px.histogram(
            sample_scores,
            x="risk_score",
            color="Jenis Email",
            nbins=35,
            barmode="overlay",
            opacity=0.74,
            color_discrete_map={"Email Aman": PALETTE["safe"], "Email Penipuan": PALETTE["danger"]},
            title="Sebaran Skor Risiko & Zona Kebijakan",
        )
        fig_hist.add_vrect(x0=0, x1=39, fillcolor="rgba(46,160,67,0.06)", line_width=0)
        fig_hist.add_vrect(x0=40, x1=74, fillcolor="rgba(210,153,34,0.06)", line_width=0)
        fig_hist.add_vrect(x0=75, x1=100, fillcolor="rgba(248,81,73,0.08)", line_width=0)
        fig_hist.add_vline(x=39, line_dash="dash", line_color=PALETTE["warn"])
        fig_hist.add_vline(x=74, line_dash="dash", line_color=PALETTE["danger"])
        fig_hist.add_annotation(x=19, y=0.96, yref="paper", text="AMAN (0-39)", showarrow=False, font=dict(size=10, color="#56D364"))
        fig_hist.add_annotation(x=57, y=0.96, yref="paper", text="CEK (40-74)", showarrow=False, font=dict(size=10, color="#E3B341"))
        fig_hist.add_annotation(x=87, y=0.96, yref="paper", text="BLOKIR (75-100)", showarrow=False, font=dict(size=10, color="#FF7B72"))
        fig_hist.update_layout(xaxis_title="Skor Risiko (0 - 100)", yaxis_title="Jumlah Email")
        st.plotly_chart(style_figure(fig_hist, height=380, legend_pos="top"), width="stretch")

render_section_intro(
    "Keseimbangan Pembagian Data & Hubungan Keyakinan Model dengan Skor Akhir",
    "Memastikan pembagian data latih, validasi, dan uji tetap seimbang (kiri), serta melihat bagaimana keyakinan model membentuk skor risiko akhir (kanan).",
)
c3, c4 = st.columns([0.9, 1.3], gap="large")
with c3:
    if "split" in filtered.columns and "label" in filtered.columns and not filtered.empty:
        sp_agg = (
            filtered.assign(
                Jenis=filtered["label"].map({0: "Email Aman", 1: "Email Penipuan"}),
                Bagian=filtered["split"].map(lambda s: split_map.get(s, s)),
            )
            .groupby(["Bagian", "Jenis"])
            .size()
            .reset_index(name="Jumlah")
        )
        fig_sp = px.bar(
            sp_agg,
            x="Bagian",
            y="Jumlah",
            color="Jenis",
            barmode="stack",
            color_discrete_map={"Email Aman": PALETTE["safe"], "Email Penipuan": PALETTE["danger"]},
            title="Proporsi Email Aman & Penipuan per Bagian Data",
        )
        fig_sp.update_layout(xaxis_title="Bagian Data", yaxis_title="Jumlah Email")
        st.plotly_chart(style_figure(fig_sp, height=370, legend_pos="top"), width="stretch")

with c4:
    if "probability" in filtered.columns and "risk_score" in filtered.columns and not filtered.empty:
        sc_sample = filtered[["probability", "risk_score", "action"]].dropna().sample(min(4000, len(filtered)), random_state=42)
        sc_sample["Keputusan"] = sc_sample["action"].map({"allow": "Loloskan (Allow)", "flag": "Cek Manual (Flag)", "quarantine": "Blokir (Quarantine)"})
        fig_sc = px.scatter(
            sc_sample,
            x="probability",
            y="risk_score",
            color="Keputusan",
            opacity=0.65,
            color_discrete_map={"Loloskan (Allow)": PALETTE["safe"], "Cek Manual (Flag)": PALETTE["warn"], "Blokir (Quarantine)": PALETTE["danger"]},
            title="Hubungan Peluang Model vs Skor Risiko Akhir",
        )
        fig_sc.add_hline(y=39, line_dash="dot", line_color=PALETTE["warn"])
        fig_sc.add_hline(y=75, line_dash="dot", line_color=PALETTE["danger"])
        fig_sc.update_layout(xaxis_title="Peluang Penipuan dari Model (0 - 1)", yaxis_title="Skor Risiko Akhir (0 - 100)")
        st.plotly_chart(style_figure(fig_sc, height=370, legend_pos="top"), width="stretch")

render_section_intro(
    "Domain Pengirim yang Paling Sering Menyamar & Risiko Email Terlalu Singkat",
    "Daftar domain pengirim yang paling banyak muncul pada email penipuan, serta perbandingan tingkat bahaya antara email singkat dan email normal.",
)
c5, c6 = st.columns([1.2, 0.9], gap="large")
with c5:
    if "sender_domain" in filtered.columns and not filtered.empty:
        dom_df = filtered[filtered["sender_domain"].notna() & (filtered["label"] == 1)]
        top_doms = dom_df["sender_domain"].value_counts().head(12).reset_index()
        top_doms.columns = ["sender_domain", "phishing_count"]
        if not top_doms.empty:
            fig_dom = px.bar(
                top_doms.sort_values("phishing_count"),
                x="phishing_count",
                y="sender_domain",
                orientation="h",
                text="phishing_count",
                color_discrete_sequence=[PALETTE["danger"]],
                title="12 Domain Pengirim Penipuan Terbanyak",
            )
            fig_dom.update_traces(texttemplate="%{text:,}", textposition="outside")
            fig_dom.update_layout(yaxis_title="", xaxis_title="Jumlah Email Penipuan", xaxis_range=[0, top_doms["phishing_count"].max() * 1.18])
            st.plotly_chart(style_figure(fig_dom, height=370, show_legend=False), width="stretch")
        else:
            st.info("Tidak ada domain pengirim penipuan pada filter yang dipilih.")

with c6:
    if "is_short" in filtered.columns and "label" in filtered.columns and not filtered.empty:
        short_grp = (
            filtered.assign(Segmen=filtered["is_short"].map({True: "Email Singkat (<10 kata)", False: "Email Normal (>=10 kata)"}))
            .groupby("Segmen")
            .agg(
                RasioPenipuan=("label", lambda s: float(s.mean() * 100.0)),
                RataSkorRisiko=("risk_score", "mean"),
            )
            .reset_index()
        )
        melted_sh = short_grp.melt(id_vars="Segmen", var_name="Metrik", value_name="Nilai")
        melted_sh["Metrik"] = melted_sh["Metrik"].map({"RasioPenipuan": "Persentase Penipuan (%)", "RataSkorRisiko": "Rata-Rata Skor Risiko"})
        fig_short = px.bar(
            melted_sh,
            x="Segmen",
            y="Nilai",
            color="Metrik",
            barmode="group",
            text="Nilai",
            color_discrete_map={"Persentase Penipuan (%)": PALETTE["danger"], "Rata-Rata Skor Risiko": PALETTE["accent"]},
            title="Perbandingan Risiko Email Singkat vs Normal",
        )
        fig_short.update_traces(texttemplate="%{text:.1f}", textposition="outside")
        fig_short.update_layout(yaxis_range=[0, 108], xaxis_title="", yaxis_title="Nilai (%) / Skor")
        st.plotly_chart(style_figure(fig_short, height=370, legend_pos="top"), width="stretch")
