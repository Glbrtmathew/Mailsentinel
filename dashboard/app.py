from __future__ import annotations

import sys
from pathlib import Path

_DASH_DIR = Path(__file__).resolve().parent
if str(_DASH_DIR) not in sys.path:
    sys.path.insert(0, str(_DASH_DIR))
import _bootstrap  # noqa: F401

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

from dashboard.utils import (
    PALETTE,
    SHIELD_SVG,
    apply_cybersecurity_theme,
    configure_page,
    humanize_feature,
    load_campaigns_data,
    load_evaluation_json,
    load_features_summary_data,
    load_high_risk_samples,
    load_metrics_data,
    load_overview_data,
    load_realtime_entries,
    render_page_header,
    render_section_intro,
    render_stat_strip,
    style_figure,
)

configure_page("MailSentinel — Konsol Keamanan Email", ":material/shield:")


def render_sidebar_telemetry() -> None:
    """Sidebar bersih dengan identitas platform dan panduan skor risiko."""
    with st.sidebar:
        st.markdown(
            f"""
            <div style="padding: 6px 2px 14px 2px; border-bottom: 1px solid rgba(240,246,252,0.08); margin-bottom: 14px;">
                <div style="font-size: 1.02rem; font-weight: 700; color: #F0F6FC; letter-spacing: 0.02em; display: flex; align-items: center;">
                    {SHIELD_SVG}<span>MAILSENTINEL</span>
                </div>
                <div style="font-size: 0.74rem; color: #8B949E; margin-top: 4px; padding-left: 28px;">
                    Sistem Deteksi Penipuan Email & BEC
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown("**Panduan Skor Risiko (0 - 100)**")
        st.markdown(
            """
            <div style="font-size:0.80rem; line-height:1.75; color:#C9D1D9;">
                <span style="color:#2EA043;">&#9632;</span> <b>0 – 39</b> : <b>Diizinkan (Allow)</b><br>
                <span style="color:#8B949E; font-size:0.74rem;">Email dikirim normal ke kotak masuk.</span><br>
                <span style="color:#D29922;">&#9632;</span> <b>40 – 74</b> : <b>Perlu Dicek (Flag)</b><br>
                <span style="color:#8B949E; font-size:0.74rem;">Ditandai agar diperiksa petugas keamanan.</span><br>
                <span style="color:#F85149;">&#9632;</span> <b>75 – 100</b> : <b>Bahaya (Quarantine)</b><br>
                <span style="color:#8B949E; font-size:0.74rem;">Langsung diblokir sebelum dibuka pengguna.</span>
            </div>
            """,
            unsafe_allow_html=True,
        )


def render_command_center() -> None:
    """Halaman utama: Ringkasan Eksekutif Keamanan Email."""
    apply_cybersecurity_theme()

    df = load_overview_data()
    rt_df = load_realtime_entries(limit=5000)
    feat_df = load_features_summary_data()
    campaigns = load_campaigns_data()
    metrics_payload = load_metrics_data()
    audit = load_evaluation_json("data_audit_report.json") or {}

    total = len(df)
    rt_total = len(rt_df)
    hist_total = int((~df["is_realtime"]).sum()) if (not df.empty and "is_realtime" in df.columns) else total
    phishing = int((df["label"] == 1).sum()) if (not df.empty and "label" in df.columns) else 0
    threat_rate = (phishing / total * 100.0) if total else 0.0
    quarantined = int((df["action"] == "quarantine").sum()) if (not df.empty and "action" in df.columns) else 0
    flagged = int((df["action"] == "flag").sum()) if (not df.empty and "action" in df.columns) else 0
    allowed = int((df["action"] == "allow").sum()) if (not df.empty and "action" in df.columns) else 0
    quarantine_coverage = (quarantined / phishing * 100.0) if phishing else 0.0

    comp = metrics_payload.get("comparison", [])
    best_f1 = 0.0
    best_auc = 0.0
    best_model = "N/A"
    if comp:
        sorted_comp = sorted(comp, key=lambda x: x.get("metrics", {}).get("f1", 0.0), reverse=True)
        top = sorted_comp[0]
        best_model = top.get("model_name", "logreg").upper()
        best_f1 = top.get("metrics", {}).get("f1", 0.0) * 100.0
        best_auc = top.get("metrics", {}).get("roc_auc", 0.0)

    status_txt = "STATUS: WASPADA TINGGI" if threat_rate >= 40 else "STATUS: TERKENDALI"
    status_kind = "danger" if threat_rate >= 40 else "safe"
    render_page_header(
        kicker="MAILSENTINEL • RINGKASAN EKSEKUTIF",
        title="Pusat Pemantauan Keamanan Email",
        subtitle=(
            "Ringkasan menyeluruh deteksi email penipuan (phishing) dan penyamaran bisnis (BEC). "
            f"Sistem memantau {hist_total:,} email dataset historis + {rt_total:,} email real-time yang baru masuk"
        ),
        status_text=status_txt,
        status_kind=status_kind,
    )

    if df.empty:
        st.warning("Data hasil pemeriksaan belum tersedia. Jalankan proses pembersihan dan skoring data terlebih dahulu.")
        return

    render_stat_strip(
        [
            {
                "label": "Total Email",
                "value": f"{total:,}",
                "accent": PALETTE["accent"],
            },
            {
                "label": "Data Real-Time",
                "value": f"{rt_total:,}",
                "accent": PALETTE["teal"],
            },
            {
                "label": "Diizinkan (Allow)",
                "value": f"{allowed:,}",
                "accent": PALETTE["safe"],
            },
            {
                "label": "Perlu Dicek (Flag)",
                "value": f"{flagged:,}",
                "accent": PALETTE["warn"],
            },
            {
                "label": "Bahaya (Quarantine)",
                "value": f"{quarantined:,}",
                "accent": PALETTE["danger"],
            },
        ]
    )

    # Bagian Khusus: Data Real-Time Baru Masuk (Terpisah dari Dataset Historis)
    render_section_intro(
        "Data Real-Time yang Baru Masuk",
        "Email yang baru masuk dari hasil pemeriksaan.",
    )
    if rt_df.empty:
        st.markdown(
            '<div class="ms-note-panel">'
            '<b>siap menerima data baru.</b> '
            '<span style="color:#9BA6B2;">Periksa email pada menu <b>02 Uji &amp; Cek Email</b> untuk melihat aliran data masuk secara real-time.</span>'
            "</div>",
            unsafe_allow_html=True,
        )
    else:
        rt_phish = int((rt_df["label"] == 1).sum())
        rt_safe = int((rt_df["label"] == 0).sum())
        rt_allow = int((rt_df["action"] == "allow").sum())
        rt_flag = int((rt_df["action"] == "flag").sum())
        rt_quar = int((rt_df["action"] == "quarantine").sum())
        rt_avg_risk = float(rt_df["risk_score"].mean()) if rt_df["risk_score"].notna().any() else 0.0
        rt_avg_lat = float(rt_df["latency_ms"].mean()) if ("latency_ms" in rt_df.columns and rt_df["latency_ms"].notna().any()) else 0.0

        render_stat_strip(
            [
                {
                    "label": "Data Real-Time",
                    "value": f"{rt_total:,}",
                    "accent": PALETTE["accent"],
                },
                {
                    "label": "Diizinkan (Allow)",
                    "value": f"{rt_allow:,}",
                    "accent": PALETTE["safe"],
                },
                {
                    "label": "Perlu Dicek (Flag)",
                    "value": f"{rt_flag:,}",
                    "accent": PALETTE["warn"],
                },
                {
                    "label": "Bahaya (Quarantine)",
                    "value": f"{rt_quar:,}",
                    "accent": PALETTE["danger"],
                },
                {
                    "label": "Rata-Rata Skor Risiko",
                    "value": f"{rt_avg_risk:.1f} / 100",
                    "accent": PALETTE["teal"],
                },
            ]
        )

        rt_l, rt_r = st.columns([0.95, 1.35], gap="large")
        with rt_l:
            ts_work = rt_df.copy()
            ts_work["ts"] = pd.to_datetime(ts_work["created_at"], errors="coerce")
            ts_work = ts_work.dropna(subset=["ts"])
            if not ts_work.empty:
                hourly = (
                    ts_work.set_index("ts")
                    .resample("3h")
                    .agg(Total=("label", "count"), Penipuan=("label", "sum"))
                    .reset_index()
                )
                hourly["Aman"] = hourly["Total"] - hourly["Penipuan"]
                fig_rt_trend = go.Figure()
                fig_rt_trend.add_trace(go.Bar(x=hourly["ts"], y=hourly["Aman"], name="Aman (0)", marker_color="rgba(46,160,67,0.78)"))
                fig_rt_trend.add_trace(go.Bar(x=hourly["ts"], y=hourly["Penipuan"], name="Penipuan (1)", marker_color="rgba(248,81,73,0.84)"))
                fig_rt_trend.update_layout(barmode="stack", title="Volume Email Baru Masuk Real-Time", xaxis_title="Waktu Masuk", yaxis_title="Jumlah")
                st.plotly_chart(style_figure(fig_rt_trend, height=340, legend_pos="top"), width="stretch")

        with rt_r:
            rt_view = rt_df.head(12).copy()
            rt_view["Penanda"] = "Baru Masuk"
            rt_view["Waktu Masuk"] = pd.to_datetime(rt_view["created_at"]).dt.strftime("%Y-%m-%d %H:%M")
            rt_view["Label"] = rt_view["label"].map({0: "Aman", 1: "Penipuan"}).fillna("-")
            rt_view["Keputusan"] = rt_view["action"].map({"allow": "Loloskan", "flag": "Perlu Dicek", "quarantine": "Blokir"}).fillna("-")
            rt_view["Peluang"] = (rt_view["probability"].fillna(0) * 100).round(1).astype(str) + "%"
            rt_view = rt_view.rename(
                columns={
                    "email_id": "ID",
                    "risk_score": "Skor",
                    "sender_domain": "Domain",
                    "subject": "Subjek",
                }
            )
            rt_cols = [
                c
                for c in ["Penanda", "ID", "Waktu Masuk", "Label", "Skor", "Peluang", "Keputusan", "Domain", "Subjek"]
                if c in rt_view.columns
            ]
            st.dataframe(rt_view[rt_cols], width="stretch", height=340, hide_index=True)

    # Bagian 1 (Asimetris 1.35 : 0.95): Pemisahan Skor Risiko & Distribusi Keputusan
    render_section_intro(
        "Seberapa Jelas Sistem Membedakan Email Aman dan Penipuan?",
        "Grafik kiri menunjukkan sebaran skor risiko: email aman semestinya berada di zona hijau (0-39), sedangkan penipuan di zona merah (75-100). Grafik kanan merangkum keputusan akhir sistem.",
    )
    r1c1, r1c2 = st.columns([1.35, 0.95], gap="large")
    with r1c1:
        if "risk_score" in df.columns:
            sample = df[["risk_score", "label"]].dropna().sample(min(25000, len(df)), random_state=42)
            sample["Jenis Email"] = sample["label"].map({0: "Email Aman", 1: "Email Penipuan"})
            fig_sep = px.histogram(
                sample,
                x="risk_score",
                color="Jenis Email",
                nbins=40,
                barmode="overlay",
                opacity=0.72,
                color_discrete_map={"Email Aman": PALETTE["safe"], "Email Penipuan": PALETTE["danger"]},
                title="Sebaran Skor Risiko: Email Aman vs Penipuan",
            )
            fig_sep.add_vrect(x0=0, x1=39, fillcolor="rgba(46,160,67,0.06)", line_width=0)
            fig_sep.add_vrect(x0=40, x1=74, fillcolor="rgba(210,153,34,0.06)", line_width=0)
            fig_sep.add_vrect(x0=75, x1=100, fillcolor="rgba(248,81,73,0.08)", line_width=0)
            fig_sep.add_vline(x=39, line_dash="dash", line_color=PALETTE["warn"])
            fig_sep.add_vline(x=74, line_dash="dash", line_color=PALETTE["danger"])
            fig_sep.add_annotation(x=19, y=0.96, yref="paper", text="AMAN (0-39)", showarrow=False, font=dict(size=10, color="#56D364"))
            fig_sep.add_annotation(x=57, y=0.96, yref="paper", text="PERLU DICEK (40-74)", showarrow=False, font=dict(size=10, color="#E3B341"))
            fig_sep.add_annotation(x=87, y=0.96, yref="paper", text="BLOKIR (75-100)", showarrow=False, font=dict(size=10, color="#FF7B72"))
            fig_sep.update_layout(xaxis_title="Skor Risiko (0 = Sangat Aman, 100 = Sangat Berbahaya)", yaxis_title="Jumlah Email")
            st.plotly_chart(style_figure(fig_sep, height=390, legend_pos="top"), width="stretch")

    with r1c2:
        act_df = pd.DataFrame(
            {
                "Keputusan": ["Diizinkan (Allow)", "Perlu Dicek (Flag)", "Diblokir (Quarantine)"],
                "Jumlah": [allowed, flagged, quarantined],
            }
        )
        fig_donut = go.Figure(
            go.Pie(
                labels=act_df["Keputusan"],
                values=act_df["Jumlah"],
                hole=0.62,
                marker=dict(
                    colors=[PALETTE["safe"], PALETTE["warn"], PALETTE["danger"]],
                    line=dict(color=PALETTE["bg"], width=2),
                ),
                textinfo="percent",
                textposition="inside",
                insidetextorientation="horizontal",
                hovertemplate="%{label}: %{value:,} email (%{percent})<extra></extra>",
            )
        )
        fig_donut.update_layout(
            title="Proporsi Keputusan Akhir Sistem",
            annotations=[
                dict(
                    text=f"<b>{total:,}</b><br><span style='font-size:11px;color:#9BA6B2'>Total Email</span>",
                    x=0.5,
                    y=0.5,
                    font=dict(size=15, color=PALETTE["text"]),
                    showarrow=False,
                )
            ],
        )
        st.plotly_chart(style_figure(fig_donut, height=390, legend_pos="bottom"), width="stretch")

    # Bagian 2 (Asimetris 1.0 : 1.15): Ciri Penipuan & Pengaruh Panjang Email
    render_section_intro(
        "Ciri Penipuan yang Paling Sering Muncul & Pengaruh Panjang Pesan",
        "Mengidentifikasi trik yang paling sering dipakai pelaku penipuan (seperti kalimat mendesak atau menyamar jadi atasan) serta membandingkan risiko berdasarkan jumlah kata.",
    )
    r2c1, r2c2 = st.columns([1.0, 1.15], gap="large")
    with r2c1:
        if not feat_df.empty and "label" in feat_df.columns:
            signal_cols = [
                "has_urgent_words",
                "has_exec_impersonation",
                "has_bec_keywords",
                "risky_attachment",
                "has_ip_url",
                "has_shortened_url",
                "has_suspicious_tld",
                "has_html_tags",
                "sender_reply_mismatch",
            ]
            phish_feats = feat_df[feat_df["label"] == 1]
            sig_rows = [
                {"Ciri Penipuan": humanize_feature(col), "Kemunculan (%)": round(float(phish_feats[col].mean() * 100.0), 2)}
                for col in signal_cols
                if col in phish_feats.columns
            ]
            sig_df = pd.DataFrame(sig_rows).sort_values("Kemunculan (%)", ascending=True)
            fig_vec = px.bar(
                sig_df,
                x="Kemunculan (%)",
                y="Ciri Penipuan",
                orientation="h",
                text="Kemunculan (%)",
                color_discrete_sequence=[PALETTE["accent"]],
                title="Persentase Ciri Berbahaya pada Email Penipuan",
            )
            fig_vec.update_traces(texttemplate="%{text:.2f}%", textposition="outside")
            fig_vec.update_layout(yaxis_title="", xaxis_title="Persentase Kemunculan (%)", xaxis_range=[0, max(18, sig_df["Kemunculan (%)"].max() * 1.24)])
            st.plotly_chart(style_figure(fig_vec, height=380, show_legend=False), width="stretch")

    with r2c2:
        if not feat_df.empty and "word_count" in feat_df.columns:
            bins = [-1, 9, 50, 150, 400, 1000000]
            labels_bin = ["<10 kata (Pendek)", "10-50 kata", "51-150 kata", "151-400 kata", "400+ kata"]
            wc_work = feat_df[["word_count", "label"]].copy()
            wc_work["Kelompok Panjang"] = pd.cut(wc_work["word_count"], bins=bins, labels=labels_bin)
            wc_agg = (
                wc_work.groupby("Kelompok Panjang", observed=False)
                .agg(
                    Penipuan=("label", lambda s: int((s == 1).sum())),
                    Aman=("label", lambda s: int((s == 0).sum())),
                    RasioPenipuan=("label", lambda s: float(s.mean() * 100.0)),
                )
                .reset_index()
            )
            fig_wc = make_subplots(specs=[[{"secondary_y": True}]])
            fig_wc.add_trace(
                go.Bar(x=wc_agg["Kelompok Panjang"], y=wc_agg["Aman"], name="Email Aman", marker_color="rgba(46,160,67,0.78)"),
                secondary_y=False,
            )
            fig_wc.add_trace(
                go.Bar(x=wc_agg["Kelompok Panjang"], y=wc_agg["Penipuan"], name="Email Penipuan", marker_color="rgba(248,81,73,0.82)"),
                secondary_y=False,
            )
            fig_wc.add_trace(
                go.Scatter(x=wc_agg["Kelompok Panjang"], y=wc_agg["RasioPenipuan"], name="Persentase Penipuan (%)", mode="lines+markers", line=dict(color=PALETTE["teal"], width=2.4)),
                secondary_y=True,
            )
            fig_wc.update_layout(barmode="group", title="Perbandingan Email Aman vs Penipuan per Panjang Teks")
            fig_wc.update_yaxes(title_text="Jumlah Email", secondary_y=False)
            fig_wc.update_yaxes(title_text="Rasio Penipuan (%)", range=[0, 100], secondary_y=True)
            st.plotly_chart(style_figure(fig_wc, height=380, legend_pos="top"), width="stretch")

    # Bagian 3 (Asimetris 1.15 : 0.95): Kampanye Serangan & Alur Penyaringan Data
    render_section_intro(
        "Kelompok Serangan Terbesar & Ringkasan Kinerja Model AI",
        "Email penipuan yang memiliki pola kata serupa dikelompokkan menjadi kampanye serangan. Di sebelah kanan adalah ringkasan perbandingan performa tiga model AI MailSentinel.",
    )
    r3c1, r3c2 = st.columns([1.1, 1.0], gap="large")
    with r3c1:
        if campaigns:
            cdf = pd.DataFrame(campaigns).sort_values("size", ascending=True).tail(10).copy()
            cdf["nama_ringkas"] = cdf["campaign_name"].astype(str).str.slice(0, 34)
            fig_camp = px.bar(
                cdf,
                x="size",
                y="nama_ringkas",
                orientation="h",
                text="size",
                color_discrete_sequence=[PALETTE["danger"]],
                title="10 Kelompok Kampanye Penipuan Terbesar",
                hover_data=["top_terms"],
            )
            fig_camp.update_traces(texttemplate="%{text:,}", textposition="outside")
            fig_camp.update_layout(yaxis_title="", xaxis_title="Jumlah Email Serupa", xaxis_range=[0, cdf["size"].max() * 1.18])
            st.plotly_chart(style_figure(fig_camp, height=370, show_legend=False), width="stretch")

    with r3c2:
        if comp:
            rows = []
            for item in comp:
                m = item.get("metrics", {})
                rows.append(
                    {
                        "Model AI": item.get("model_name", "").upper(),
                        "Ketepatan (Precision)": m.get("precision", 0.0),
                        "Daya Tangkap (Recall)": m.get("recall", 0.0),
                        "Keseimbangan (F1)": m.get("f1", 0.0),
                        "Skor ROC-AUC": m.get("roc_auc", 0.0),
                    }
                )
            mdf = pd.DataFrame(rows).melt(id_vars="Model AI", var_name="Metrik", value_name="Skor")
            fig_mod = px.bar(
                mdf,
                x="Metrik",
                y="Skor",
                color="Model AI",
                barmode="group",
                range_y=[0.82, 1.03],
                color_discrete_sequence=[PALETTE["accent"], PALETTE["warn"], PALETTE["teal"]],
                title="Perbandingan Ketepatan Tiga Model AI (Skala 0 - 1)",
            )
            fig_mod.update_xaxes(tickangle=-15)
            st.plotly_chart(style_figure(fig_mod, height=370, legend_pos="top"), width="stretch")

    # Bagian 4: Funnel Pembersihan Data + Daftar Email Berisiko Tertinggi
    render_section_intro(
        "Daftar Email Berisiko Tertinggi",
        "Menampilkan 15 email dengan skor bahaya tertinggi beserta cuplikan isinya, disertai ringkasan alur penyaringan data dari awal hingga akhir.",
    )
    b1, b2 = st.columns([0.8, 1.5], gap="large")
    with b1:
        funnel_stages = [
            "1. Data Mentah CSV",
            "2. Lolos Audit Dasar",
            "3. Bersih Tanpa Duplikat",
            "4. Diblokir (Karantina)",
        ]
        funnel_vals = [
            audit.get("total_rows", total),
            audit.get("valid_rows_after_dedup", total),
            total,
            quarantined,
        ]
        fig_fun = go.Figure(
            go.Funnel(
                y=funnel_stages,
                x=funnel_vals,
                textinfo="value+percent initial",
                marker={"color": [PALETTE["accent"], PALETTE["teal"], PALETTE["warn"], PALETTE["danger"]]},
            )
        )
        fig_fun.update_layout(title="Alur Penyaringan Data Email")
        st.plotly_chart(style_figure(fig_fun, height=390, show_legend=False), width="stretch")

    with b2:
        high_samples = load_high_risk_samples(limit=15)
        if not high_samples.empty:
            display_df = high_samples.copy()
            display_df["Sumber"] = display_df["is_realtime"].map({True: "Baru Masuk", False: "Dataset Historis"}) if "is_realtime" in display_df.columns else "Dataset Historis"
            display_df["Label Asli"] = display_df["label"].map({0: "Aman", 1: "Penipuan"})
            display_df["Keputusan"] = display_df["action"].map({"allow": "Loloskan", "flag": "Perlu Dicek", "quarantine": "Blokir"})
            display_df["Peluang Bahaya"] = (display_df["probability"] * 100).round(2).astype(str) + "%"
            display_df = display_df.rename(
                columns={
                    "risk_score": "Skor Risiko",
                    "sender_domain": "Domain Pengirim",
                    "subject": "Subjek Email",
                    "preview": "Cuplikan Isi Email",
                }
            )
            cols_order = [
                c
                for c in ["Sumber", "Skor Risiko", "Peluang Bahaya", "Keputusan", "Label Asli", "Domain Pengirim", "Subjek Email", "Cuplikan Isi Email"]
                if c in display_df.columns
            ]
            st.dataframe(display_df[cols_order], width="stretch", height=390, hide_index=True)


render_sidebar_telemetry()

pg = st.navigation(
    {
        "Ringkasan Utama": [
            st.Page(render_command_center, title="Pusat Pemantauan", icon=":material/shield:", default=True),
        ],
        "Operasi & Pengujian": [
            st.Page("pages/01_Security_Overview.py", title="01 Statistik Keamanan", icon=":material/monitoring:"),
            st.Page("pages/02_Email_Threat_Analyzer.py", title="02 Uji & Cek Email", icon=":material/manage_search:"),
            st.Page("pages/06_Data_Masuk_RealTime.py", title="03 Data Masuk Real-Time", icon=":material/bolt:"),
        ],
        "Hasil Analisis Kampanye & Tautan": [
            st.Page("pages/03_Campaign_Intelligence.py", title="04 Hasil Analisis Kampanye & Jaringan", icon=":material/hub:"),
            st.Page("pages/04_Threat_Analytics.py", title="05 Hasil Analisis Tautan", icon=":material/analytics:"),
        ],
        "Kualitas Sistem": [
            st.Page("pages/05_Model_Monitoring.py", title="06 Kesehatan Model", icon=":material/speed:"),
        ],
    }
)
pg.run()
