"""Halaman Khusus: Pemantauan & Analitik Data Baru Masuk Real-Time (PostgreSQL Live Feed)."""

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
from plotly.subplots import make_subplots
import streamlit as st

from dashboard.utils import (
    ENTITY_LABELS_ID,
    PALETTE,
    apply_cybersecurity_theme,
    clear_realtime_caches,
    configure_page,
    humanize_feature,
    load_realtime_entries,
    load_realtime_urls,
    render_page_header,
    render_section_intro,
    render_stat_strip,
    style_figure,
)

configure_page("Data Real-Time | MailSentinel", ":material/bolt:")
apply_cybersecurity_theme()

rt_df = load_realtime_entries(limit=1000)
rt_urls = load_realtime_urls(limit=2000)

render_page_header(
    kicker="OPERASI REAL-TIME • ALIRAN DATA",
    title="Pemantauan Email yang Baru Masuk",
    subtitle=(
        "Seluruh email yang masuk akan diperiksa dan dicatat ke dalam database"
    ),
    status_text=f"{len(rt_df):,} EMAIL BARU MASUK" if not rt_df.empty else "MENUNGGU DATA MASUK",
    status_kind="safe" if not rt_df.empty else "info",
)

if rt_df.empty:
    st.markdown(
        '<div class="ms-note-panel">'
        '<b>Belum ada email real-time yang masuk didatabase.</b><br>'
        '<span style="color:#9BA6B2;">Silakan periksa email pada halaman <b>Uji &amp; Cek Email</b>, lalu klik Muat Ulang.</span>'
        "</div>",
        unsafe_allow_html=True,
    )
    st.stop()

# Kontrol Filter & Pencarian Interaktif
fc1, fc2, fc3, fc4, fc5 = st.columns([1.0, 1.0, 0.9, 1.4, 0.7], gap="small")
act_lbl_map = {"allow": "Loloskan (Allow)", "flag": "Perlu Dicek (Flag)", "quarantine": "Blokir (Quarantine)"}
sel_act = fc1.selectbox("Keputusan Sistem", ["Semua Keputusan"] + list(act_lbl_map.values()), index=0)
sel_lbl = fc2.selectbox("Label Dataset", ["Semua Label", "1 - Penipuan", "0 - Aman"], index=0)
models_avail = sorted(rt_df["model_name"].dropna().astype(str).str.upper().unique().tolist())
sel_mod = fc3.selectbox("Model", ["Semua Model"] + models_avail, index=0)
search_q = fc4.text_input("Cari Subjek / Domain / Isi", placeholder="Ketik kata kunci, domain, atau invoice...")
with fc5:
    st.markdown("<div style='height: 27px;'></div>", unsafe_allow_html=True)
    if st.button("Segarkan", width="stretch"):
        clear_realtime_caches()
        st.rerun()

rev_act = {v: k for k, v in act_lbl_map.items()}
mask = pd.Series(True, index=rt_df.index)
if sel_act != "Semua Keputusan":
    mask &= rt_df["action"] == rev_act[sel_act]
if sel_lbl == "1 - Penipuan":
    mask &= rt_df["label"] == 1
elif sel_lbl == "0 - Aman":
    mask &= rt_df["label"] == 0
if sel_mod != "Semua Model":
    mask &= rt_df["model_name"].astype(str).str.upper() == sel_mod
if search_q.strip():
    q = search_q.strip().lower()
    mask &= (
        rt_df["subject"].fillna("").str.lower().str.contains(q, regex=False)
        | rt_df["sender_domain"].fillna("").str.lower().str.contains(q, regex=False)
        | rt_df["preview"].fillna("").str.lower().str.contains(q, regex=False)
    )

f_df = rt_df.loc[mask].copy()

total_rt = len(f_df)
phish_rt = int((f_df["label"] == 1).sum()) if total_rt else 0
safe_rt = int((f_df["label"] == 0).sum()) if total_rt else 0
allow_rt = int((f_df["action"] == "allow").sum()) if total_rt else 0
flag_rt = int((f_df["action"] == "flag").sum()) if total_rt else 0
quar_rt = int((f_df["action"] == "quarantine").sum()) if total_rt else 0
avg_risk = float(f_df["risk_score"].mean()) if (total_rt and f_df["risk_score"].notna().any()) else 0.0
avg_lat = float(f_df["latency_ms"].mean()) if (total_rt and f_df["latency_ms"].notna().any()) else 0.0

render_stat_strip(
    [
        {
            "label": "Data Real-Time",
            "value": f"{total_rt:,}",
            "accent": PALETTE["accent"],
        },
        {
            "label": "Diizinkan (Allow)",
            "value": f"{allow_rt:,}",
            "accent": PALETTE["safe"],
        },
        {
            "label": "Perlu Dicek (Flag)",
            "value": f"{flag_rt:,}",
            "accent": PALETTE["warn"],
        },
        {
            "label": "Bahaya (Quarantine)",
            "value": f"{quar_rt:,}",
            "accent": PALETTE["danger"],
        },
        {
            "label": "Rata-Rata Skor Risiko",
            "value": f"{avg_risk:.1f} / 100",
            "accent": PALETTE["teal"],
        },
    ]
)

if f_df.empty:
    st.markdown(
        '<div class="ms-note-panel">Tidak ada email yang cocok dengan kombinasi filter saat ini.</div>',
        unsafe_allow_html=True,
    )
    st.stop()

# Baris 1 (Asimetris 1.35 : 0.95): Tren Per Jam & Proporsi Keputusan
render_section_intro(
    "Aliran Data Email Real-Time & Proporsi Keputusan Sistem",
    "Grafik kiri memperlihatkan jumlah email baru masuk per jam beserta persentase penipuan. Grafik kanan menunjukkan pembagian keputusan akhir sistem.",
)
r1c1, r1c2 = st.columns([1.35, 0.95], gap="large")
with r1c1:
    ts_work = f_df.copy()
    ts_work["ts"] = pd.to_datetime(ts_work["created_at"], errors="coerce")
    ts_work = ts_work.dropna(subset=["ts"])
    if not ts_work.empty:
        hourly = (
            ts_work.set_index("ts")
            .resample("2h")
            .agg(Total=("label", "count"), Penipuan=("label", "sum"))
            .reset_index()
        )
        hourly["Aman"] = hourly["Total"] - hourly["Penipuan"]
        hourly["RasioPenipuan"] = (hourly["Penipuan"] / hourly["Total"].replace(0, 1) * 100.0).round(1)

        fig_hr = make_subplots(specs=[[{"secondary_y": True}]])
        fig_hr.add_trace(
            go.Bar(x=hourly["ts"], y=hourly["Aman"], name="Email Aman (0)", marker_color="rgba(46,160,67,0.78)"),
            secondary_y=False,
        )
        fig_hr.add_trace(
            go.Bar(x=hourly["ts"], y=hourly["Penipuan"], name="Email Penipuan (1)", marker_color="rgba(248,81,73,0.84)"),
            secondary_y=False,
        )
        fig_hr.add_trace(
            go.Scatter(x=hourly["ts"], y=hourly["RasioPenipuan"], name="Rasio Penipuan (%)", mode="lines+markers", line=dict(color=PALETTE["teal"], width=2.2)),
            secondary_y=True,
        )
        fig_hr.update_layout(barmode="stack", title="Volume Email Baru Masuk per 2 Jam & Rasio Ancaman")
        fig_hr.update_yaxes(title_text="Jumlah Email", secondary_y=False)
        fig_hr.update_yaxes(title_text="Rasio Penipuan (%)", range=[0, 105], secondary_y=True)
        st.plotly_chart(style_figure(fig_hr, height=380, legend_pos="top"), width="stretch")

with r1c2:
    act_counts = f_df["action"].value_counts()
    act_df = pd.DataFrame(
        {
            "Keputusan": ["Loloskan (Allow)", "Perlu Dicek (Flag)", "Blokir (Quarantine)"],
            "Jumlah": [int(act_counts.get("allow", 0)), int(act_counts.get("flag", 0)), int(act_counts.get("quarantine", 0))],
        }
    )
    fig_donut = go.Figure(
        go.Pie(
            labels=act_df["Keputusan"],
            values=act_df["Jumlah"],
            hole=0.62,
            marker=dict(colors=[PALETTE["safe"], PALETTE["warn"], PALETTE["danger"]], line=dict(color=PALETTE["bg"], width=2)),
            textinfo="percent",
            textposition="inside",
            insidetextorientation="horizontal",
        )
    )
    fig_donut.update_layout(
        title="Distribusi Keputusan pada Data Baru Masuk",
        annotations=[
            dict(
                text=f"<b>{total_rt:,}</b><br><span style='font-size:11px;color:#9BA6B2'>Email Baru</span>",
                x=0.5,
                y=0.5,
                font=dict(size=15, color=PALETTE["text"]),
                showarrow=False,
            )
        ],
    )
    st.plotly_chart(style_figure(fig_donut, height=380, legend_pos="bottom"), width="stretch")

# Baris 2 (Asimetris 1.0 : 1.25): Ciri Penipuan Data Baru & Sebaran Skor Risiko
render_section_intro(
    "Ciri Penipuan yang Ditemukan & Sebaran Skor Risiko Data Yang Baru Masuk",
    "Melihat trik apa yang paling sering terdeteksi pada email yang baru masuk serta sebaran skor risiko.",
)
r2c1, r2c2 = st.columns([1.0, 1.25], gap="large")
with r2c1:
    sig_keys = [
        "has_urgent_words",
        "has_bec_keywords",
        "has_exec_impersonation",
        "sender_reply_mismatch",
        "has_ip_url",
        "has_shortened_url",
        "has_suspicious_tld",
        "risky_attachment",
        "has_double_extension",
    ]
    phish_json_rows = [fj for fj, lbl in zip(f_df["features_json"], f_df["label"]) if lbl == 1 and isinstance(fj, dict)]
    if phish_json_rows:
        sig_stats = []
        for k in sig_keys:
            rate = sum(1 for fj in phish_json_rows if fj.get(k)) / len(phish_json_rows) * 100.0
            sig_stats.append({"Ciri Terdeteksi": humanize_feature(k), "Kemunculan (%)": round(rate, 1)})
        sig_df = pd.DataFrame(sig_stats).sort_values("Kemunculan (%)", ascending=True)
        fig_sig = px.bar(
            sig_df,
            x="Kemunculan (%)",
            y="Ciri Terdeteksi",
            orientation="h",
            text="Kemunculan (%)",
            color_discrete_sequence=[PALETTE["accent"]],
            title="Ciri Berbahaya pada Penipuan Baru Masuk (%)",
        )
        fig_sig.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
        fig_sig.update_layout(yaxis_title="", xaxis_title="Persentase Kemunculan (%)", xaxis_range=[0, max(20, sig_df["Kemunculan (%)"].max() * 1.25)])
        st.plotly_chart(style_figure(fig_sig, height=380, show_legend=False), width="stretch")

with r2c2:
    hist_df = f_df[["risk_score", "label"]].dropna().copy()
    hist_df["Jenis Email"] = hist_df["label"].map({0: "Email Aman (0)", 1: "Email Penipuan (1)"})
    fig_hist = px.histogram(
        hist_df,
        x="risk_score",
        color="Jenis Email",
        nbins=25,
        barmode="overlay",
        opacity=0.75,
        color_discrete_map={"Email Aman (0)": PALETTE["safe"], "Email Penipuan (1)": PALETTE["danger"]},
        title="Sebaran Skor Risiko Email Baru Masuk",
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

# Baris 3 (Asimetris 1.1 : 1.0): Domain Tautan Berisiko & Entitas BEC (NER)
render_section_intro(
    "Domain Tautan & Data Penting (NER) yang Ditemukan pada Data YangBaru Masuk",
    "Domain tujuan dari tautan di dalam email yang baru masuk serta frekuensi temuan informasi sensitif (perusahaan, nominal uang, rekening, dan invoice).",
)
r3c1, r3c2 = st.columns([1.1, 1.0], gap="large")
with r3c1:
    if not rt_urls.empty:
        scoped_eids = set(f_df["email_id"])
        u_sub = rt_urls[rt_urls["email_id"].isin(scoped_eids)]
        if not u_sub.empty:
            top_udom = u_sub["domain"].value_counts().head(10).reset_index()
            top_udom.columns = ["Domain", "Jumlah"]
            fig_udom = px.bar(
                top_udom.sort_values("Jumlah"),
                x="Jumlah",
                y="Domain",
                orientation="h",
                text="Jumlah",
                color_discrete_sequence=[PALETTE["danger"]],
                title="10 Domain Tautan Terbanyak di Email Baru Masuk",
            )
            fig_udom.update_traces(textposition="outside")
            fig_udom.update_layout(yaxis_title="", xaxis_title="Jumlah Kemunculan", xaxis_range=[0, top_udom["Jumlah"].max() * 1.2])
            st.plotly_chart(style_figure(fig_udom, height=360, show_legend=False), width="stretch")

with r3c2:
    ent_totals: dict[str, int] = {}
    for fj in f_df["features_json"]:
        if isinstance(fj, dict) and isinstance(fj.get("entities"), dict):
            for etype, vals in fj["entities"].items():
                if vals:
                    ent_totals[etype] = ent_totals.get(etype, 0) + len(vals)
    if ent_totals:
        ent_df = pd.DataFrame(
            [{"Jenis Data": ENTITY_LABELS_ID.get(k, k), "Total Temuan": v} for k, v in ent_totals.items()]
        ).sort_values("Total Temuan")
        fig_ent = px.bar(
            ent_df,
            x="Total Temuan",
            y="Jenis Data",
            orientation="h",
            text="Total Temuan",
            color_discrete_sequence=[PALETTE["teal"]],
            title="Total Entitas Penting Terekstrak (NER)",
        )
        fig_ent.update_traces(textposition="outside")
        fig_ent.update_layout(yaxis_title="", xaxis_title="Jumlah Temuan", xaxis_range=[0, ent_df["Total Temuan"].max() * 1.22])
        st.plotly_chart(style_figure(fig_ent, height=360, show_legend=False), width="stretch")

# Bagian 4: Tabel Lengkap + Inspektor Interaktif per Email ID
render_section_intro(
    "Daftar Lengkap Email Yang Baru Masuk",
    "Pilih salah satu ID Email untuk memeriksa penjelasan dari hasil model dan isinya.",
)

tbl_view = f_df.copy()
tbl_view["Penanda"] = "Baru Masuk"
tbl_view["Waktu Masuk"] = pd.to_datetime(tbl_view["created_at"]).dt.strftime("%Y-%m-%d %H:%M:%S")
tbl_view["Label Dataset"] = tbl_view["label"].map({0: "Aman", 1: "Penipuan"}).fillna("-")
tbl_view["Keputusan"] = tbl_view["action"].map({"allow": "Loloskan", "flag": "Perlu Dicek", "quarantine": "Blokir"}).fillna("-")
tbl_view["Peluang"] = (tbl_view["probability"].fillna(0) * 100).round(1).astype(str) + "%"
tbl_view = tbl_view.rename(
    columns={
        "email_id": "ID SQL",
        "risk_score": "Skor Risiko",
        "model_name": "Model",
        "sender_domain": "Domain Pengirim",
        "subject": "Subjek",
        "preview": "Cuplikan Isi Email",
    }
)
show_cols = [
    c
    for c in ["Penanda", "ID SQL", "Waktu Masuk", "Label Dataset", "Skor Risiko", "Peluang", "Keputusan", "Model AI", "Domain Pengirim", "Subjek", "Cuplikan Isi Email"]
    if c in tbl_view.columns
]
st.dataframe(tbl_view[show_cols], width="stretch", height=360, hide_index=True)

# Inspektor Interaktif Email Real-Time
id_choices = [
    f"#{int(r['email_id'])} — [{('PENIPUAN' if r['label'] == 1 else 'AMAN')} | Skor {r['risk_score']:.1f}] {str(r['subject'] or r['preview'])[:60]}"
    for _, r in f_df.head(100).iterrows()
]
if id_choices:
    sel_choice = st.selectbox("Inspeksi Salah Satu Email Baru Masuk", id_choices, index=0)
    sel_eid = int(sel_choice.split(" ", 1)[0].lstrip("#"))
    sel_row = f_df[f_df["email_id"] == sel_eid].iloc[0]

    d1, d2 = st.columns([1.05, 1.15], gap="large")
    with d1:
        st.markdown(f"**ID SQL:** `#{sel_eid}` &nbsp;|&nbsp; **Pengirim:** `{sel_row['sender'] or '-'}` &nbsp;|&nbsp; **Reply-To:** `{sel_row['reply_to'] or '-'}`")
        st.text_area("Isi Lengkap Email Tersimpan", value=str(sel_row["raw_text"] or ""), height=220, disabled=True)
        fj = sel_row["features_json"] if isinstance(sel_row["features_json"], dict) else {}
        ents_row = fj.get("entities", {})
        if isinstance(ents_row, dict):
            non_empty_ents = {k: v for k, v in ents_row.items() if v}
            if non_empty_ents:
                st.markdown("**Data Penting Terekstrak (NER):**")
                for ek, ev in non_empty_ents.items():
                    st.markdown(f"- **{ENTITY_LABELS_ID.get(ek, ek)}:** " + ", ".join(f"`{x}`" for x in ev))

    with d2:
        exp_list = sel_row["explanation"] if isinstance(sel_row["explanation"], list) else []
        if exp_list:
            edf = pd.DataFrame(exp_list)
            edf["Faktor"] = edf["feature"].map(humanize_feature)
            edf["Pengaruh"] = edf["direction"].map({"phishing": "Mengarah ke Penipuan", "legitimate": "Mengarah ke Aman"})
            fig_loc = px.bar(
                edf.sort_values("shap_value"),
                x="shap_value",
                y="Faktor",
                color="Pengaruh",
                orientation="h",
                color_discrete_map={"Mengarah ke Penipuan": PALETTE["danger"], "Mengarah ke Aman": PALETTE["safe"]},
                title=f"Penjelasan SHAP untuk Email #{sel_eid}",
            )
            fig_loc.add_vline(x=0, line_color="#9BA6B2", line_width=1)
            fig_loc.update_layout(yaxis_title="", xaxis_title="Kekuatan Pengaruh (SHAP)")
            st.plotly_chart(style_figure(fig_loc, height=340, legend_pos="top"), width="stretch")
        else:
            st.markdown('<div class="ms-note-panel">Detail SHAP tidak tersimpan pada baris ini.</div>', unsafe_allow_html=True)
