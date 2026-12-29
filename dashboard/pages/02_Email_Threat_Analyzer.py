"""Halaman 02: Pemeriksaan Keamanan Email Lengkap & Interaktif."""

from __future__ import annotations

import json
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
import streamlit.components.v1 as components
from pyvis.network import Network

from dashboard.utils import (
    ENTITY_LABELS_ID,
    PALETTE,
    SIGNAL_EXPLAINER_ID,
    analyze_email,
    apply_cybersecurity_theme,
    configure_page,
    humanize_feature,
    render_page_header,
    render_section_intro,
    render_stat_strip,
    style_figure,
)
from src.feature_engineering.url_features import extract_urls_from_text

configure_page("02 Uji & Cek Email | MailSentinel", ":material/manage_search:")
apply_cybersecurity_theme()

render_page_header(
    kicker="OPERASI & PENGUJIAN • PEMERIKSAAN EMAIL",
    title="Pemeriksaan Keamanan Email",
    subtitle=(
        "Inputkan email yang ingin Anda periksa"
    ),
    status_text="PEMERIKSAAN SIAP",
    status_kind="info",
)

MODEL_OPTIONS = {
    "XGBoost (Disarankan)": "xgboost",
    "Logistic Regression": "logreg",
    "DistilBERT": "bert",
}


def _build_email_relationship_graph(
    res: dict,
    extracted_urls: list[dict],
    sender_input: str,
    reply_to_input: str,
    subject_input: str,
    focus_layers: list[str],
) -> tuple[str, dict[str, int]]:
    """Bangun graf jaringan interaktif khusus untuk 1 email yang sedang diperiksa."""
    ef = res.get("extracted_features", {})
    ents = res.get("entities", {})
    cm = res.get("campaign_match")
    action = res.get("action", "allow")
    risk = res.get("risk_score", 0.0)

    center_color = (
        PALETTE["danger"] if action == "quarantine" else PALETTE["warn"] if action == "flag" else PALETTE["safe"]
    )
    net = Network(height="500px", width="100%", bgcolor="#0B0F14", font_color="#E6EDF3")
    net.barnes_hut(gravity=-2600, central_gravity=0.35, spring_length=135)

    subj_label = (subject_input or ef.get("subject") or "Email Diperiksa").strip()[:32]
    net.add_node(
        "center_email",
        label=f"Email: {subj_label}",
        color=center_color,
        size=28,
        shape="dot",
        title=f"Skor Risiko: {risk:.1f}/100 | Keputusan: {action.upper()}",
    )

    counts = {"simpul": 1, "relasi": 0}

    def add_node_edge(
        nid: str,
        label: str,
        color: str,
        size: int,
        title: str,
        rel: str,
        parent: str = "center_email",
        edge_color: str = "rgba(155,166,178,0.45)",
    ) -> None:
        if nid not in net.get_nodes():
            net.add_node(nid, label=label, color=color, size=size, title=title)
            counts["simpul"] += 1
        net.add_edge(parent, nid, title=rel, label=rel, color=edge_color, font={"size": 10, "color": "#8B949E"})
        counts["relasi"] += 1

    # 1. Pengirim & Balasan
    if "Pengirim" in focus_layers:
        sender_val = (sender_input or ef.get("sender") or "").strip()
        sender_dom = ef.get("sender_domain")
        reply_val = (reply_to_input or ef.get("reply_to") or "").strip()
        mismatch = bool(ef.get("sender_reply_mismatch"))

        if sender_val:
            add_node_edge(
                f"sender:{sender_val}",
                f"Pengirim: {sender_val[:26]}",
                PALETTE["accent"],
                18,
                f"Alamat Pengirim: {sender_val}",
                "dikirim oleh",
            )
            if sender_dom:
                add_node_edge(
                    f"dom:{sender_dom}",
                    f"Domain: {sender_dom}",
                    PALETTE["warn"] if mismatch else PALETTE["teal"],
                    16,
                    f"Domain Pengirim: {sender_dom}",
                    "domain pengirim",
                    parent=f"sender:{sender_val}",
                )
        elif sender_dom:
            add_node_edge(
                f"dom:{sender_dom}",
                f"Domain: {sender_dom}",
                PALETTE["teal"],
                16,
                f"Domain Pengirim: {sender_dom}",
                "domain pengirim",
            )

        if reply_val:
            add_node_edge(
                f"reply:{reply_val}",
                f"Balasan: {reply_val[:26]}",
                PALETTE["danger"] if mismatch else PALETTE["safe"],
                18,
                f"Alamat Reply-To: {reply_val}" + (" (TIDAK COCOK dengan pengirim!)" if mismatch else ""),
                "balasan berbeda!" if mismatch else "alamat balasan",
                edge_color=PALETTE["danger"] if mismatch else "rgba(46,160,67,0.55)",
            )

    # 2. Tautan & Domain Tujuan
    if "Tautan & Domain" in focus_layers:
        for idx, u in enumerate(extracted_urls[:12]):
            dom = u.get("domain", "unknown")
            risky_url = bool(u.get("is_ip_based") or u.get("is_shortened") or u.get("has_at_symbol") or u.get("has_suspicious_tld"))
            u_color = PALETTE["danger"] if risky_url else PALETTE["warn"]
            flags = [
                lbl
                for cond, lbl in [
                    (u.get("is_ip_based"), "Alamat IP"),
                    (u.get("is_shortened"), "Pemendek Link"),
                    (u.get("has_suspicious_tld"), "TLD Berisiko"),
                    (u.get("has_at_symbol"), "Simbol '@'"),
                ]
                if cond
            ]
            flag_txt = ", ".join(flags) if flags else "URL standar"
            uid = f"url:{idx}"
            add_node_edge(
                uid,
                f"Link: {dom[:24]}",
                u_color,
                16,
                f"URL: {u.get('url')}\nIndikasi: {flag_txt}",
                "memuat tautan",
                edge_color=PALETTE["danger"] if risky_url else "rgba(210,153,34,0.5)",
            )
            add_node_edge(
                f"udom:{dom}",
                f"Host: {dom[:26]}",
                PALETTE["warn"],
                14,
                f"Domain Tujuan: {dom}",
                "mengarah ke",
                parent=uid,
            )

    # 3. Lampiran
    if "Lampiran" in focus_layers:
        att_names = ef.get("attachment_names", []) or []
        risky_att = bool(ef.get("risky_attachment") or ef.get("has_double_extension"))
        for fname in att_names[:8]:
            add_node_edge(
                f"att:{fname}",
                f"File: {fname[:24]}",
                PALETTE["danger"] if risky_att else PALETTE["teal"],
                16,
                f"Lampiran: {fname}" + (" (Format berisiko tinggi!)" if risky_att else ""),
                "melampirkan",
                edge_color=PALETTE["danger"] if risky_att else "rgba(57,197,207,0.5)",
            )

    # 4. Data Penting BEC (NER)
    if "Data Penting" in focus_layers:
        for etype in ("ORG", "MONEY", "BANK_ACCOUNT", "INVOICE_ID"):
            for val in (ents.get(etype) or [])[:3]:
                nice_type = ENTITY_LABELS_ID.get(etype, etype).split("/")[0].strip()
                add_node_edge(
                    f"ent:{etype}:{val}",
                    f"{nice_type}: {str(val)[:20]}",
                    "#A371F7",
                    14,
                    f"{ENTITY_LABELS_ID.get(etype, etype)}: {val}",
                    "menyebut data",
                )

    # 5. Kampanye Serangan Serupa
    if "Kampanye" in focus_layers and cm:
        cname = cm.get("campaign_name", "Kampanye Terdeteksi")
        sim = cm.get("similarity", 0.0)
        add_node_edge(
            f"camp:{cname}",
            f"Kampanye: {cname[:24]}",
            PALETTE["danger"],
            22,
            f"{cname} (Kemiripan: {sim:.0%})",
            f"mirip {sim:.0%}",
            edge_color=PALETTE["danger"],
        )

    return net.generate_html(), counts


# --- Formulir Input Bersih ---
render_section_intro(
    "Formulir Pemeriksaan Email",
    "Masukkan teks email yang ingin diperiksa. Kolom subjek dan pengirim bersifat opsional namun membantu akurasi pemeriksaan identitas",
)

with st.form("email_analyzer_form", clear_on_submit=False):
    email_text = st.text_area(
        "Isi Lengkap Email *",
        height=205,
        placeholder=(
            "Tempelkan isi lengkap email di sini...\n"
            "Contoh: isi pesan, tautan/link yang ada di dalam email, nama lampiran, atau instruksi transfer."
        ),
    )

    col_meta1, col_meta2 = st.columns(2, gap="medium")
    with col_meta1:
        subject_in = st.text_input(
            "Subjek / Judul Email (Opsional)",
            placeholder="Contoh: Pemberitahuan Perubahan Rekening Pembayaran",
        )
        sender_in = st.text_input(
            "Alamat Email Pengirim (Opsional)",
            placeholder="Contoh: admin@perusahaan-pengirim.com",
        )
    with col_meta2:
        reply_to_in = st.text_input(
            "Alamat Email Balasan / Reply-To (Opsional)",
            placeholder="Kosongkan jika sama dengan pengirim atau tidak tersedia",
        )
        model_label = st.selectbox(
            "Mesin AI Pemeriksa",
            list(MODEL_OPTIONS.keys()),
            index=0,
        )

    c_btn1, c_btn2 = st.columns([3, 1], gap="small")
    submitted = c_btn1.form_submit_button("Periksa Keamanan Email Sekarang", type="primary", width="stretch")
    cleared = c_btn2.form_submit_button("Bersihkan Hasil", width="stretch")

if cleared:
    st.session_state.pop("last_analysis", None)
    st.rerun()

if submitted:
    if not email_text.strip():
        st.error("Isi email belum dimasukkan. Harap tempelkan teks email yang ingin Anda periksa.")
    else:
        model_choice = MODEL_OPTIONS[model_label]
        with st.spinner("Sedang memeriksa isi teks, tautan, lampiran, entitas penting, dan pola kampanye..."):
            res = analyze_email(
                text=email_text,
                model_name=model_choice,
                subject=subject_in,
                sender=sender_in,
                reply_to=reply_to_in,
            )
            extracted_urls = extract_urls_from_text(email_text)
            st.session_state["last_analysis"] = {
                "res": res,
                "urls": extracted_urls,
                "raw_text": email_text,
                "subject": subject_in,
                "sender": sender_in,
                "reply_to": reply_to_in,
            }

# --- Tampilan Hasil Lengkap & Presisi ---
if "last_analysis" in st.session_state:
    bundle = st.session_state["last_analysis"]
    res = bundle["res"]
    extracted_urls = bundle["urls"]
    ef = res.get("extracted_features", {})
    ents = res.get("entities", {})
    rb = res["risk_breakdown"]

    action = res["action"]
    risk = res["risk_score"]
    prob = res["probability"]

    if action == "quarantine":
        verdict_color = PALETTE["danger"]
        verdict_title = "BERBAHAYA — Email Ini Sangat Berisiko & Harus Diblokir (Karantina)"
        verdict_advice = (
            "Langkah yang disarankan: JANGAN klik tautan apa pun, JANGAN membuka lampiran, dan JANGAN melakukan pembayaran atau "
            "memberikan data login. Segera laporkan ke tim keamanan IT atau konfirmasi lewat jalur resmi."
        )
        status_tag = "BERBAHAYA (KARANTINA)"
    elif action == "flag":
        verdict_color = PALETTE["warn"]
        verdict_title = "MENCURIGAKAN — Perlu Diperiksa Lebih Lanjut Sebelum Dipercaya (Flag)"
        verdict_advice = (
            "Langkah yang disarankan: Terdapat beberapa tanda tidak wajar pada email ini. Pastikan keaslian pengirim secara langsung "
            "sebelum membalas atau menindaklanjuti isi pesan."
        )
        status_tag = "PERLU DICEK (FLAG)"
    else:
        verdict_color = PALETTE["safe"]
        verdict_title = "AMAN — Tidak Ditemukan Indikasi Penipuan Berbahaya (Allow)"
        verdict_advice = (
            "Langkah yang disarankan: Email ini tampak seperti komunikasi wajar. Tetap lakukan verifikasi ganda apabila ada permintaan "
            "perubahan rekening atau data sensitif."
        )
        status_tag = "AMAN (DIIZINKAN)"

    label_short = "PENIPUAN" if res["predicted_label"] == 1 else "AMAN"

    st.markdown(
        f"""
        <div class="ms-verdict-box" style="border-left-color: {verdict_color};">
            <div class="ms-verdict-title" style="color: {verdict_color};">{verdict_title}</div>
            <div class="ms-verdict-body">{verdict_advice}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    total_ents = sum(len(v) for v in ents.values())
    render_stat_strip(
        [
            {"label": "Kesimpulan Model", "value": label_short, "note": f"Keputusan: {status_tag}", "accent": verdict_color},
            {"label": "Skor Bahaya (0 - 100)", "value": f"{risk:.1f} / 100", "note": "0 = aman, 100 = sangat berbahaya", "accent": verdict_color},
            {"label": "Keyakinan Model", "value": f"{prob:.1%}", "note": f"Model {res['model_name'].upper()} (v{res['model_version']})", "accent": PALETTE["accent"]},
            {"label": "Tautan & Data Penting", "value": f"{len(extracted_urls)} Link • {total_ents} Data", "note": f"Waktu proses: {res['latency_ms']:.1f} ms", "accent": PALETTE["teal"]},
        ]
    )

    plain_findings: list[str] = []
    for sig_key, sig_desc in SIGNAL_EXPLAINER_ID.items():
        if ef.get(sig_key) is True:
            plain_findings.append(sig_desc)
    if res.get("campaign_match"):
        cm = res["campaign_match"]
        plain_findings.append(
            f"Pola kalimat email ini cocok ({cm['similarity']:.0%}) dengan kampanye serangan aktif '{cm['campaign_name']}'."
        )

    if plain_findings:
        render_section_intro(
            "Ringkasan Temuan Utama (Bahasa Sehari-hari)",
            "Poin-poin berikut menjelaskan alasan utama mengapa sistem memberikan penilaian di atas:",
        )
        for idx, reason in enumerate(plain_findings, start=1):
            st.markdown(f"**{idx}.** {reason}")
    else:
        st.info("Tidak ditemukan tanda mencurigakan pada identitas pengirim, tautan, lampiran, maupun gaya bahasa email ini.")

    st.markdown("---")
    tab_risk, tab_graph, tab_shap, tab_url_ner, tab_tech = st.tabs(
        [
            "1. Skor Risiko",
            "2. Peta Jaringan",
            "3. Faktor Penentu (SHAP)",
            "4. Tautan & Data Penting",
            "5. Audit Teknis",
        ]
    )

    # --- TAB 1: Rincian Skor Risiko & Radar 5 Dimensi ---
    with tab_risk:
        st.caption(
            "Skor total 0–100 dihitung dari 5 aspek keamanan: penilaian teks (maks 55), keamanan tautan (maks 15), "
            "identitas & nada mendesak (maks 15), lampiran (maks 10), dan kemiripan pola serangan (maks 5)."
        )
        comp_df = pd.DataFrame(
            {
                "Aspek Pemeriksaan": [
                    "Penilaian Teks (maks 55)",
                    "Keamanan Tautan (maks 15)",
                    "Identitas & Nada Mendesak (maks 15)",
                    "Keamanan Lampiran (maks 10)",
                    "Kemiripan Kampanye (maks 5)",
                ],
                "Poin": [
                    rb["model_component"],
                    rb["url_component"],
                    rb["header_component"],
                    rb["attachment_component"],
                    rb["campaign_component"],
                ],
                "Persen Maks (%)": [
                    round(rb["model_component"] / 55.0 * 100.0, 1),
                    round(rb["url_component"] / 15.0 * 100.0, 1),
                    round(rb["header_component"] / 15.0 * 100.0, 1),
                    round(rb["attachment_component"] / 10.0 * 100.0, 1),
                    round(rb["campaign_component"] / 5.0 * 100.0, 1),
                ],
                "Dimensi Singkat": ["Teks", "Tautan URL", "Identitas/Nada", "Lampiran", "Kampanye"],
            }
        )

        g1, g2 = st.columns([0.95, 1.25], gap="large")
        with g1:
            fig_gauge = go.Figure(
                go.Indicator(
                    mode="gauge+number",
                    value=risk,
                    title={"text": "Meteran Skor Risiko (0 - 100)", "font": {"size": 14, "color": PALETTE["text"]}},
                    number={"suffix": " / 100", "font": {"size": 24, "color": PALETTE["text"]}},
                    domain={"x": [0.06, 0.94], "y": [0.06, 0.72]},
                    gauge={
                        "axis": {"range": [0, 100], "tickvals": [0, 25, 50, 75, 100], "tickfont": {"size": 11}},
                        "bar": {"color": verdict_color, "thickness": 0.28},
                        "bgcolor": "#161C26",
                        "steps": [
                            {"range": [0, 39], "color": "rgba(46, 160, 67, 0.24)"},
                            {"range": [40, 74], "color": "rgba(210, 153, 34, 0.24)"},
                            {"range": [75, 100], "color": "rgba(248, 81, 73, 0.26)"},
                        ],
                        "threshold": {"line": {"color": PALETTE["text"], "width": 2.5}, "thickness": 0.8, "value": 75},
                    },
                )
            )
            style_figure(fig_gauge, height=340, show_legend=False)
            fig_gauge.update_layout(margin=dict(l=36, r=36, t=56, b=20))
            st.plotly_chart(fig_gauge, width="stretch")

        with g2:
            fig_comp = px.bar(
                comp_df.sort_values("Poin"),
                x="Poin",
                y="Aspek Pemeriksaan",
                orientation="h",
                text="Poin",
                color_discrete_sequence=[PALETTE["accent"]],
                title="Rincian Poin Risiko dari 5 Aspek",
            )
            fig_comp.update_traces(texttemplate="%{text:.2f} poin", textposition="outside")
            fig_comp.update_layout(yaxis_title="", xaxis_title="Poin Kontribusi", xaxis_range=[0, max(12, comp_df["Poin"].max() * 1.25)])
            st.plotly_chart(style_figure(fig_comp, height=340, show_legend=False), width="stretch")

        radar_cats = comp_df["Dimensi Singkat"].tolist()
        radar_vals = comp_df["Persen Maks (%)"].tolist()
        fig_radar = go.Figure(
            go.Scatterpolar(
                r=radar_vals + [radar_vals[0]],
                theta=radar_cats + [radar_cats[0]],
                fill="toself",
                fillcolor="rgba(47, 129, 247, 0.22)" if action == "allow" else "rgba(248, 81, 73, 0.24)",
                line=dict(color=verdict_color, width=2.2),
                name="Tingkat Bahaya (%)",
            )
        )
        fig_radar.update_layout(
            polar=dict(
                bgcolor="rgba(17, 22, 30, 0.72)",
                radialaxis=dict(visible=True, range=[0, 100], ticksuffix="%", gridcolor="rgba(240,246,252,0.14)"),
            ),
            title="Peta Radar Intensitas Risiko per Aspek (0% - 100%)",
        )
        st.plotly_chart(style_figure(fig_radar, height=360, show_legend=False), width="stretch")

    # --- TAB 2: Peta Jaringan Hubungan Email (PyVis Interactive Graph) ---
    with tab_graph:
        st.caption(
            "Graf ini memetakan seluruh komponen di dalam email yang Anda periksa. "
            "Geser titik, perbesar (scroll), atau arahkan kursor ke titik mana pun untuk melihat detail relasinya."
        )
        all_layers = ["Pengirim", "Tautan & Domain", "Lampiran", "Data Penting", "Kampanye"]
        sel_layers = st.multiselect(
            "Elemen Hubungan yang Ditampilkan",
            all_layers,
            default=all_layers,
            key="email_graph_layers",
        )
        graph_html, g_counts = _build_email_relationship_graph(
            res=res,
            extracted_urls=extracted_urls,
            sender_input=bundle["sender"],
            reply_to_input=bundle["reply_to"],
            subject_input=bundle["subject"],
            focus_layers=sel_layers,
        )

        mismatch_flag = bool(ef.get("sender_reply_mismatch"))
        render_stat_strip(
            [
                {"label": "Titik dalam Graf (Simpul)", "value": f"{g_counts['simpul']}", "note": "Komponen unik email", "accent": PALETTE["accent"]},
                {"label": "Hubungan Terpetakan", "value": f"{g_counts['relasi']}", "note": "Garis relasi antar komponen", "accent": PALETTE["teal"]},
                {
                    "label": "Konsistensi Pengirim vs Balasan",
                    "value": "TIDAK COCOK" if mismatch_flag else "KONSISTEN",
                    "note": "Domain Reply-To berbeda dari Pengirim" if mismatch_flag else "Tidak ada perbedaan domain balasan",
                    "accent": PALETTE["danger"] if mismatch_flag else PALETTE["safe"],
                },
            ]
        )

        if g_counts["simpul"] <= 1:
            st.info("Email ini belum memiliki metadata pengirim, tautan, lampiran, atau entitas yang cukup untuk membentuk cabang jaringan.")
        else:
            components.html(graph_html, height=520, scrolling=False)
            st.markdown(
                """
                <div style="font-size:0.80rem; color:#9BA6B2; margin-top:6px;">
                    <b>Keterangan Warna Titik:</b> &nbsp;
                    <span style="color:#F85149;">&#9679;</span> Bahaya / Risiko Tinggi &nbsp;|&nbsp;
                    <span style="color:#D29922;">&#9679;</span> Tautan / Domain Waspada &nbsp;|&nbsp;
                    <span style="color:#2F81F7;">&#9679;</span> Alamat Pengirim &nbsp;|&nbsp;
                    <span style="color:#39C5CF;">&#9679;</span> Lampiran / Domain Normal &nbsp;|&nbsp;
                    <span style="color:#A371F7;">&#9679;</span> Data Penting (Org/Uang/Rekening)
                </div>
                """,
                unsafe_allow_html=True,
            )

    # --- TAB 3: Kata & Ciri Penentu (SHAP — Tampilkan Semua Langsung Tanpa Filter) ---
    with tab_shap:
        st.caption(
            "Menampilkan seluruh faktor teratas yang paling memengaruhi keputusan model."
            "Batang MERAH mendorong penilaian ke arah PENIPUAN, sedangkan batang HIJAU mendorong ke arah AMAN."
        )
        exp = res.get("explanation", [])
        if exp:
            exp_df = pd.DataFrame(exp)
            exp_df["Faktor yang Terbaca"] = exp_df["feature"].map(humanize_feature)
            exp_df["Pengaruh"] = exp_df["direction"].map({"phishing": "Mengarah ke Penipuan", "legitimate": "Mengarah ke Aman"})

            fig_shap = px.bar(
                exp_df.sort_values("shap_value"),
                x="shap_value",
                y="Faktor yang Terbaca",
                color="Pengaruh",
                orientation="h",
                color_discrete_map={"Mengarah ke Penipuan": PALETTE["danger"], "Mengarah ke Aman": PALETTE["safe"]},
                title="Seluruh Kata & Ciri Paling Berpengaruh (Atribusi SHAP)",
            )
            fig_shap.add_vline(x=0, line_color="#9BA6B2", line_width=1)
            fig_shap.update_layout(yaxis_title="", xaxis_title="Kekuatan Pengaruh (SHAP)")
            st.plotly_chart(style_figure(fig_shap, height=max(360, 42 * len(exp_df)), legend_pos="top"), width="stretch")

            tbl_shap = exp_df[["Faktor yang Terbaca", "feature", "shap_value", "Pengaruh"]].rename(
                columns={"feature": "Token Asli", "shap_value": "Bobot Pengaruh"}
            )
            st.dataframe(tbl_shap, width="stretch", hide_index=True)
        else:
            st.info("Penjelasan SHAP tidak tersedia untuk model atau input ini.")

    # --- TAB 4: Tautan, Lampiran & Data Penting (NER) ---
    with tab_url_ner:
        st.markdown("**1. Pemeriksaan Tautan (URL) & Lampiran**")
        if extracted_urls:
            url_df = pd.DataFrame(extracted_urls)
            url_tbl = pd.DataFrame(
                {
                    "Domain Tujuan": url_df["domain"],
                    "Panjang": url_df["url_length"],
                    "Subdomain": url_df["num_subdomains"],
                    "Pakai IP?": url_df["is_ip_based"].map({True: "YA (Bahaya)", False: "Tidak"}),
                    "Shortlink?": url_df["is_shortened"].map({True: "YA (Waspada)", False: "Tidak"}),
                    "TLD Berisiko?": url_df["has_suspicious_tld"].map({True: "YA (Waspada)", False: "Tidak"}),
                    "Alamat Lengkap (URL)": url_df["url"],
                }
            )
            st.dataframe(url_tbl, width="stretch", hide_index=True)
        else:
            st.info("Tidak ada tautan (URL) yang ditemukan di dalam isi email.")

        att_names = ef.get("attachment_names", []) or []
        if att_names:
            st.markdown("**Lampiran Terdeteksi:** " + ", ".join(f"`{a}`" for a in att_names))
        else:
            st.caption("Tidak ada nama file lampiran yang terdeteksi di dalam teks email.")

        st.markdown("---")
        st.markdown("**2. Data Penting yang Diekstrak dari Isi Email (NER)**")
        non_empty = {k: v for k, v in ents.items() if v}
        if non_empty:
            ent_counts_df = pd.DataFrame(
                [{"Jenis Data": ENTITY_LABELS_ID.get(k, k), "Jumlah": len(v)} for k, v in non_empty.items()]
            ).sort_values("Jumlah")
            n_left, n_right = st.columns([1.0, 1.15], gap="large")
            with n_left:
                fig_ner = px.bar(
                    ent_counts_df,
                    x="Jumlah",
                    y="Jenis Data",
                    orientation="h",
                    text="Jumlah",
                    color_discrete_sequence=[PALETTE["teal"]],
                    title="Ringkasan Jumlah Data Penting Ditemukan",
                )
                fig_ner.update_traces(textposition="outside")
                fig_ner.update_layout(yaxis_title="", xaxis_title="Jumlah Temuan", xaxis_range=[0, ent_counts_df["Jumlah"].max() * 1.3])
                st.plotly_chart(style_figure(fig_ner, height=320, show_legend=False), width="stretch")
            with n_right:
                for etype, values in non_empty.items():
                    st.markdown(f"**{ENTITY_LABELS_ID.get(etype, etype)}:**")
                    st.write(" • ".join(f"`{v}`" for v in values))
        else:
            st.info("Tidak ada entitas organisasi, nominal uang, nomor rekening, atau invoice yang terdeteksi.")

    # --- TAB 5: Audit Teknis & Ekspor Laporan ---
    with tab_tech:
        st.caption("Detail metrik struktural teks, daftar indikator sinyal, dan tombol unduh laporan lengkap dalam format JSON.")
        t1, t2 = st.columns([0.95, 1.25], gap="large")
        with t1:
            numeric_summary = pd.DataFrame(
                [
                    {"Metrik Email": "Panjang Karakter", "Nilai": f"{int(ef.get('text_length', 0)):,} karakter"},
                    {"Metrik Email": "Jumlah Kata", "Nilai": f"{int(ef.get('word_count', 0)):,} kata"},
                    {"Metrik Email": "Jumlah Tanda Seru (!)", "Nilai": f"{int(ef.get('num_exclamation', 0)):,}"},
                    {"Metrik Email": "Proporsi Huruf Kapital", "Nilai": f"{ef.get('uppercase_ratio', 0.0):.1%}"},
                    {"Metrik Email": "Jumlah Tautan Unik", "Nilai": f"{int(ef.get('num_urls', 0)):,}"},
                    {"Metrik Email": "Jumlah Lampiran", "Nilai": f"{int(ef.get('num_attachments', 0)):,}"},
                ]
            )
            st.dataframe(numeric_summary, width="stretch", hide_index=True)

            report_payload = json.dumps(
                {
                    "summary": {
                        "action": action,
                        "risk_score": risk,
                        "probability": prob,
                        "model_name": res["model_name"],
                        "reasons": plain_findings,
                    },
                    "details": res,
                    "parsed_urls": extracted_urls,
                },
                indent=2,
                ensure_ascii=False,
            )
            st.download_button(
                label="Unduh Laporan Hasil Analisis (.json)",
                data=report_payload,
                file_name="laporan_analisis_mailsentinel.json",
                mime="application/json",
                width="stretch",
            )

        with t2:
            bool_flags = {k: v for k, v in ef.items() if isinstance(v, bool)}
            if bool_flags:
                flag_df = pd.DataFrame(
                    [
                        {
                            "Indikator Pemeriksaan": humanize_feature(k),
                            "Status": "TERDETEKSI" if v else "Tidak",
                            "Kode Fitur": k,
                        }
                        for k, v in bool_flags.items()
                    ]
                )
                st.dataframe(flag_df, width="stretch", hide_index=True)

        with st.expander("Lihat Respons JSON Lengkap"):
            st.json(res)
