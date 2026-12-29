"""Sistem desain Anti-AI-Slop, loader cache cepat, kamus fitur ramah pengguna, dan utilitas grafik."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any
from urllib.parse import quote_plus

import httpx
import pandas as pd
import plotly.graph_objects as go
import pyarrow.parquet as pq
import streamlit as st

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(_DASH_DIR_CHECK := str(ROOT_DIR)) not in sys.path:
    sys.path.insert(0, _DASH_DIR_CHECK)

import src.config as app_config
from backend.app.database.session import get_db_engine, get_session_factory, is_db_available, reset_db_engine
from src.config import API_BASE_URL, EVALUATION_DIR, METADATA_DIR, PROCESSED_DATA_DIR
from src.data.db import EmailFeatureRecord, EmailRecord, PredictionRecord, UrlRecord, init_db

# Palet warna kohesif: Matte Obsidian + Precision Steel Blue + Semantic Risk
PALETTE = {
    "bg": "#0B0F14",
    "surface": "#11161E",
    "surface_alt": "#161C26",
    "border": "rgba(240, 246, 252, 0.09)",
    "text": "#F0F6FC",
    "text_secondary": "#9BA6B2",
    "text_muted": "#6E7681",
    "accent": "#2F81F7",
    "teal": "#39C5CF",
    "safe": "#2EA043",
    "warn": "#D29922",
    "danger": "#F85149",
}

SHIELD_SVG = (
    '<svg xmlns="http://www.w3.org/2000/svg" width="20" height="20" viewBox="0 0 24 24" '
    'fill="none" stroke="#2F81F7" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" '
    'style="vertical-align: middle; margin-right: 8px; flex-shrink: 0;">'
    '<path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z"/>'
    '<path d="m9 12 2 2 4-4"/></svg>'
)

# Terjemahan nama fitur teknis ke bahasa Indonesia yang mudah dipahami orang awam
FEATURE_LABELS_ID: dict[str, str] = {
    "text_length": "Panjang Karakter Email",
    "word_count": "Jumlah Kata dalam Email",
    "num_urls": "Jumlah Tautan (URL)",
    "unique_url_domains": "Jumlah Domain Tautan Unik",
    "max_url_length": "Panjang Tautan Terpanjang",
    "max_subdomains": "Tingkat Subdomain Tautan",
    "has_ip_url": "Tautan Memakai Angka IP Langsung",
    "has_shortened_url": "Tautan Dipendekkan (Shortlink)",
    "has_at_in_url": "Simbol '@' Tersembunyi di Tautan",
    "has_suspicious_tld": "Akhiran Domain Berisiko (.xyz/.tk/dll)",
    "max_domain_hyphens": "Banyak Tanda Hubung (-) di Domain",
    "num_exclamation": "Jumlah Tanda Seru (!)",
    "num_question": "Jumlah Tanda Tanya (?)",
    "uppercase_ratio": "Proporsi Huruf Kapital",
    "digit_ratio": "Proporsi Angka dalam Teks",
    "has_urgent_words": "Kata-Kata Mendesak / Panik",
    "urgent_word_count": "Frekuensi Kata Mendesak",
    "has_bec_keywords": "Topik Keuangan / Transfer / Tagihan",
    "bec_keyword_count": "Frekuensi Istilah Keuangan",
    "has_html_tags": "Kode HTML Tersemat di Email",
    "sender_reply_mismatch": "Pengirim & Alamat Balasan Berbeda",
    "has_auth_fail": "Autentikasi Email Gagal (SPF/DKIM)",
    "has_auth_pass": "Autentikasi Email Terverifikasi",
    "has_exec_impersonation": "Menyebut Jabatan Pimpinan / Eksekutif",
    "has_subject_re_fwd": "Subjek Memakai Awalan Re:/Fwd:",
    "num_attachments": "Jumlah Lampiran Terdeteksi",
    "risky_attachment": "Ekstensi Lampiran Berbahaya",
    "has_double_extension": "Nama File Berakhir Ganda (.pdf.exe)",
}

SIGNAL_EXPLAINER_ID: dict[str, str] = {
    "sender_reply_mismatch": "Alamat pengirim dan alamat tujuan balasan tidak sama — sering dipakai penipu untuk menyamar.",
    "has_auth_fail": "Verifikasi keaslian pengirim (SPF/DKIM/DMARC) gagal atau tidak cocok.",
    "has_ip_url": "Tautan mengarah ke angka alamat IP langsung, bukan nama situs resmi perusahaan.",
    "has_shortened_url": "Memakai pemendek tautan (seperti bit.ly/tinyurl) untuk menyembunyikan tujuan asli.",
    "has_at_in_url": "Memakai karakter '@' di dalam link untuk mengecoh alamat tujuan sebenarnya.",
    "has_suspicious_tld": "Domain tautan memakai akhiran yang sering disalahgunakan untuk penipuan.",
    "has_urgent_words": "Bahasa sengaja dibuat mendesak atau mengancam agar penerima panik dan terburu-buru.",
    "has_bec_keywords": "Berisi permintaan transfer dana, perubahan rekening bank, atau pembayaran tagihan.",
    "has_exec_impersonation": "Mengatasnamakan pimpinan (Direktur/CEO/Manajer/Keuangan) untuk menekan penerima.",
    "risky_attachment": "Lampiran memiliki format berisiko yang dapat menjalankan program berbahaya.",
    "has_double_extension": "Nama lampiran menyamar dengan dua ekstensi sekaligus (contoh: faktur.pdf.exe).",
}

ENTITY_LABELS_ID: dict[str, str] = {
    "ORG": "Nama Organisasi / Perusahaan",
    "PERSON": "Nama Orang / Tokoh",
    "MONEY": "Nominal Uang / Nilai Transaksi",
    "DATE": "Tanggal yang Disebutkan",
    "BANK_ACCOUNT": "Nomor Rekening / IBAN",
    "INVOICE_ID": "Nomor Invoice / Referensi",
    "DUE_DATE": "Batas Waktu / Jatuh Tempo",
}


def humanize_feature(name: str) -> str:
    """Ubah nama fitur atau token menjadi label Bahasa Indonesia yang mudah dimengerti."""
    if name in FEATURE_LABELS_ID:
        return FEATURE_LABELS_ID[name]
    if name == "url":
        return "Kata kunci: Tautan <url>"
    if name == "email":
        return "Kata kunci: Alamat <email>"
    if name in {"num", "num num"}:
        return "Pola angka / nominal"
    return f"Kata dalam teks: '{name}'"


def style_figure(
    fig: go.Figure,
    height: int = 370,
    legend_pos: str = "top",
    show_legend: bool = True,
) -> go.Figure:
    """Terapkan tata letak Plotly yang bersih, konsisten, dan bebas tumpang tindih."""
    if legend_pos == "bottom":
        legend_cfg = dict(
            orientation="h",
            yanchor="top",
            y=-0.16,
            xanchor="center",
            x=0.5,
            bgcolor="rgba(0, 0, 0, 0)",
            font=dict(size=11, color=PALETTE["text_secondary"]),
        )
        margin_cfg = dict(l=44, r=24, t=56, b=66)
    else:
        legend_cfg = dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1.0,
            bgcolor="rgba(0, 0, 0, 0)",
            font=dict(size=11, color=PALETTE["text_secondary"]),
        )
        margin_cfg = dict(l=48, r=28, t=72, b=46)

    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0, 0, 0, 0)",
        plot_bgcolor="rgba(17, 22, 30, 0.72)",
        font=dict(color=PALETTE["text"], family="'IBM Plex Sans', sans-serif", size=12),
        title=dict(
            x=0.01,
            xanchor="left",
            y=0.96,
            yanchor="top",
            font=dict(color=PALETTE["text"], size=14, family="'IBM Plex Sans', sans-serif"),
        ),
        height=height,
        margin=margin_cfg,
        showlegend=show_legend,
        legend=legend_cfg,
        hoverlabel=dict(bgcolor="#161C26", bordercolor=PALETTE["accent"], font_color=PALETTE["text"]),
    )
    fig.update_xaxes(
        automargin=True,
        gridcolor="rgba(240, 246, 252, 0.06)",
        zerolinecolor="rgba(240, 246, 252, 0.12)",
        tickfont=dict(color=PALETTE["text_secondary"]),
    )
    fig.update_yaxes(
        automargin=True,
        gridcolor="rgba(240, 246, 252, 0.06)",
        zerolinecolor="rgba(240, 246, 252, 0.12)",
        tickfont=dict(color=PALETTE["text_secondary"]),
    )
    return fig


def configure_page(page_title: str, page_icon: str = ":material/shield:") -> None:
    """Konfigurasi halaman Streamlit secara aman."""
    try:
        st.set_page_config(
            page_title=page_title,
            page_icon=page_icon,
            layout="wide",
            initial_sidebar_state="expanded",
        )
    except Exception:
        pass


def apply_cybersecurity_theme() -> None:
    """Terapkan desain Swiss Technical Telemetry (IBM Plex Sans + IBM Plex Mono, anti-AI-slop)."""
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500;600&family=IBM+Plex+Sans:wght@400;500;600;700&display=swap');

        html, body, [class*="css"] {
            font-family: 'IBM Plex Sans', -apple-system, BlinkMacSystemFont, sans-serif;
            color: #F0F6FC;
        }
        code, pre, .ms-mono {
            font-family: 'IBM Plex Mono', monospace !important;
        }
        .stApp {
            background-color: #0B0F14;
        }
        header[data-testid="stHeader"] {
            background: rgba(11, 15, 20, 0.85) !important;
            backdrop-filter: blur(8px);
        }
        .block-container, div[data-testid="stMainBlockContainer"] {
            padding-top: 4.85rem !important;
            padding-bottom: 3rem !important;
            padding-left: 2.2rem !important;
            padding-right: 2.2rem !important;
            max-width: 1520px;
        }
        section[data-testid="stSidebar"] {
            background-color: #0D1117;
            border-right: 1px solid rgba(240, 246, 252, 0.08);
        }
        a[data-testid="stSidebarNavLink"], a[data-testid="stSidebarNavLink"] span {
            white-space: normal !important;
            overflow: visible !important;
            text-overflow: unset !important;
            line-height: 1.35 !important;
        }

        /* Editorial Page Header */
        .ms-header {
            border-bottom: 1px solid rgba(240, 246, 252, 0.10);
            padding-top: 4px;
            padding-bottom: 16px;
            margin-bottom: 22px;
            display: flex;
            justify-content: space-between;
            align-items: flex-end;
            flex-wrap: wrap;
            gap: 16px;
        }
        .ms-kicker {
            font-family: 'IBM Plex Mono', monospace;
            font-size: 0.72rem;
            letter-spacing: 0.08em;
            text-transform: uppercase;
            color: #2F81F7;
            font-weight: 600;
            margin-bottom: 6px;
            line-height: 1.4;
            display: flex;
            align-items: center;
            flex-wrap: wrap;
            gap: 6px;
        }
        .ms-title {
            font-size: 1.72rem;
            font-weight: 600;
            letter-spacing: -0.02em;
            color: #F0F6FC;
            line-height: 1.2;
            margin: 0;
        }
        .ms-subtitle {
            font-size: 0.92rem;
            color: #9BA6B2;
            margin-top: 6px;
            max-width: 820px;
            line-height: 1.5;
        }

        /* Status Tag (bukan pill dekoratif berlebihan) */
        .ms-status-tag {
            font-family: 'IBM Plex Mono', monospace;
            font-size: 0.74rem;
            font-weight: 500;
            padding: 5px 10px;
            border-radius: 4px;
            letter-spacing: 0.03em;
            white-space: nowrap;
        }
        .tag-safe {
            background: rgba(46, 160, 67, 0.12);
            color: #56D364;
            border: 1px solid rgba(46, 160, 67, 0.35);
        }
        .tag-warn {
            background: rgba(210, 153, 34, 0.12);
            color: #E3B341;
            border: 1px solid rgba(210, 153, 34, 0.35);
        }
        .tag-danger {
            background: rgba(248, 81, 73, 0.12);
            color: #FF7B72;
            border: 1px solid rgba(248, 81, 73, 0.35);
        }
        .tag-info {
            background: rgba(47, 129, 247, 0.12);
            color: #79C0FF;
            border: 1px solid rgba(47, 129, 247, 0.35);
        }

        /* Strip Metrik Horizontal dengan Hairline Divider (Anti Card-Slop & Anti-Overflow) */
        .ms-stat-strip {
            display: grid;
            grid-template-columns: repeat(var(--ms-cols, 5), minmax(0, 1fr));
            background-color: #11161E;
            border: 1px solid rgba(240, 246, 252, 0.08);
            border-radius: 6px;
            margin-bottom: 24px;
            overflow: hidden;
        }
        @media (max-width: 1100px) {
            .ms-stat-strip {
                grid-template-columns: repeat(auto-fit, minmax(190px, 1fr));
            }
        }
        .ms-stat-cell {
            padding: 15px 18px;
            min-width: 0;
            overflow: hidden;
            border-right: 1px solid rgba(240, 246, 252, 0.07);
            border-bottom: 1px solid rgba(240, 246, 252, 0.07);
            display: flex;
            flex-direction: column;
            justify-content: space-between;
            transition: background-color 180ms ease;
        }
        .ms-stat-cell:hover {
            background-color: #161C26;
        }
        .ms-stat-label {
            font-size: 0.76rem;
            color: #9BA6B2;
            font-weight: 500;
            margin-bottom: 6px;
            line-height: 1.3;
        }
        .ms-stat-value {
            font-family: 'IBM Plex Mono', monospace;
            font-size: clamp(1.05rem, 1.45vw, 1.34rem);
            font-weight: 600;
            color: #F0F6FC;
            line-height: 1.25;
            white-space: normal;
            overflow-wrap: break-word;
            word-break: break-word;
        }
        .ms-stat-note {
            font-size: 0.75rem;
            color: #8B949E;
            margin-top: 6px;
            line-height: 1.35;
        }

        /* Section Typography */
        .ms-section-title {
            font-size: 1.12rem;
            font-weight: 600;
            color: #F0F6FC;
            margin: 22px 0 3px 0;
            letter-spacing: -0.01em;
        }
        .ms-section-desc {
            font-size: 0.86rem;
            color: #9BA6B2;
            margin: 0 0 14px 0;
            line-height: 1.45;
        }

        /* Callout / Verdict Banner */
        .ms-verdict-box {
            border-radius: 6px;
            padding: 18px 20px;
            margin: 12px 0 18px 0;
            border-left-width: 4px;
            border-left-style: solid;
            background-color: #11161E;
            border-top: 1px solid rgba(240, 246, 252, 0.08);
            border-right: 1px solid rgba(240, 246, 252, 0.08);
            border-bottom: 1px solid rgba(240, 246, 252, 0.08);
            transition: border-color 180ms ease, background-color 180ms ease;
        }
        .ms-verdict-title {
            font-size: 1.14rem;
            font-weight: 600;
            margin-bottom: 6px;
        }
        .ms-verdict-body {
            font-size: 0.90rem;
            color: #C9D1D9;
            line-height: 1.5;
        }

        /* Panel Penjelasan Halus */
        .ms-note-panel {
            background-color: #11161E;
            border: 1px solid rgba(240, 246, 252, 0.08);
            border-radius: 6px;
            padding: 16px 18px;
            height: 100%;
        }

        /* Transisi Tombol, Input, dan Tab */
        .stButton > button, .stFormSubmitButton > button {
            border-radius: 6px !important;
            font-weight: 500 !important;
            transition: border-color 160ms ease, background-color 160ms ease, transform 120ms ease !important;
        }
        .stButton > button:hover, .stFormSubmitButton > button:hover {
            transform: translateY(-1px);
        }
        button[data-baseweb="tab"] {
            font-weight: 500 !important;
            transition: color 150ms ease, border-color 150ms ease !important;
        }
        div[data-testid="stPlotlyChart"] {
            background-color: #11161E;
            border: 1px solid rgba(240, 246, 252, 0.08);
            border-radius: 6px;
            padding: 6px 8px;
            transition: border-color 180ms ease;
        }
        div[data-testid="stPlotlyChart"]:hover {
            border-color: rgba(47, 129, 247, 0.32);
        }

        @media (prefers-reduced-motion: reduce) {
            *, *::before, *::after {
                transition: none !important;
                transform: none !important;
            }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_page_header(
    kicker: str,
    title: str,
    subtitle: str,
    status_text: str = "SISTEM SIAP",
    status_kind: str = "safe",
) -> None:
    """Render header editorial yang bersih dengan identitas konteks yang jelas."""
    tag_cls = {
        "safe": "tag-safe",
        "warn": "tag-warn",
        "danger": "tag-danger",
        "info": "tag-info",
    }.get(status_kind, "tag-info")
    st.markdown(
        f"""
        <div class="ms-header">
            <div>
                <div class="ms-kicker">{SHIELD_SVG}<span>{kicker}</span></div>
                <h1 class="ms-title">{title}</h1>
                <div class="ms-subtitle">{subtitle}</div>
            </div>
            <div>
                <span class="ms-status-tag {tag_cls}">{status_text}</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_section_intro(title: str, description: str) -> None:
    """Render judul bagian dan penjelasan singkat bahasa awam."""
    st.markdown(
        f'<div class="ms-section-title">{title}</div>'
        f'<div class="ms-section-desc">{description}</div>',
        unsafe_allow_html=True,
    )


def render_stat_strip(items: list[dict[str, str]]) -> None:
    """Render strip metrik dengan pembatas halus dalam 1 baris penuh yang seimbang."""
    cells: list[str] = []

    for item in items:
        dot_color = item.get("accent", PALETTE["accent"])

        note_html = ""
        if item.get("note"):
            note_html = f'<div class="ms-stat-note">{item["note"]}</div>'

        cells.append(
            f'<div class="ms-stat-cell">'
            f'<div class="ms-stat-label"><span style="color:{dot_color};margin-right:6px;">&#9632;</span>{item["label"]}</div>'
            f'<div class="ms-stat-value">{item["value"]}</div>'
            f'{note_html}'
            f"</div>"
        )

    col_count = max(1, min(len(items), 6))

    st.markdown(
        f'<div class="ms-stat-strip" style="--ms-cols:{col_count};">{"".join(cells)}</div>',
        unsafe_allow_html=True,
    )
    
@st.cache_data(ttl=15)
def _cached_db_available() -> bool:
    return is_db_available()


@st.cache_data(ttl=15)
def fetch_api_or_none(path: str, timeout: float = 0.4) -> dict[str, Any] | None:
    try:
        resp = httpx.get(f"{API_BASE_URL}{path}", timeout=timeout)
        if resp.status_code == 200:
            return resp.json()
    except Exception:
        return None
    return None


def clear_realtime_caches() -> None:
    """Bersihkan cache telemetri Streamlit agar data PostgreSQL terbaru langsung muncul."""
    for fn in (
        _cached_db_available,
        fetch_api_or_none,
        load_realtime_entries,
        load_realtime_urls,
        load_overview_data,
        load_high_risk_samples,
        load_features_summary_data,
        load_urls_data,
    ):
        try:
            fn.clear()
        except Exception:
            pass


def connect_and_setup_postgres(
    host: str,
    port: int,
    dbname: str,
    user: str,
    password: str,
    sync_limit: int | None = 5000,
) -> dict[str, Any]:
    """Buat DB jika belum ada, buat 6 tabel, simpan ke .env, dan aktifkan koneksi live di Streamlit."""
    from src.data.etl_pipeline import ensure_postgres_database, sync_historical_dataset_to_postgres

    created = ensure_postgres_database(
        host=host,
        port=int(port),
        user=user,
        password=password,
        dbname=dbname,
    )
    db_url = f"postgresql+psycopg2://{quote_plus(user)}:{quote_plus(password)}@{host}:{int(port)}/{dbname}"
    engine = reset_db_engine(db_url)
    init_db(engine)

    # Perbarui variabel lingkungan & modul config saat runtime
    os.environ["POSTGRES_HOST"] = str(host)
    os.environ["POSTGRES_PORT"] = str(int(port))
    os.environ["POSTGRES_DB"] = str(dbname)
    os.environ["POSTGRES_USER"] = str(user)
    os.environ["POSTGRES_PASSWORD"] = str(password)
    os.environ["DATABASE_URL"] = db_url
    app_config.POSTGRES_HOST = str(host)
    app_config.POSTGRES_PORT = int(port)
    app_config.POSTGRES_DB = str(dbname)
    app_config.POSTGRES_USER = str(user)
    app_config.POSTGRES_PASSWORD = str(password)
    app_config.DATABASE_URL = db_url

    # Tulis atau perbarui .env di root proyek (sudah masuk .gitignore)
    env_path = ROOT_DIR / ".env"
    example_path = ROOT_DIR / ".env.example"
    base_lines = (
        example_path.read_text(encoding="utf-8").splitlines()
        if example_path.exists()
        else []
    )
    updates = {
        "POSTGRES_HOST": str(host),
        "POSTGRES_PORT": str(int(port)),
        "POSTGRES_DB": str(dbname),
        "POSTGRES_USER": str(user),
        "POSTGRES_PASSWORD": str(password),
        "DATABASE_URL": db_url,
    }
    seen_keys: set[str] = set()
    out_lines: list[str] = []
    for line in base_lines:
        stripped = line.strip()
        if stripped and not stripped.startswith("#") and "=" in line:
            k = line.split("=", 1)[0].strip()
            if k in updates:
                out_lines.append(f"{k}={updates[k]}")
                seen_keys.add(k)
                continue
        out_lines.append(line)
    for k, v in updates.items():
        if k not in seen_keys:
            out_lines.append(f"{k}={v}")
    env_path.write_text("\n".join(out_lines) + "\n", encoding="utf-8")

    sync_summary: dict[str, Any] = {}
    if sync_limit is not None and sync_limit > 0:
        sync_summary = sync_historical_dataset_to_postgres(limit=sync_limit, engine=engine)

    clear_realtime_caches()
    return {"database_created": created, "database": dbname, "sync": sync_summary}


def analyze_email(
    text: str,
    model_name: str = "xgboost",
    subject: str | None = None,
    sender: str | None = None,
    reply_to: str | None = None,
    persist: bool = True,
    source: str = "realtime_check",
) -> dict[str, Any]:
    """Jalankan pipeline ETL & prediksi: API /predict atau lokal, lalu simpan ke PostgreSQL jika tersedia."""
    payload = {
        "text": text,
        "model_name": model_name,
        "subject": subject or None,
        "sender": sender or None,
        "reply_to": reply_to or None,
        "include_explanation": True,
        "include_entities": True,
        "persist": persist,
        "source": source,
    }
    result: dict[str, Any] | None = None
    try:
        resp = httpx.post(f"{API_BASE_URL}/predict", json=payload, timeout=15.0)
        if resp.status_code == 200:
            result = resp.json()
    except Exception:
        result = None

    if result is None:
        from backend.app.schemas.api_schemas import PredictRequest
        from backend.app.services.prediction_service import get_prediction_service

        service = get_prediction_service()
        req = PredictRequest(**payload)
        db = None
        if persist and is_db_available():
            eng = get_db_engine()
            init_db(eng)
            db = get_session_factory(eng)()
        try:
            result = service.predict_one(req, db=db).model_dump()
        finally:
            if db is not None:
                db.close()

    if persist and result.get("persisted"):
        clear_realtime_caches()
    return result


@st.cache_data(ttl=15)
def load_realtime_entries(limit: int = 1000) -> pd.DataFrame:
    """Ambil data email terbaru hasil cek real-time dari PostgreSQL (terpisah dari dataset historis)."""
    if not _cached_db_available():
        return pd.DataFrame()
    eng = get_db_engine()
    init_db(eng)
    factory = get_session_factory(eng)
    with factory() as session:
        rows = (
            session.query(
                EmailRecord.email_id,
                EmailRecord.created_at,
                EmailRecord.source,
                EmailRecord.label,
                EmailRecord.subject,
                EmailRecord.sender,
                EmailRecord.sender_domain,
                EmailRecord.reply_to,
                EmailRecord.is_short,
                EmailRecord.raw_text,
                PredictionRecord.probability,
                PredictionRecord.risk_score,
                PredictionRecord.action,
                PredictionRecord.model_name,
                PredictionRecord.latency_ms,
                PredictionRecord.explanation,
                EmailFeatureRecord.word_count,
                EmailFeatureRecord.num_urls,
                EmailFeatureRecord.features_json,
            )
            .outerjoin(PredictionRecord, EmailRecord.email_id == PredictionRecord.email_id)
            .outerjoin(EmailFeatureRecord, EmailRecord.email_id == EmailFeatureRecord.email_id)
            .filter(EmailRecord.source != "dataset.csv")
            .order_by(EmailRecord.created_at.desc(), EmailRecord.email_id.desc(), PredictionRecord.prediction_id.desc())
            .limit(max(limit * 4, 5000))
            .all()
        )
    if not rows:
        return pd.DataFrame()
    rt_df = pd.DataFrame(
        rows,
        columns=[
            "email_id",
            "created_at",
            "source",
            "label",
            "subject",
            "sender",
            "sender_domain",
            "reply_to",
            "is_short",
            "raw_text",
            "probability",
            "risk_score",
            "action",
            "model_name",
            "latency_ms",
            "explanation",
            "word_count",
            "num_urls",
            "features_json",
        ],
    )
    rt_df = rt_df.drop_duplicates(subset=["email_id"], keep="first").head(limit).reset_index(drop=True)
    rt_df["is_realtime"] = True
    rt_df["preview"] = rt_df["raw_text"].fillna("").astype(str).str.replace(r"\s+", " ", regex=True).str.slice(0, 140)
    return rt_df


@st.cache_data(ttl=15)
def load_realtime_urls(limit: int = 2000) -> pd.DataFrame:
    """Ambil daftar URL yang terekstrak khusus dari data real-time baru masuk di PostgreSQL."""
    if not _cached_db_available():
        return pd.DataFrame()
    eng = get_db_engine()
    factory = get_session_factory(eng)
    with factory() as session:
        rows = (
            session.query(
                UrlRecord.email_id,
                UrlRecord.url,
                UrlRecord.domain,
                UrlRecord.url_length,
                UrlRecord.num_subdomains,
                UrlRecord.is_ip_based,
                UrlRecord.is_shortened,
                EmailRecord.label,
            )
            .join(EmailRecord, UrlRecord.email_id == EmailRecord.email_id)
            .filter(EmailRecord.source != "dataset.csv")
            .order_by(UrlRecord.url_id.desc())
            .limit(limit)
            .all()
        )
    if not rows:
        return pd.DataFrame()
    return pd.DataFrame(
        rows,
        columns=["email_id", "url", "domain", "url_length", "num_subdomains", "is_ip_based", "is_shortened", "label"],
    )


@st.cache_data(ttl=30)
def load_overview_data() -> pd.DataFrame:
    """Muat data historis + data real-time terbaru dari PostgreSQL dengan penanda is_realtime."""
    base_df = pd.DataFrame()
    cols = ["label", "is_short", "sender_domain", "subject", "sender", "split", "probability", "risk_score", "action", "text_hash"]
    parquet_path = PROCESSED_DATA_DIR / "emails_scored.parquet"
    if parquet_path.exists():
        base_df = pd.read_parquet(parquet_path, columns=cols)
        base_df["source"] = "dataset.csv"
        base_df["is_realtime"] = False
        base_df["created_at"] = pd.NaT
    else:
        clean_parquet = PROCESSED_DATA_DIR / "emails_clean.parquet"
        if clean_parquet.exists():
            base_df = pd.read_parquet(clean_parquet, columns=["label", "is_short", "sender_domain", "subject", "sender", "split", "text_hash"])
            base_df["source"] = "dataset.csv"
            base_df["is_realtime"] = False
            base_df["created_at"] = pd.NaT

    if _cached_db_available():
        eng = get_db_engine()
        init_db(eng)
        factory = get_session_factory(eng)
        with factory() as session:
            rt_rows = (
                session.query(
                    EmailRecord.email_id,
                    EmailRecord.label,
                    EmailRecord.is_short,
                    EmailRecord.sender_domain,
                    EmailRecord.subject,
                    EmailRecord.sender,
                    EmailRecord.source,
                    EmailRecord.created_at,
                    EmailRecord.text_hash,
                    PredictionRecord.risk_score,
                    PredictionRecord.action,
                    PredictionRecord.probability,
                )
                .outerjoin(PredictionRecord, EmailRecord.email_id == PredictionRecord.email_id)
                .filter(EmailRecord.source != "dataset.csv")
                .order_by(EmailRecord.created_at.desc(), EmailRecord.email_id.desc(), PredictionRecord.prediction_id.desc())
                .limit(20000)
                .all()
            )
            if rt_rows:
                rt_df = pd.DataFrame(
                    rt_rows,
                    columns=[
                        "email_id",
                        "label",
                        "is_short",
                        "sender_domain",
                        "subject",
                        "sender",
                        "source",
                        "created_at",
                        "text_hash",
                        "risk_score",
                        "action",
                        "probability",
                    ],
                ).drop_duplicates(subset=["email_id"], keep="first")
                rt_df["split"] = "realtime"
                rt_df["is_realtime"] = True

                if base_df.empty:
                    return rt_df
                # Hindari ganda jika hash yang sama sudah ada di dataset historis
                existing_hashes = set(base_df["text_hash"].dropna()) if "text_hash" in base_df.columns else set()
                new_only = rt_df[~rt_df["text_hash"].isin(existing_hashes)].copy()
                if not new_only.empty:
                    # Gabungkan data real-time terbaru di baris paling atas
                    return pd.concat([new_only, base_df], ignore_index=True, sort=False)

    return base_df


@st.cache_data(ttl=30)
def load_high_risk_samples(limit: int = 20) -> pd.DataFrame:
    """Ambil contoh email berisiko tertinggi (gabungan real-time PostgreSQL + historis)."""
    frames: list[pd.DataFrame] = []
    rt_df = load_realtime_entries(limit=limit)
    if not rt_df.empty:
        rt_sub = rt_df[["subject", "sender", "sender_domain", "label", "probability", "risk_score", "action", "preview", "is_realtime", "created_at"]].copy()
        frames.append(rt_sub)

    parquet_path = PROCESSED_DATA_DIR / "emails_scored.parquet"
    if parquet_path.exists():
        meta_df = pd.read_parquet(
            parquet_path,
            columns=["subject", "sender", "sender_domain", "label", "probability", "risk_score", "action"],
        )
        top_idx = meta_df.sort_values("risk_score", ascending=False).head(limit).index.to_numpy()
        table = pq.read_table(parquet_path, columns=["raw_text"]).take(top_idx)
        raw_series = table.to_pandas()["raw_text"].fillna("").astype(str)
        high = meta_df.iloc[top_idx].copy().reset_index(drop=True)
        high["preview"] = raw_series.str.replace(r"\s+", " ", regex=True).str.slice(0, 120).values
        high["is_realtime"] = False
        high["created_at"] = pd.NaT
        frames.append(high)

    if not frames:
        return pd.DataFrame()
    combined = pd.concat(frames, ignore_index=True, sort=False)
    return combined.sort_values(["is_realtime", "risk_score"], ascending=[False, False]).head(limit).reset_index(drop=True)


@st.cache_data(ttl=30)
def load_features_summary_data() -> pd.DataFrame:
    feat_path = PROCESSED_DATA_DIR / "email_features.parquet"
    cols = [
        "text_length",
        "word_count",
        "num_urls",
        "num_exclamation",
        "uppercase_ratio",
        "digit_ratio",
        "has_urgent_words",
        "has_bec_keywords",
        "has_html_tags",
        "has_ip_url",
        "has_shortened_url",
        "has_at_in_url",
        "has_suspicious_tld",
        "sender_reply_mismatch",
        "has_auth_fail",
        "has_exec_impersonation",
        "num_attachments",
        "risky_attachment",
        "has_double_extension",
        "split",
        "label",
    ]
    base_df = pd.read_parquet(feat_path, columns=cols) if feat_path.exists() else pd.DataFrame()

    if _cached_db_available():
        eng = get_db_engine()
        factory = get_session_factory(eng)
        with factory() as session:
            rt_feats = (
                session.query(EmailRecord.label, EmailFeatureRecord.features_json)
                .join(EmailFeatureRecord, EmailRecord.email_id == EmailFeatureRecord.email_id)
                .filter(EmailRecord.source != "dataset.csv")
                .limit(2000)
                .all()
            )
            if rt_feats:
                rows = []
                for lbl, fjson in rt_feats:
                    if not isinstance(fjson, dict):
                        continue
                    row = {c: fjson.get(c, 0) for c in cols if c not in {"split", "label"}}
                    row["split"] = "realtime"
                    row["label"] = int(lbl) if lbl is not None else 0
                    rows.append(row)
                if rows:
                    rt_fdf = pd.DataFrame(rows)
                    return pd.concat([rt_fdf, base_df], ignore_index=True) if not base_df.empty else rt_fdf

    return base_df


@st.cache_data(ttl=30)
def load_urls_data() -> pd.DataFrame:
    urls_path = PROCESSED_DATA_DIR / "urls.parquet"
    base_udf = pd.read_parquet(urls_path) if urls_path.exists() else pd.DataFrame()
    if _cached_db_available():
        eng = get_db_engine()
        factory = get_session_factory(eng)
        with factory() as session:
            rt_urls = (
                session.query(UrlRecord.url, UrlRecord.domain, UrlRecord.url_length, UrlRecord.num_subdomains, UrlRecord.is_ip_based, UrlRecord.is_shortened)
                .join(EmailRecord, UrlRecord.email_id == EmailRecord.email_id)
                .filter(EmailRecord.source != "dataset.csv")
                .limit(2000)
                .all()
            )
            if rt_urls:
                rt_udf = pd.DataFrame(
                    rt_urls,
                    columns=["url", "domain", "url_length", "num_subdomains", "is_ip_based", "is_shortened"],
                )
                rt_udf["has_at_symbol"] = rt_udf["url"].astype(str).str.contains("@", regex=False)
                rt_udf["has_suspicious_tld"] = False
                return pd.concat([rt_udf, base_udf], ignore_index=True, sort=False) if not base_udf.empty else rt_udf
    return base_udf


@st.cache_data(ttl=120)
def load_campaign_assignments() -> pd.DataFrame:
    path = PROCESSED_DATA_DIR / "campaign_assignments.parquet"
    if not path.exists():
        return pd.DataFrame()
    return pd.read_parquet(path)


@st.cache_data(ttl=120)
def load_campaigns_data() -> list[dict[str, Any]]:
    api_res = fetch_api_or_none("/campaigns")
    if api_res and api_res.get("campaigns"):
        return api_res["campaigns"]
    path = EVALUATION_DIR / "campaigns_summary.json"
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return []


@st.cache_data(ttl=120)
def load_graph_data() -> dict[str, Any]:
    api_res = fetch_api_or_none("/graph?max_nodes=120")
    if api_res and api_res.get("nodes"):
        return api_res
    path = EVALUATION_DIR / "threat_graph.json"
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return {"nodes": [], "edges": [], "analytics": {}}


@st.cache_data(ttl=120)
def load_metrics_data() -> dict[str, Any]:
    api_res = fetch_api_or_none("/metrics")
    if api_res and (api_res.get("models") or api_res.get("comparison")):
        return api_res

    models_meta: list[dict[str, Any]] = []
    if METADATA_DIR.exists():
        for p in sorted(METADATA_DIR.glob("*_metadata.json")):
            models_meta.append(json.loads(p.read_text(encoding="utf-8")))

    comp_path = EVALUATION_DIR / "model_comparison.json"
    comp = json.loads(comp_path.read_text(encoding="utf-8")) if comp_path.exists() else []

    drift_path = EVALUATION_DIR / "drift_report.json"
    drift = json.loads(drift_path.read_text(encoding="utf-8")) if drift_path.exists() else []

    return {"models": models_meta, "comparison": comp, "drift_report": drift}


@st.cache_data(ttl=120)
def load_evaluation_json(filename: str) -> Any:
    path = EVALUATION_DIR / filename
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return None
