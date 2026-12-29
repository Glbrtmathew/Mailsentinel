# MailSentinel — Platform AI Deteksi Phishing & Business Email Compromise (BEC)

**MailSentinel** adalah platform keamanan email *end-to-end* berbasis *Machine Learning*, *Deep Learning*, *Threat Intelligence*, dan **PostgreSQL Real-Time ETL** untuk mendeteksi serangan **Phishing** dan **Business Email Compromise (BEC)**, menjelaskan alasan keputusan dengan **SHAP** dan **NER**, memetakan jaringan serangan dengan **NetworkX / PyVis**, serta menghasilkan keputusan otomatis **Allow / Flag / Quarantine** melalui API **FastAPI** dan dashboard **Streamlit** bergaya *Swiss Technical Telemetry* (Bahasa Indonesia).

---

## Arsitektur & Alur Kerja End-to-End

```text
[1] Ingestion & Audit (data/dataset.csv: 213.189 baris mentah)
        │
        ▼  Normalisasi HTML, token <url>/<email>/<num>, SHA-256 text_hash, split train/val/test
[2] Data Bersih (data/processed/emails_clean.parquet: 185.679 email unik)
        │
        ├──▶ [3] Ekstraksi Fitur (28 fitur terstruktur + TF-IDF 1-2 n-gram + 201.364 URL)
        │         │
        │         ├──▶ [4] Klasifikasi AI (Logistic Regression | XGBoost | DistilBERT)
        │         ├──▶ [5] Ekstraksi Entitas BEC / NER (spaCy + regex: ORG, PERSON, MONEY, BANK_ACCOUNT, INVOICE_ID, DUE_DATE)
        │         ├──▶ [6] Klasterisasi Kampanye (TF-IDF + SVD + KMeans/HDBSCAN → 12 kampanye)
        │         └──▶ [7] Penjelasan Model (SHAP LinearExplainer, TreeExplainer, Token Attribution)
        │
        ▼
[8] Risk Scorer (0–100) & Response Engine
    ├── Model AI (maks 55) + URL (maks 15) + Header/Urgensi (maks 15) + Lampiran (maks 10) + Kampanye (maks 5)
    └── Keputusan Otomatis: 0–39 Allow (Aman) | 40–74 Flag (Perlu Dicek) | 75–100 Quarantine (Blokir)
        │
        ▼
[9] PostgreSQL 6-Table ETL & Real-Time Flow (mailsentinel)
    ├── Data Historis: source = 'dataset.csv' (batch ETL via src.data.etl_pipeline)
    └── Data Real-Time: source = 'realtime_check' (otomatis tersimpan dari 02 Uji & Cek Email / POST /predict)
        │
        ▼
[10] Konsumsi & Operasional
     ├── Backend FastAPI (8 endpoint REST + Swagger /docs)
     └── Dashboard Streamlit (7 halaman: Pusat Pemantauan + 01–06)
```

---

## Fitur & Kapabilitas Utama

### 1. Audit Data, Preprocessing & Deduplikasi (`src/data/`, `src/preprocessing/`)
- Mengaudit `data/dataset.csv` (`213.189` baris mentah) menjadi `185.679` email unik bebas duplikat (`data/processed/emails_clean.parquet`) dan menyimpan ringkasan ke `reports/evaluation/data_audit_report.json`.
- Membersihkan tag HTML, merapikan token URL/email yang terpecah spasi, menghitung panjang kata, menandai email sangat singkat (`word_count < 10`), serta menghitung `text_hash` (SHA-256) untuk mencegah duplikasi data di database.

### 2. Rekayasa Fitur Multi-Sinyal (`src/feature_engineering/`)
Menghasilkan **28 fitur numerik & biner terstruktur** (`FeatureExtractor`) dari empat komponen:
- **Header & BEC (`header_features.py`):** ketidakcocokan domain `sender` vs `reply_to` (`sender_reply_mismatch`), indikasi gagal/lolos SPF/DKIM/DMARC (`has_auth_fail`, `has_auth_pass`), penyebutan jabatan pimpinan (`has_exec_impersonation`), dan awalan `Re:/Fwd:`.
- **Intelijen URL (`url_features.py`):** mengekstrak `201.364` tautan (`urls.parquet`) untuk memeriksa jumlah URL, domain unik, panjang URL, kedalaman subdomain, penggunaan alamat IP langsung (`has_ip_url`), URL shortener (`has_shortened_url`), karakter `@` penyamar (`has_at_in_url`), TLD mencurigakan (`.xyz`, `.tk`, dll.), dan tanda hubung domain.
- **Lampiran (`attachment_features.py`):** jumlah lampiran (`num_attachments`), ekstensi berisiko (`risky_attachment`), serta penyamaran ekstensi ganda seperti `.pdf.exe` (`has_double_extension`).
- **Teks & Gaya Bahasa (`text_features.py`):** panjang teks, jumlah kata, tanda seru/tanya, rasio huruf kapital, rasio angka, kata-kata mendesak/panik (`has_urgent_words`), istilah keuangan/BEC (`has_bec_keywords`), dan keberadaan tag HTML (`has_html_tags`).

### 3. Klasifikasi 3 Tingkat & Benchmark (`src/classification/`)
Hasil evaluasi terverifikasi di `reports/evaluation/model_comparison.csv`:

| Model | Versi | Accuracy | Precision | Recall | F1-Score | ROC-AUC | PR-AUC | Latensi / Email |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Logistic Regression** (TF-IDF 1–2 n-gram) | `1.0.0` | `0.9791` | `0.9718` | `0.9819` | `0.9768` | `0.9975` | `0.9967` | `0.002 ms` |
| **XGBoost** (TF-IDF + 28 fitur terstruktur) | `1.0.0` | `0.9702` | `0.9572` | `0.9772` | `0.9671` | `0.9960` | `0.9950` | `0.043 ms` |
| **DistilBERT** (`distilbert-base-uncased`) | `1.0.0` | `0.9330` | `0.9568` | `0.8906` | `0.9225` | `0.9839` | `0.9817` | `24.817 ms` |

### 4. Intelijen Ancaman, Explainability & Pemantauan Drift
- **Named Entity Recognition (`src/ner/entity_extractor.py`):** kombinasi `spaCy` + `EntityRuler` + regex untuk mengekstrak `ORG`, `PERSON`, `MONEY`, `DATE`, `BANK_ACCOUNT`, `INVOICE_ID`, dan `DUE_DATE` (laporan di `reports/evaluation/ner_summary.json`).
- **Campaign Clustering (`src/clustering/campaign_clusterer.py`):** TF-IDF + `TruncatedSVD` + `KMeans`/`HDBSCAN` mengelompokkan email serangan menjadi **12 kampanye terkoordinasi** (`reports/evaluation/campaigns_summary.json` & `data/processed/campaign_assignments.parquet`).
- **SHAP Explainability (`src/explainability/shap_explainer.py`):** menggunakan `LinearExplainer` (LogReg), `TreeExplainer` (XGBoost), dan atribusi token (DistilBERT), plus 20 fitur paling berpengaruh secara global (`reports/evaluation/shap_global_top20.json`).
- **Threat Graph (`src/graph/threat_graph.py`):** pemodelan graf heterogen **NetworkX** antara simpul `email`, `sender`, `domain`, `url`, dan `campaign`, dengan deteksi komunitas dan metrik sentralitas (`reports/evaluation/threat_graph.json`).
- **Risk Scorer & Response Engine (`src/intelligence/risk_scorer.py`, `response_engine.py`):**
  - Menghitung skor terkalibrasi `0–100` dengan bobot komponen: Model AI (`55`), URL (`15`), Header & Urgensi (`15`), Lampiran (`10`), Kampanye (`5`).
  - Memetakan skor ke tindakan kebijakan: **`Allow`** (`0–39`), **`Flag`** (`40–74`), dan **`Quarantine`** (`75–100`).
- **Drift Monitoring (`src/intelligence/monitoring.py`):** mendeteksi pergeseran distribusi data menggunakan *Population Stability Index (PSI)* dan uji *Kolmogorov–Smirnov (KS)* (`reports/evaluation/drift_report.json`).

---

## Arsitektur Database PostgreSQL & Alur Data Real-Time

Skema database (`src/data/schema.sql`) terdiri atas **6 tabel relasional**:

1. **`emails`** — menyimpan `raw_text`, `clean_text`, `subject`, `sender`, `sender_domain`, `reply_to`, `label` (`0` = Aman, `1` = Penipuan), `is_short`, `text_hash` (unik SHA-256), `source` (`'dataset.csv'` atau `'realtime_check'`), dan `created_at`.
2. **`email_features`** — menyimpan 8 fitur inti terindeks + seluruh sinyal tambahan dan entitas NER di kolom `JSONB` (`features_json`).
3. **`predictions`** — menyimpan hasil klasifikasi (`model_name`, `model_version`, `predicted_label`, `probability`, `risk_score`, `action`, `explanation` SHAP `JSONB`, `latency_ms`, `predicted_at`).
4. **`urls`** — menyimpan seluruh tautan yang diekstrak dari email (`url`, `domain`, `url_length`, `num_subdomains`, `is_ip_based`, `is_shortened`).
5. **`campaigns`** — menyimpan profil klaster kampanye serangan (`campaign_name`, `cluster_method`, `size`, `top_terms`, `top_domains`, `first_seen`, `last_seen`).
6. **`campaign_emails`** — relasi *many-to-many* antara `campaigns` dan `emails` beserta skor kemiripan (`similarity`).

### Alur Data Baru Masuk (Real-Time ETL)
1. Pengguna memeriksa email di halaman **`02 Uji & Cek Email`** atau memanggil API `POST /predict`.
2. `PredictionService` (`backend/app/services/prediction_service.py`) menjalankan pipeline preprocessing, ekstraksi 28 fitur, ekstraksi URL, ekstraksi entitas NER, inferensi model, pencocokan kampanye, perhitungan SHAP, dan `RiskScorer`.
3. `_persist_prediction()` otomatis menulis hasilnya ke **PostgreSQL** (`emails`, `email_features`, `urls`, `predictions`, dan `campaign_emails` bila cocok dengan kampanye aktif) dengan:
   - `label` mengikuti format dataset (`0` atau `1`)
   - `source = 'realtime_check'` (terpisah dari `source = 'dataset.csv'`)
4. Dashboard Streamlit memuat data terbaru tersebut dengan penanda **`Baru Masuk`** dan label tampilan **`Aman`** / **`Penipuan`**, terpisah rapi dari data historis.

---

## Struktur Direktori Proyek

```text
project_email/
├── data/
│   ├── dataset.csv                          # Dataset mentah email
│   └── processed/                           # emails_clean, emails_scored, email_features, urls, campaign_assignments (.parquet)
├── notebooks/                               # 10 Jupyter Notebook pipeline end-to-end (01 s.d. 10)
├── src/
│   ├── config.py                            # Konfigurasi terpusat (.env, path, threshold risiko)
│   ├── data/                                # loader.py, schema.sql, db.py, etl_pipeline.py, seed_realtime.py
│   ├── preprocessing/text_cleaner.py        # Pembersihan teks, tokenisasi URL/email/angka, SHA-256
│   ├── feature_engineering/                 # text, url, header, attachment, dan pipeline.py (28 fitur)
│   ├── classification/                      # tfidf.py, logistic_regression.py, xgboost_model.py, bert.py, evaluator.py
│   ├── ner/entity_extractor.py              # Ekstraktor entitas BEC (ORG, PERSON, MONEY, BANK_ACCOUNT, INVOICE_ID, DUE_DATE)
│   ├── clustering/campaign_clusterer.py     # Klasterisasi kampanye serangan
│   ├── explainability/shap_explainer.py     # Penjelasan SHAP lokal & global
│   ├── graph/threat_graph.py                # Graf ancaman heterogen NetworkX
│   └── intelligence/                        # risk_scorer.py, response_engine.py, monitoring.py
├── backend/app/
│   ├── main.py                              # Entry point FastAPI
│   ├── database/session.py                  # Koneksi SQLAlchemy & session PostgreSQL
│   ├── schemas/api_schemas.py               # Skema request/response Pydantic
│   ├── services/prediction_service.py       # Orkestrator prediksi & persistensi ETL real-time
│   └── routes/                              # health, predict, emails, campaigns, graph, metrics
├── dashboard/
│   ├── app.py                               # Pusat Pemantauan & navigasi utama (Bahasa Indonesia)
│   ├── utils.py                             # Tema Swiss Technical Telemetry, loader hybrid SQL+Parquet, kamus fitur
│   └── pages/
│       ├── 01_Security_Overview.py          # Statistik Keamanan & pemisahan sumber data
│       ├── 02_Email_Threat_Analyzer.py      # Uji & Cek Email (5 tab: Risiko, Graf PyVis, SHAP, Tautan/NER, Audit)
│       ├── 03_Campaign_Intelligence.py      # Kampanye Serangan & Graf Infrastruktur
│       ├── 04_Threat_Analytics.py           # Analitik Tautan URL, BEC, dan Entitas AI
│       ├── 05_Model_Monitoring.py           # Kesehatan Model AI, Perbandingan Benchmark & Drift PSI/KS
│       └── 06_Data_Masuk_RealTime.py        # Halaman Khusus Data Masuk Real-Time & Inspektor per-ID SQL
├── models/                                  # Model joblib, DistilBERT safetensors, dan models/metadata/*.json
├── reports/
│   ├── figures/                             # 10 gambar evaluasi (01_eda_distributions.png s.d. 10_graph_and_risk_engine.png)
│   └── evaluation/                          # Laporan JSON/CSV hasil benchmark, NER, kampanye, SHAP, drift, dan graf
├── tests/                                   # Pytest suite (preprocessing, features, models, intelligence, etl, api)
├── .env.example                             # Template konfigurasi environment
├── requirements.txt                         # Daftar dependensi Python
├── PRD.md                                   # Product Requirements Document
└── skill.md                                 # Panduan desain dashboard Anti-AI-Slop
```

---

## Endpoint FastAPI (`backend/app/routes/`)

| Metode | Endpoint | Fungsi |
| :--- | :--- | :--- |
| `GET` | `/health` | Cek status API, daftar model yang aktif (`logreg`, `xgboost`, `bert`), serta status koneksi database |
| `POST` | `/predict` | Analisis 1 email lengkap (skor risiko `0–100`, `allow`/`flag`/`quarantine`, SHAP, NER, kecocokan kampanye, dan simpan ETL) |
| `POST` | `/predict/batch` | Prediksi banyak email sekaligus dalam satu permintaan |
| `GET` | `/emails` | Ambil daftar email dan prediksinya dari PostgreSQL (mendukung filter parameter `source`) |
| `GET` | `/campaigns` | Daftar ringkasan seluruh klaster kampanye serangan terdeteksi |
| `GET` | `/campaigns/{campaign_id}` | Detail kampanye tertentu beserta kata kunci, domain, dan sampel email terkait |
| `GET` | `/graph` | Data simpul dan relasi *Threat Graph* beserta metrik sentralitas dan komunitas |
| `GET` | `/metrics` | Metrik perbandingan model, laporan drift PSI/KS, dan top fitur global SHAP |

---

## Halaman Dashboard Streamlit (`dashboard/`)

Seluruh dashboard disajikan dalam Bahasa Indonesia yang mudah dipahami dengan tata letak *Swiss Technical Telemetry*:

1. **Pusat Pemantauan (`dashboard/app.py`):** Ringkasan eksekutif postur keamanan, pemisahan data **Baru Masuk** (PostgreSQL) vs **Dataset Historis**, tren skor risiko, dan sampel email berisiko tinggi.
2. **01 Statistik Keamanan (`pages/01_Security_Overview.py`):** Filter berdasarkan sumber data (*Real-Time Baru Masuk* vs *Dataset Historis*), pembagian *split*, dan keputusan sistem beserta distribusi skor risiko.
3. **02 Uji & Cek Email (`pages/02_Email_Threat_Analyzer.py`):** Form pengujian email interaktif (isi, subjek, pengirim, *reply-to*, pilihan model AI) dengan hasil 5 tab: **Skor Risiko & Radar**, **Peta Jaringan Interaktif (PyVis)**, **Faktor Penentu (SHAP)**, **Tautan, Lampiran & NER**, dan **Audit Teknis + Ekspor JSON**. Hasil pengecekan otomatis tercatat ke PostgreSQL secara *real-time*.
4. **03 Data Masuk Real-Time (`pages/06_Data_Masuk_RealTime.py`):** Halaman pemantauan khusus aliran PostgreSQL real-time (`source = 'realtime_check'`) dengan grafik volume per 2 jam, sinyal serangan, sebaran skor, domain & entitas NER terbanyak, tabel berlabel **`Baru Masuk`** & **`Aman`/`Penipuan`**, serta inspektor detail per ID SQL.
5. **04 Kampanye & Jaringan (`pages/03_Campaign_Intelligence.py`):** Eksplorasi 12 klaster kampanye serangan dan pemetaan graf ancaman pengirim–domain–URL.
6. **05 Analitik Tautan & AI (`pages/04_Threat_Analytics.py`):** Analisis indikator tautan berbahaya, sinyal BEC/urgensi, serta perbandingan kemunculan entitas NER.
7. **06 Kesehatan Model AI (`pages/05_Model_Monitoring.py`):** Perbandingan Logistic Regression, XGBoost, dan DistilBERT, peringkat fitur global SHAP, serta laporan stabilitas drift (PSI & KS).

---

## Daftar Jupyter Notebook (`notebooks/`)

1. `01_Data_Audit_EDA.ipynb` — Audit data mentah & eksplorasi distribusi label/pola
2. `02_Data_Preprocessing.ipynb` — Pembersihan teks, normalisasi, deduplikasi SHA-256, dan *data split*
3. `03_TFIDF_Feature_Engineering.ipynb` — Ekstraksi TF-IDF dan 28 fitur terstruktur + URL
4. `04_Logistic_Regression.ipynb` — Pelatihan, tuning, dan evaluasi Logistic Regression
5. `05_XGBoost_Model.ipynb` — Pelatihan, evaluasi, dan *feature importance* XGBoost
6. `06_BERT_Classification.ipynb` — *Fine-tuning* & evaluasi `distilbert-base-uncased`
7. `07_Named_Entity_Recognition.ipynb` — Ekstraksi entitas BEC dan perbandingan phishing vs aman
8. `08_Campaign_Clustering.ipynb` — Klasterisasi kampanye serangan dengan SVD + KMeans/HDBSCAN
9. `09_SHAP_Explainability.ipynb` — Interpretabilitas global dan lokal berbasis SHAP
10. `10_Graph_Analytics.ipynb` — Pembangunan *Threat Graph* NetworkX & pengujian *Risk Engine*

---

## Instalasi & Cara Menjalankan

### 1. Siapkan Virtual Environment & Dependensi
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python -m spacy download en_core_web_sm
```

### 2. Konfigurasi `.env` & Database PostgreSQL
Salin file template konfigurasi lalu sesuaikan kredensial PostgreSQL Anda (`POSTGRES_USER`, `POSTGRES_PASSWORD`, `POSTGRES_DB`, `DATABASE_URL`):
```powershell
Copy-Item .env.example .env
```

Inisialisasi database `mailsentinel`, buat 6 tabel dari `src/data/schema.sql`, dan sinkronkan data historis dari `data/processed/`:
```powershell
# Sinkronkan 5.000 baris historis + kampanye awal
.\.venv\Scripts\python.exe -m src.data.etl_pipeline --limit 5000

# Atau sinkronkan seluruh 185.679 email historis
.\.venv\Scripts\python.exe -m src.data.etl_pipeline --limit 0
```

*(Opsional)* Untuk menambahkan data simulasi real-time yang melewati pipeline prediksi & ETL ke PostgreSQL:
```powershell
.\.venv\Scripts\python.exe -m src.data.seed_realtime --count 200
```

### 3. Jalankan Backend FastAPI (Opsional untuk Akses REST API)
```powershell
.\.venv\Scripts\python.exe -m uvicorn backend.app.main:app --host 0.0.0.0 --port 8000 --reload
```
Dokumentasi Swagger interaktif tersedia di `http://localhost:8000/docs`.

### 4. Jalankan Dashboard Streamlit
```powershell
.\.venv\Scripts\python.exe -m streamlit run dashboard/app.py
```
Akses dashboard melalui browser di `http://localhost:8501`.

### 5. Jalankan Pengujian (`pytest`)
Menjalankan seluruh pengujian preprocessing, fitur, model, intelijen, ETL real-time, dan integrasi API:
```powershell
.\.venv\Scripts\python.exe -m pytest -v tests/
```
