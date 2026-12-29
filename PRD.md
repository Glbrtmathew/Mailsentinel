# PRD — MailSentinel: Platform AI Deteksi Phishing & Business Email Compromise (BEC)

| Item | Detail |
|---|---|
| **Nama Proyek** | MailSentinel |
| **Versi Dokumen** | 1.0 |
| **Status** | Draft |
| **Tipe Proyek** | Data Science / Machine Learning / Cybersecurity Portfolio |
| **Stack Utama** | Python, scikit-learn, XGBoost, HuggingFace Transformers (BERT), spaCy, SHAP, NetworkX, PostgreSQL, FastAPI, Streamlit |

---

## 1. Ringkasan Eksekutif

MailSentinel adalah platform AI untuk menganalisis email secara menyeluruh: mengklasifikasikan email sebagai phishing atau legitimate, menghitung skor risiko, mengidentifikasi kampanye serangan yang saling berkaitan, serta merekomendasikan tindakan (**Allow / Flag / Quarantine**). Hasil analisis disajikan melalui dashboard bergaya enterprise cybersecurity.

Proyek dibangun bertahap: mulai dari baseline klasik (TF-IDF n-gram + Logistic Regression), model lanjutan (XGBoost, BERT), hingga lapisan intelijen (NER, Clustering, SHAP, Graph Analytics).

---

## 2. Latar Belakang Masalah

Email masih menjadi vektor utama serangan terhadap perusahaan. Serangan tidak selalu berupa email dengan link mencurigakan. Penyerang dapat:

- Menyamar sebagai direktur atau manajer.
- Mengirim invoice palsu.
- Menyisipkan link login palsu.
- Mengirim dokumen berbahaya.
- Meniru komunikasi vendor.
- Membuat pesan yang terlihat seperti komunikasi internal perusahaan.

**Business Email Compromise (BEC)** sangat berbahaya karena dapat memanipulasi proses bisnis, misalnya mengarahkan pembayaran ke rekening yang salah.

Filter email sederhana umumnya hanya memeriksa kata kunci, reputasi domain, atau signature yang sudah dikenal. Pendekatan ini belum tentu mampu:

1. Memahami **konteks** pesan.
2. Mengenali **pola kampanye** yang saling berkaitan.
3. Memberikan **penjelasan** mengapa suatu email dianggap berbahaya.

---

## 3. Tujuan & Non-Tujuan

### 3.1 Tujuan
1. Membangun pipeline data end-to-end (CSV → preprocessing → PostgreSQL).
2. Membangun klasifikasi phishing dengan tiga level model: Logistic Regression, XGBoost, BERT.
3. Mengekstrak entitas penting (organisasi, perusahaan, informasi transaksi) dengan NER.
4. Mengelompokkan email menjadi kampanye serangan melalui clustering.
5. Menyediakan explainability (SHAP) pada setiap prediksi.
6. Memodelkan hubungan sender–domain–URL–kampanye dengan graph analytics.
7. Menyediakan REST API dan dashboard monitoring.

### 3.2 Non-Tujuan (di luar scope v1.0)
- Integrasi langsung ke mail server (SMTP/IMAP/Exchange/Gmail API) secara real-time.
- Sandbox eksekusi lampiran atau analisis malware dinamis.
- Pengecekan reputasi URL ke layanan eksternal berbayar (VirusTotal, dsb.) — hanya fitur lokal.
- Sistem autentikasi multi-tenant penuh.

---

## 4. Target Pengguna

| Persona | Kebutuhan |
|---|---|
| **SOC Analyst** | Melihat email berisiko tinggi, penjelasan prediksi, dan kampanye terkait |
| **Security Manager** | Ringkasan tren ancaman dan threat rate |
| **Data Scientist / ML Engineer** | Memantau performa model, drift, dan latency |
| **Karyawan / Reviewer** | Mengecek email mencurigakan dengan menempelkan teks email |

---

## 5. Asumsi & Dataset

- Dataset: file CSV milik pengguna, disimpan di `data/dataset.csv`.
  > ⚠️ Pada struktur folder awal tertulis `datase.csv` (typo). PRD ini memakai **`dataset.csv`**; sesuaikan nama file dan seluruh referensi kode.
- **Asumsi skema minimal** (disesuaikan setelah audit di Notebook 01):

| Kolom | Tipe | Keterangan |
|---|---|---|
| `text` / `email_text` | string | Isi email (wajib) |
| `label` | string/int | Phishing vs Safe/Legitimate (wajib) |
| `subject`, `sender`, `reply_to`, `urls`, `attachments` | opsional | Jika tidak tersedia, diekstrak dari teks atau modul terkait berjalan dalam mode terbatas |

- Jika dataset hanya berisi teks + label, modul **Header Analysis** dan **Attachment Analysis** dijalankan sebagai *best-effort* (ekstraksi dari teks) atau ditandai sebagai pengembangan lanjutan.
- Data tidak boleh berisi PII asli yang sensitif tanpa anonimisasi.

---

## 6. Modul Sistem

| Modul | Fungsi | Implementasi Utama |
|---|---|---|
| **Email Data Ingestion** | Mengumpulkan email dan metadata | `src/data/`, `backend/app/services/` |
| **Header Analysis** | Memeriksa sender, reply-to, autentikasi (SPF/DKIM/DMARC bila tersedia) | `src/feature_engineering/` |
| **NLP Content Analysis** | Menganalisis isi email (TF-IDF, BERT, NER) | `src/classification/`, `src/ner/` |
| **URL Intelligence** | Mengekstrak & memeriksa URL (panjang, jumlah subdomain, IP-based, TLD, tanda `@`, dll.) | `src/feature_engineering/` |
| **Attachment Analysis** | Metadata lampiran (ekstensi berbahaya, ukuran, double extension) | `src/feature_engineering/` |
| **Phishing Classification** | Klasifikasi email | `src/classification/` |
| **Campaign Clustering** | Mengelompokkan email berpola serupa | `src/clustering/` |
| **Risk Scoring** | Skor ancaman 0–100 | `src/intelligence/` |
| **Email Response Engine** | Keputusan Allow / Flag / Quarantine | `src/intelligence/`, `backend/app/services/` |
| **Threat Dashboard** | Monitoring kampanye dan laporan | `dashboard/` |

---

## 7. Metode Data Science

| Metode | Tujuan | Catatan |
|---|---|---|
| **TF-IDF (N-gram)** | Baseline representasi teks | `ngram_range=(1,2)` sebagai default, eksperimen `(1,3)`; `max_features`, `min_df`, `max_df`, `sublinear_tf=True` di-tuning |
| **Logistic Regression** | Baseline klasifikasi, interpretable | Class weight `balanced`, tuning `C` & penalty |
| **XGBoost** | Model berbasis tree dengan fitur teks + fitur terstruktur | Gabungan TF-IDF sparse + fitur header/URL/attachment |
| **BERT** | Klasifikasi teks kontekstual | Fine-tuning (mis. `bert-base-uncased` / `distilbert`; model multibahasa bila data campuran Indonesia–Inggris) |
| **NER** | Ekstraksi organisasi, nama perusahaan, nominal uang, rekening, tanggal | spaCy (pretrained + rule-based/EntityRuler untuk pola transaksi) atau BERT-NER |
| **Clustering** | Penemuan kampanye serangan | Embedding (TF-IDF/SVD atau sentence embedding) → KMeans / DBSCAN / HDBSCAN; evaluasi silhouette & inspeksi manual |
| **SHAP** | Explainability | `LinearExplainer` (LR), `TreeExplainer` (XGBoost); pendekatan untuk BERT (SHAP text/partition explainer) |
| **Graph Analytics** | Relasi sender–domain–URL–kampanye | NetworkX: degree/betweenness centrality, connected components, community detection |

---

## 8. Requirement Fungsional

### 8.1 Data Engineering & SQL (Fase 1)
- **FR-1.1** Import CSV ke Python (pandas).
- **FR-1.2** Memeriksa missing values.
- **FR-1.3** Menghapus duplicate emails.
- **FR-1.4** Memeriksa label yang tidak konsisten (teks sama, label berbeda; variasi penulisan label).
- **FR-1.5** Normalisasi teks (lowercase, hapus HTML, normalisasi URL/angka/email menjadi token, whitespace).
- **FR-1.6** Mengidentifikasi email terlalu pendek / tidak informatif (threshold jumlah kata, ditentukan dari EDA).
- **FR-1.7** Menyimpan hasil preprocessing ke PostgreSQL.

#### Skema Database (PostgreSQL)

| Tabel | Fungsi |
|---|---|
| `emails` | Menyimpan email dan label |
| `email_features` | Menyimpan fitur hasil ekstraksi |
| `predictions` | Menyimpan hasil prediksi model |
| `urls` | Menyimpan URL yang ditemukan |
| `campaigns` | Menyimpan kelompok kampanye |
| `campaign_emails` | Relasi email dengan kampanye |

**Rancangan kolom (usulan):**

```sql
CREATE TABLE emails (
    email_id        SERIAL PRIMARY KEY,
    raw_text        TEXT NOT NULL,
    clean_text      TEXT,
    subject         TEXT,
    sender          VARCHAR(255),
    sender_domain   VARCHAR(255),
    reply_to        VARCHAR(255),
    label           SMALLINT,              -- 0 = legitimate, 1 = phishing
    is_short        BOOLEAN DEFAULT FALSE,
    text_hash       CHAR(64) UNIQUE,       -- deteksi duplikat
    source          VARCHAR(100),
    created_at      TIMESTAMP DEFAULT NOW()
);

CREATE TABLE email_features (
    feature_id      SERIAL PRIMARY KEY,
    email_id        INT REFERENCES emails(email_id) ON DELETE CASCADE,
    text_length     INT,
    word_count      INT,
    num_urls        INT,
    num_exclamation INT,
    has_urgent_words BOOLEAN,
    sender_reply_mismatch BOOLEAN,
    num_attachments INT,
    risky_attachment BOOLEAN,
    features_json   JSONB,                 -- fitur tambahan fleksibel
    created_at      TIMESTAMP DEFAULT NOW()
);

CREATE TABLE predictions (
    prediction_id   SERIAL PRIMARY KEY,
    email_id        INT REFERENCES emails(email_id) ON DELETE CASCADE,
    model_name      VARCHAR(50),           -- logreg | xgboost | bert
    model_version   VARCHAR(50),
    predicted_label SMALLINT,
    probability     REAL,
    risk_score      REAL,
    action          VARCHAR(20),           -- allow | flag | quarantine
    explanation     JSONB,                 -- top SHAP features
    latency_ms      REAL,
    predicted_at    TIMESTAMP DEFAULT NOW()
);

CREATE TABLE urls (
    url_id          SERIAL PRIMARY KEY,
    email_id        INT REFERENCES emails(email_id) ON DELETE CASCADE,
    url             TEXT,
    domain          VARCHAR(255),
    url_length      INT,
    num_subdomains  INT,
    is_ip_based     BOOLEAN,
    is_shortened    BOOLEAN
);

CREATE TABLE campaigns (
    campaign_id     SERIAL PRIMARY KEY,
    campaign_name   VARCHAR(255),
    cluster_method  VARCHAR(50),
    size            INT,
    top_terms       JSONB,
    top_domains     JSONB,
    first_seen      TIMESTAMP,
    last_seen       TIMESTAMP
);

CREATE TABLE campaign_emails (
    campaign_id     INT REFERENCES campaigns(campaign_id) ON DELETE CASCADE,
    email_id        INT REFERENCES emails(email_id) ON DELETE CASCADE,
    similarity      REAL,
    PRIMARY KEY (campaign_id, email_id)
);

CREATE INDEX idx_pred_email ON predictions(email_id);
CREATE INDEX idx_urls_domain ON urls(domain);
CREATE INDEX idx_emails_sender_domain ON emails(sender_domain);
```

### 8.2 Feature Engineering & Klasifikasi (Fase 2–3)
- **FR-2.1** TF-IDF dengan **n-gram** (unigram + bigram, opsional trigram); vectorizer disimpan ke `models/`.
- **FR-2.2** Fitur tambahan: panjang teks, jumlah URL, kata urgensi, mismatch sender/reply-to, risiko lampiran.
- **FR-2.3** Train & evaluasi Logistic Regression (baseline).
- **FR-2.4** Train & evaluasi XGBoost.
- **FR-2.5** Fine-tuning BERT untuk text classification.
- **FR-2.6** Perbandingan seluruh model pada test set yang sama (stratified split + cross-validation).
- **FR-2.7** Setiap model disimpan beserta metadata (versi, parameter, metrik, tanggal) di `models/metadata/`.

### 8.3 NER, Clustering, Explainability, Graph (Fase 4–5)
- **FR-3.1** NER mengekstrak: `ORG`, nama perusahaan, `MONEY`, nomor rekening/invoice, tanggal/jatuh tempo.
- **FR-3.2** Clustering email phishing menjadi kampanye; hasil disimpan ke `campaigns` dan `campaign_emails`.
- **FR-3.3** SHAP: global feature importance dan penjelasan per-email (top-N token/fitur).
- **FR-3.4** Graph: node = sender, domain, URL, kampanye; edge = hubungan kemunculan; hitung centrality & komunitas.

### 8.4 Risk Scoring & Response Engine
- **FR-4.1** `risk_score` (0–100) = kombinasi terbobot dari probabilitas model, sinyal URL, mismatch header, risiko lampiran, dan keanggotaan pada kampanye aktif.
- **FR-4.2** Aturan keputusan (threshold dapat dikonfigurasi, ditetapkan setelah analisis precision–recall):

| Risk Score | Aksi |
|---|---|
| 0 – 39 | **Allow** |
| 40 – 74 | **Flag** (review analis) |
| 75 – 100 | **Quarantine** |

### 8.5 Backend API (FastAPI)

| Endpoint | Method | Fungsi |
|---|---|---|
| `/health` | GET | Cek status layanan |
| `/predict` | POST | Input teks email → label, probabilitas, risk score, aksi, penjelasan |
| `/predict/batch` | POST | Prediksi banyak email |
| `/emails` | GET | Daftar email + filter label/aksi |
| `/campaigns` | GET | Daftar kampanye |
| `/campaigns/{id}` | GET | Detail kampanye (email, domain, URL) |
| `/graph` | GET | Data node–edge untuk visualisasi |
| `/metrics` | GET | Metrik performa & monitoring model |

### 8.6 Dashboard (Streamlit — `dashboard/app.py` + `dashboard/pages/`)
Gaya visual: **enterprise cybersecurity** (tema gelap, aksen merah/oranye/hijau untuk tingkat ancaman).

| Halaman | Isi |
|---|---|
| **01 Security Overview** | Total email, phishing detected, threat rate, tren ancaman harian/mingguan |
| **02 Email Threat Analyzer** | Input teks email → prediksi, risk score, aksi, penjelasan SHAP, entitas NER |
| **03 Campaign Intelligence** | Visualisasi cluster, hubungan URL–domain–sender (graph), pola serangan |
| **04 Threat Analytics** | Statistik, tren, distribusi kelas, perbandingan performa model |
| **05 Model Monitoring** | Precision, recall, F1-score, false positives, inference latency, data drift |

---

## 9. Requirement Non-Fungsional

| Aspek | Target |
|---|---|
| **Performa** | Latency inferensi model klasik < 100 ms/email; BERT < 1 s/email (CPU) |
| **Reprodusibilitas** | Random seed tetap, `requirements.txt`, konfigurasi via `.env` |
| **Keamanan** | Kredensial DB di `.env` (tidak di-commit); sanitasi input API; tidak menyimpan PII mentah tanpa kebutuhan |
| **Maintainability** | Logika inti di `src/` (modular), notebook hanya untuk eksplorasi & pelaporan |
| **Testability** | Unit test pada preprocessing, fitur, scoring, dan API di `tests/` |
| **Explainability** | Setiap prediksi dapat disertai alasan |

---

## 10. Metrik Keberhasilan

**Model (acuan awal, disesuaikan dengan kondisi dataset):**
- Recall kelas phishing ≥ 0.95 (meminimalkan false negative).
- Precision kelas phishing ≥ 0.95 (meminimalkan false positive).
- F1-score ≥ 0.95; BERT diharapkan ≥ baseline TF-IDF + LR.
- Evaluasi tambahan: ROC-AUC, PR-AUC, confusion matrix.

**Sistem:**
- Pipeline CSV → PostgreSQL berjalan tanpa duplikat.
- API `/predict` berfungsi dengan response sesuai skema.
- Kelima halaman dashboard berjalan dengan data nyata.
- Cakupan test ≥ 70% pada modul inti.

---

## 11. Struktur Proyek

```
MailSentinel/
│
├── README.md
│
├── data/
│   └── dataset.csv
│
├── notebooks/
│   ├── 01_Data_Audit_EDA.ipynb
│   ├── 02_Data_Preprocessing.ipynb
│   ├── 03_TFIDF_Feature_Engineering.ipynb
│   ├── 04_Logistic_Regression.ipynb
│   ├── 05_XGBoost_Model.ipynb
│   ├── 06_BERT_Classification.ipynb
│   ├── 07_Named_Entity_Recognition.ipynb
│   ├── 08_Campaign_Clustering.ipynb
│   ├── 09_SHAP_Explainability.ipynb
│   └── 10_Graph_Analytics.ipynb
│
├── src/
│   ├── data/
│   ├── preprocessing/
│   ├── feature_engineering/
│   ├── classification/
│   │   ├── tfidf.py
│   │   ├── logistic_regression.py
│   │   ├── xgboost.py
│   │   └── bert.py
│   ├── ner/
│   ├── clustering/
│   ├── explainability/
│   ├── graph/
│   └── intelligence/
│
├── backend/
│   └── app/
│       ├── main.py
│       ├── routes/
│       ├── services/
│       ├── schemas/
│       └── database/
│
├── dashboard/
│   ├── app.py
│   └── pages/
│
├── models/
│   └── metadata/
│
├── reports/
│   ├── figures/
│   └── evaluation/
│
├── tests/
│
├── requirements.txt
└── .gitignore
```

> **Catatan teknis:** nama file `src/classification/xgboost.py` berpotensi *shadowing* terhadap library `xgboost` jika modul dijalankan dari dalam foldernya atau memakai import relatif yang salah. Gunakan **absolute import dari root** (mis. `from src.classification.xgboost import ...`) dan jalankan dengan `python -m`; atau ganti nama menjadi `xgboost_model.py` bila muncul konflik. Hal yang sama berlaku untuk `logistic_regression.py` bila bentrok dengan nama modul lain.

### Pemetaan Notebook → Modul `src/`

| Notebook | Output / Modul |
|---|---|
| 01 Data Audit EDA | Laporan kualitas data, distribusi label, panjang teks → `reports/figures/` |
| 02 Data Preprocessing | `src/data/`, `src/preprocessing/` → tabel `emails` di PostgreSQL |
| 03 TF-IDF Feature Engineering | `src/classification/tfidf.py`, `src/feature_engineering/` → tabel `email_features` |
| 04 Logistic Regression | `src/classification/logistic_regression.py` |
| 05 XGBoost Model | `src/classification/xgboost.py` |
| 06 BERT Classification | `src/classification/bert.py` |
| 07 NER | `src/ner/` |
| 08 Campaign Clustering | `src/clustering/` → `campaigns`, `campaign_emails` |
| 09 SHAP Explainability | `src/explainability/` |
| 10 Graph Analytics | `src/graph/`, `src/intelligence/` |

---

## 12. Arsitektur Sistem

```
dataset.csv
    │
    ▼
[Ingestion & Preprocessing] ──► PostgreSQL (emails, urls, email_features)
    │
    ▼
[Feature Engineering: TF-IDF n-gram + header/URL/attachment features]
    │
    ├──► Logistic Regression ─┐
    ├──► XGBoost ─────────────┼──► [Risk Scoring] ──► [Response Engine: Allow/Flag/Quarantine]
    └──► BERT ────────────────┘            │
                                           ▼
 [NER] [Clustering] [SHAP] [Graph]  ──►  predictions, campaigns, campaign_emails
                                           │
                                           ▼
                              FastAPI Backend ◄──► Streamlit Dashboard
```

---

## 13. Roadmap & Milestone

| Fase | Cakupan | Output |
|---|---|---|
| **Fase 1** | Data Engineering & SQL | Notebook 01–02, skema PostgreSQL, data bersih di DB |
| **Fase 2** | Baseline NLP | Notebook 03–04 (TF-IDF n-gram + Logistic Regression) |
| **Fase 3** | Model Lanjutan | Notebook 05–06 (XGBoost, BERT) + perbandingan model |
| **Fase 4** | Intelijen | Notebook 07–08 (NER, Clustering) |
| **Fase 5** | Explainability & Graph | Notebook 09–10 (SHAP, Graph Analytics) + Risk Scoring |
| **Fase 6** | Backend & Dashboard | FastAPI + 5 halaman dashboard |
| **Fase 7** | Finalisasi | Test, laporan evaluasi, README, dokumentasi |

---

## 14. Risiko & Mitigasi

| Risiko | Dampak | Mitigasi |
|---|---|---|
| Dataset tidak memiliki metadata header/lampiran | Modul Header/Attachment terbatas | Ekstraksi dari teks; tandai sebagai keterbatasan |
| Ketidakseimbangan kelas | Bias model | `class_weight`, SMOTE/undersampling, evaluasi PR-AUC |
| Label tidak konsisten | Noise training | Audit & resolusi di tahap preprocessing |
| Data leakage (duplikat di train & test) | Metrik terlalu optimis | Deduplikasi sebelum split; hash teks |
| BERT berat di CPU | Training/inferensi lambat | DistilBERT, max_length terbatas, Google Colab/GPU |
| Cluster kurang bermakna | Kampanye tidak akurat | Coba beberapa algoritma, validasi manual |
| Data drift | Performa menurun | Monitoring distribusi fitur (PSI/KS test) di dashboard |
| Skor SHAP lambat pada BERT | Dashboard lambat | Hitung offline/cache untuk sampel; online hanya untuk model klasik |

---

## 15. Dependensi Utama (`requirements.txt`)

```
pandas
numpy
scikit-learn
xgboost
torch
transformers
datasets
spacy
shap
networkx
hdbscan
sqlalchemy
psycopg2-binary
python-dotenv
fastapi
uvicorn
pydantic
streamlit
plotly
pyvis
matplotlib
seaborn
joblib
pytest
```

---

## 16. Definition of Done

- [ ] Seluruh 10 notebook berjalan end-to-end dan terdokumentasi.
- [ ] Data bersih tersimpan di PostgreSQL dengan 6 tabel sesuai skema.
- [ ] TF-IDF n-gram, Logistic Regression, XGBoost, dan BERT terlatih dan terbandingkan.
- [ ] NER, clustering kampanye, SHAP, dan graph analytics menghasilkan output tersimpan.
- [ ] Risk score dan aksi Allow/Flag/Quarantine berfungsi.
- [ ] API FastAPI dan 5 halaman dashboard berjalan.
- [ ] Laporan evaluasi tersimpan di `reports/evaluation/` dan visualisasi di `reports/figures/`.
- [ ] `README.md` berisi panduan instalasi, setup PostgreSQL, dan cara menjalankan proyek.
- [ ] Unit test lulus.
