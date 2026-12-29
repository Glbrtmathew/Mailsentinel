-- MailSentinel PostgreSQL Schema (PRD v1.0)

CREATE TABLE IF NOT EXISTS emails (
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

CREATE TABLE IF NOT EXISTS email_features (
    feature_id              SERIAL PRIMARY KEY,
    email_id                INT REFERENCES emails(email_id) ON DELETE CASCADE,
    text_length             INT,
    word_count              INT,
    num_urls                INT,
    num_exclamation         INT,
    has_urgent_words        BOOLEAN,
    sender_reply_mismatch   BOOLEAN,
    num_attachments         INT,
    risky_attachment        BOOLEAN,
    features_json           JSONB,         -- fitur tambahan fleksibel
    created_at              TIMESTAMP DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS predictions (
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

CREATE TABLE IF NOT EXISTS urls (
    url_id          SERIAL PRIMARY KEY,
    email_id        INT REFERENCES emails(email_id) ON DELETE CASCADE,
    url             TEXT,
    domain          VARCHAR(255),
    url_length      INT,
    num_subdomains  INT,
    is_ip_based     BOOLEAN,
    is_shortened    BOOLEAN
);

CREATE TABLE IF NOT EXISTS campaigns (
    campaign_id     SERIAL PRIMARY KEY,
    campaign_name   VARCHAR(255),
    cluster_method  VARCHAR(50),
    size            INT,
    top_terms       JSONB,
    top_domains     JSONB,
    first_seen      TIMESTAMP,
    last_seen       TIMESTAMP
);

CREATE TABLE IF NOT EXISTS campaign_emails (
    campaign_id     INT REFERENCES campaigns(campaign_id) ON DELETE CASCADE,
    email_id        INT REFERENCES emails(email_id) ON DELETE CASCADE,
    similarity      REAL,
    PRIMARY KEY (campaign_id, email_id)
);

CREATE INDEX IF NOT EXISTS idx_pred_email ON predictions(email_id);
CREATE INDEX IF NOT EXISTS idx_urls_domain ON urls(domain);
CREATE INDEX IF NOT EXISTS idx_emails_sender_domain ON emails(sender_domain);
