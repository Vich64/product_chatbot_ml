-- CatalogSearch PostgreSQL schema
-- Matches the 12-field product schema plus query monitoring logs and active-learning feedback labels.

CREATE TABLE IF NOT EXISTS products (
    product_id   TEXT PRIMARY KEY,
    title        TEXT NOT NULL,
    description  TEXT NOT NULL,
    brand        TEXT,
    category     TEXT NOT NULL,
    price        NUMERIC,
    specs        JSONB DEFAULT '{}'::jsonb,
    features     TEXT[] DEFAULT '{}',
    image_url    TEXT,
    source_url   TEXT,
    rating       NUMERIC,
    source       TEXT NOT NULL,
    collected_at TIMESTAMPTZ DEFAULT now()
);

CREATE INDEX IF NOT EXISTS idx_products_category ON products(category);
CREATE INDEX IF NOT EXISTS idx_products_brand ON products(brand);
CREATE INDEX IF NOT EXISTS idx_products_source ON products(source);
CREATE INDEX IF NOT EXISTS idx_products_price ON products(price);

CREATE TABLE IF NOT EXISTS query_logs (
    id             BIGSERIAL PRIMARY KEY,
    session_id     TEXT NOT NULL,
    query          TEXT NOT NULL,
    intent         TEXT NOT NULL,
    confidence     DOUBLE PRECISION NOT NULL,
    route          TEXT NOT NULL,
    latency_ms     DOUBLE PRECISION NOT NULL,
    low_confidence BOOLEAN NOT NULL DEFAULT FALSE,
    created_at     TIMESTAMPTZ DEFAULT now()
);

CREATE INDEX IF NOT EXISTS idx_query_logs_created_at ON query_logs(created_at);
CREATE INDEX IF NOT EXISTS idx_query_logs_intent ON query_logs(intent);
CREATE INDEX IF NOT EXISTS idx_query_logs_session_id ON query_logs(session_id);

CREATE TABLE IF NOT EXISTS feedback_labels (
    id         BIGSERIAL PRIMARY KEY,
    query      TEXT NOT NULL UNIQUE,
    label      TEXT NOT NULL CHECK (label IN ('search', 'info')),
    source     TEXT NOT NULL DEFAULT 'api_feedback',
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS idx_feedback_labels_label ON feedback_labels(label);
CREATE INDEX IF NOT EXISTS idx_feedback_labels_updated_at ON feedback_labels(updated_at);
