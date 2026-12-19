-- Autonomous Payment Dispute & Chargeback Resolution Engine
-- Initial PostgreSQL schema (idempotent; also ensured on app startup).
-- Note: LangGraph PostgresSaver creates its own checkpoint tables via saver.setup().

CREATE TABLE IF NOT EXISTS disputes (
    dispute_id      VARCHAR(64) PRIMARY KEY,
    status          VARCHAR(32) NOT NULL,
    amount          NUMERIC(12, 2) NOT NULL,
    currency        VARCHAR(8) NOT NULL DEFAULT 'USD',
    transaction_id  VARCHAR(64) NOT NULL,
    customer_id     VARCHAR(64) NOT NULL,
    snapshot        JSONB NOT NULL,
    created_at      TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at      TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_disputes_status ON disputes (status);
CREATE INDEX IF NOT EXISTS idx_disputes_updated_at ON disputes (updated_at DESC);

CREATE TABLE IF NOT EXISTS hitl_resumes (
    dispute_id      VARCHAR(64) PRIMARY KEY,
    action          VARCHAR(32) NOT NULL,
    actor           VARCHAR(128) NOT NULL,
    channel         VARCHAR(32) NOT NULL,
    claimed_at      TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS audit_logs (
    sequence        BIGSERIAL PRIMARY KEY,
    timestamp       TEXT NOT NULL,
    dispute_id      VARCHAR(64) NOT NULL,
    event_type      VARCHAR(32) NOT NULL,
    actor           VARCHAR(128) NOT NULL,
    node            VARCHAR(64) NOT NULL,
    details         JSONB NOT NULL DEFAULT '{}'::jsonb,
    prev_hash       CHAR(64) NOT NULL,
    entry_hash      CHAR(64) NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_audit_logs_dispute_id ON audit_logs (dispute_id, sequence);

CREATE TABLE IF NOT EXISTS circuit_breaker_events (
    id              BIGSERIAL PRIMARY KEY,
    dispute_id      VARCHAR(64) NOT NULL,
    amount_usd      NUMERIC(12, 2) NOT NULL,
    recorded_at     TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_cb_events_recorded_at ON circuit_breaker_events (recorded_at DESC);

CREATE TABLE IF NOT EXISTS system_metrics (
    metric_key      VARCHAR(64) PRIMARY KEY,
    int_value       BIGINT NOT NULL DEFAULT 0,
    updated_at      TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

INSERT INTO system_metrics (metric_key, int_value)
VALUES ('timeout_escalations', 0)
ON CONFLICT (metric_key) DO NOTHING;
