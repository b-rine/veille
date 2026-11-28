CREATE TABLE IF NOT EXISTS predictions (
    id               SERIAL PRIMARY KEY,
    ts               TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    features         JSONB NOT NULL,
    prediction       INTEGER NOT NULL,
    prediction_label TEXT NOT NULL,
    confidence       FLOAT NOT NULL,
    latency_ms       FLOAT NOT NULL
);

CREATE TABLE IF NOT EXISTS reference_samples (
    id       SERIAL PRIMARY KEY,
    features JSONB NOT NULL,
    label    INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS alerts (
    id          SERIAL PRIMARY KEY,
    ts          TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    alert_type  TEXT NOT NULL,
    feature_name TEXT,
    drift_score FLOAT NOT NULL,
    threshold   FLOAT NOT NULL
);

-- One row per metric per drift-detector cycle (chi-squared p-value/stat,
-- KS statistic per feature), regardless of whether it breached a threshold.
-- Unlike `alerts`, this is written every cycle so dashboard panels can show
-- a continuous trend instead of only the moments an alert fired.
CREATE TABLE IF NOT EXISTS drift_scores (
    id          SERIAL PRIMARY KEY,
    ts          TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    metric_name TEXT NOT NULL,
    score       FLOAT NOT NULL
);

-- Object detection: one row per prediction request (image), with the
-- resulting detections in a separate one-to-many table.
CREATE TABLE IF NOT EXISTS detection_requests (
    id              SERIAL PRIMARY KEY,
    ts              TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    detection_count INTEGER NOT NULL,
    latency_ms      FLOAT NOT NULL
);

CREATE TABLE IF NOT EXISTS detections (
    id          SERIAL PRIMARY KEY,
    request_id  INTEGER NOT NULL REFERENCES detection_requests(id) ON DELETE CASCADE,
    class_name  TEXT NOT NULL,
    confidence  FLOAT NOT NULL,
    bbox_x1     FLOAT NOT NULL,
    bbox_y1     FLOAT NOT NULL,
    bbox_x2     FLOAT NOT NULL,
    bbox_y2     FLOAT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_detections_request_id ON detections(request_id);

-- Reference distribution for the vision adapter's drift checks: computed
-- once (at seed time) by running the detector over the two sample images
-- bundled with the ultralytics package, mirroring how the tabular
-- adapter's reference_samples table captures a baseline distribution.
CREATE TABLE IF NOT EXISTS reference_detections (
    id          SERIAL PRIMARY KEY,
    image_name  TEXT NOT NULL,
    class_name  TEXT NOT NULL,
    confidence  FLOAT NOT NULL
);

-- Tabular regression: mirrors predictions/reference_samples' shape, but
-- with a continuous FLOAT target instead of an INTEGER class label.
CREATE TABLE IF NOT EXISTS regression_predictions (
    id          SERIAL PRIMARY KEY,
    ts          TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    features    JSONB NOT NULL,
    prediction  FLOAT NOT NULL,
    uncertainty FLOAT NOT NULL,
    latency_ms  FLOAT NOT NULL
);

CREATE TABLE IF NOT EXISTS regression_reference_samples (
    id       SERIAL PRIMARY KEY,
    features JSONB NOT NULL,
    target   FLOAT NOT NULL
);

-- Embeddings for vision drift detection: one whole-image embedding per
-- request (computed in app-vision, where torch is already loaded for
-- YOLO), plus a reference set computed once from the same bundled images
-- reference_detections already seeds from. drift-vision reads these
-- without ever needing torch itself.
CREATE TABLE IF NOT EXISTS detection_embeddings (
    request_id INTEGER PRIMARY KEY REFERENCES detection_requests(id) ON DELETE CASCADE,
    embedding   FLOAT[] NOT NULL
);

CREATE TABLE IF NOT EXISTS reference_embeddings (
    id          SERIAL PRIMARY KEY,
    image_name  TEXT NOT NULL,
    embedding   FLOAT[] NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_predictions_ts ON predictions(ts);

CREATE TABLE IF NOT EXISTS simulation_phases (
    id           SERIAL PRIMARY KEY,
    phase        TEXT NOT NULL CHECK (phase IN ('normal', 'shifted')),
    started_at   TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    heartbeat_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    ended_at     TIMESTAMPTZ
);

CREATE INDEX IF NOT EXISTS idx_simulation_phases_started_at ON simulation_phases(started_at);
CREATE UNIQUE INDEX IF NOT EXISTS uq_simulation_phases_open
    ON simulation_phases ((ended_at IS NULL)) WHERE ended_at IS NULL;

DO $$
BEGIN
    IF NOT EXISTS (SELECT FROM pg_roles WHERE rolname = 'veille_grafana') THEN
        CREATE ROLE veille_grafana NOLOGIN CONNECTION LIMIT 5;
    END IF;
    EXECUTE format('GRANT CONNECT ON DATABASE %I TO veille_grafana', current_database());
    EXECUTE format('REVOKE TEMPORARY ON DATABASE %I FROM PUBLIC', current_database());
END
$$;

ALTER ROLE veille_grafana SET statement_timeout = '5s';
REVOKE CREATE ON SCHEMA public FROM PUBLIC;
GRANT USAGE ON SCHEMA public TO veille_grafana;
GRANT SELECT ON predictions, alerts, drift_scores, simulation_phases TO veille_grafana;
