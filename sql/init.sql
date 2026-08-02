CREATE TABLE IF NOT EXISTS predictions (
    id          SERIAL PRIMARY KEY,
    ts          TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    sepal_length FLOAT NOT NULL,
    sepal_width  FLOAT NOT NULL,
    petal_length FLOAT NOT NULL,
    petal_width  FLOAT NOT NULL,
    prediction  INTEGER NOT NULL,
    confidence  FLOAT NOT NULL,
    latency_ms  FLOAT NOT NULL
);

CREATE TABLE IF NOT EXISTS reference_samples (
    id           SERIAL PRIMARY KEY,
    sepal_length FLOAT NOT NULL,
    sepal_width  FLOAT NOT NULL,
    petal_length FLOAT NOT NULL,
    petal_width  FLOAT NOT NULL,
    label        INTEGER NOT NULL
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
