import json
import os
import time
from contextlib import contextmanager

import psycopg2
import psycopg2.pool
from psycopg2.extras import Json

_pool = None


def init_pool(retries: int = 10, delay: float = 1.5):
    global _pool
    dsn = os.getenv("POSTGRES_DSN")
    if not dsn:
        return
    for attempt in range(1, retries + 1):
        try:
            _pool = psycopg2.pool.ThreadedConnectionPool(minconn=1, maxconn=5, dsn=dsn)
            print("Connected to Postgres")
            return
        except psycopg2.OperationalError:
            if attempt == retries:
                raise
            print(
                f"Postgres not ready (attempt {attempt}/{retries}), retrying in {delay}s..."
            )
            time.sleep(delay)


@contextmanager
def get_conn():
    if _pool is None:
        yield None
        return
    conn = _pool.getconn()
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        _pool.putconn(conn)


def insert_prediction(
    features: dict,
    prediction: int,
    prediction_label: str,
    confidence: float,
    latency_ms: float,
):
    with get_conn() as conn:
        if conn is None:
            return
        with conn.cursor() as cur:
            cur.execute(
                """INSERT INTO predictions
                   (features, prediction, prediction_label, confidence, latency_ms)
                   VALUES (%s, %s, %s, %s, %s)""",
                (Json(features), prediction, prediction_label, confidence, latency_ms),
            )


def fetch_recent_predictions(window: int) -> list[dict]:
    with get_conn() as conn:
        if conn is None:
            return []
        with conn.cursor() as cur:
            cur.execute(
                "SELECT features, prediction FROM predictions ORDER BY ts DESC LIMIT %s",
                (window,),
            )
            rows = []
            for features, prediction in cur.fetchall():
                row = dict(features)
                row["prediction"] = prediction
                rows.append(row)
            return rows


def fetch_reference_samples() -> list[dict]:
    with get_conn() as conn:
        if conn is None:
            return []
        with conn.cursor() as cur:
            cur.execute("SELECT features FROM reference_samples")
            return [dict(features) for (features,) in cur.fetchall()]


def insert_alert(
    alert_type: str, feature_name: str | None, drift_score: float, threshold: float
) -> int | None:
    with get_conn() as conn:
        if conn is None:
            return None
        with conn.cursor() as cur:
            cur.execute(
                """INSERT INTO alerts (alert_type, feature_name, drift_score, threshold)
                   VALUES (%s, %s, %s, %s) RETURNING id""",
                (alert_type, feature_name, drift_score, threshold),
            )
            return cur.fetchone()[0]


def touch_alert(alert_id: int, drift_score: float):
    with get_conn() as conn:
        if conn is None:
            return
        with conn.cursor() as cur:
            cur.execute(
                "UPDATE alerts SET ts = NOW(), drift_score = %s WHERE id = %s",
                (drift_score, alert_id),
            )


def insert_drift_scores(scores: dict[str, float]):
    with get_conn() as conn:
        if conn is None:
            return
        with conn.cursor() as cur:
            cur.executemany(
                "INSERT INTO drift_scores (metric_name, score) VALUES (%s, %s)",
                list(scores.items()),
            )


def prune_drift_scores(retention_days: int):
    with get_conn() as conn:
        if conn is None:
            return
        with conn.cursor() as cur:
            cur.execute(
                "DELETE FROM drift_scores WHERE ts < NOW() - (%s * INTERVAL '1 day')",
                (retention_days,),
            )


def seed_reference_if_empty():
    from app.config import ACTIVE_MODEL, get_config

    if ACTIVE_MODEL != "iris":
        print(
            json.dumps(
                {
                    "event": "skip_seed",
                    "reason": f"no built-in reference dataset for model {ACTIVE_MODEL!r}",
                }
            )
        )
        return

    with get_conn() as conn:
        if conn is None:
            return
        with conn.cursor() as cur:
            cur.execute("SELECT COUNT(*) FROM reference_samples")
            if cur.fetchone()[0] > 0:
                return
            from sklearn.datasets import load_iris

            iris = load_iris()
            feature_names = get_config().feature_names
            rows = [
                (
                    Json(dict(zip(feature_names, map(float, row), strict=False))),
                    int(label),
                )
                for row, label in zip(iris.data, iris.target, strict=False)
            ]
            cur.executemany(
                "INSERT INTO reference_samples (features, label) VALUES (%s, %s)",
                rows,
            )
            print(f"Seeded {len(iris.data)} Iris reference samples")
