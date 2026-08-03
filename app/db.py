import os
import time
from contextlib import contextmanager

import psycopg2
import psycopg2.pool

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
    sepal_length,
    sepal_width,
    petal_length,
    petal_width,
    prediction,
    confidence,
    latency_ms,
):
    with get_conn() as conn:
        if conn is None:
            return
        with conn.cursor() as cur:
            cur.execute(
                """INSERT INTO predictions
                   (sepal_length, sepal_width, petal_length, petal_width, prediction, confidence, latency_ms)
                   VALUES (%s, %s, %s, %s, %s, %s, %s)""",
                (
                    sepal_length,
                    sepal_width,
                    petal_length,
                    petal_width,
                    prediction,
                    confidence,
                    latency_ms,
                ),
            )


def fetch_recent_predictions(window: int) -> list[dict]:
    with get_conn() as conn:
        if conn is None:
            return []
        with conn.cursor() as cur:
            cur.execute(
                """SELECT sepal_length, sepal_width, petal_length, petal_width, prediction
                   FROM predictions ORDER BY ts DESC LIMIT %s""",
                (window,),
            )
            cols = [
                "sepal_length",
                "sepal_width",
                "petal_length",
                "petal_width",
                "prediction",
            ]
            return [dict(zip(cols, row, strict=False)) for row in cur.fetchall()]


def fetch_reference_samples() -> list[dict]:
    with get_conn() as conn:
        if conn is None:
            return []
        with conn.cursor() as cur:
            cur.execute(
                "SELECT sepal_length, sepal_width, petal_length, petal_width FROM reference_samples"
            )
            cols = ["sepal_length", "sepal_width", "petal_length", "petal_width"]
            return [dict(zip(cols, row, strict=False)) for row in cur.fetchall()]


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
    with get_conn() as conn:
        if conn is None:
            return
        with conn.cursor() as cur:
            cur.execute("SELECT COUNT(*) FROM reference_samples")
            if cur.fetchone()[0] > 0:
                return
            from sklearn.datasets import load_iris

            iris = load_iris()
            cur.executemany(
                """INSERT INTO reference_samples (sepal_length, sepal_width, petal_length, petal_width, label)
                   VALUES (%s, %s, %s, %s, %s)""",
                [
                    (*map(float, row), int(label))
                    for row, label in zip(iris.data, iris.target, strict=False)
                ],
            )
            print(f"Seeded {len(iris.data)} Iris reference samples")
