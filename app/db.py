import json
import logging
import os
import time
from contextlib import contextmanager

import psycopg2
import psycopg2.pool
from psycopg2.extras import Json

logger = logging.getLogger(__name__)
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


def fetch_recent_predictions(
    window: int, max_age_hours: int | None = None
) -> list[dict]:
    from app.config import get_config

    with get_conn() as conn:
        if conn is None:
            return []
        with conn.cursor() as cur:
            config = get_config()
            query = """SELECT features, prediction FROM predictions
                       WHERE prediction >= 0
                         AND prediction_label = (%s::jsonb ->> prediction)
                         AND features ?& %s
                         AND CASE WHEN jsonb_typeof(features) = 'object'
                                  THEN features - %s::text[] = '{}'::jsonb END"""
            params = [
                Json(config.class_names),
                config.feature_names,
                config.feature_names,
            ]
            if max_age_hours is not None:
                query += " AND ts >= NOW() - (%s * INTERVAL '1 hour')"
                params.append(max_age_hours)
            cur.execute(query + " ORDER BY ts DESC LIMIT %s", [*params, window])
            rows = []
            for features, prediction in cur.fetchall():
                row = dict(features)
                row["prediction"] = prediction
                rows.append(row)
            return rows


def prune_predictions(retention_hours: int):
    with get_conn() as conn:
        if conn is None:
            return
        with conn.cursor() as cur:
            cur.execute(
                "DELETE FROM predictions WHERE ts < NOW() - (%s * INTERVAL '1 hour')",
                (retention_hours,),
            )

    try:
        with get_conn() as conn:
            if conn is not None:
                with conn.cursor() as cur:
                    cur.execute(
                        "DELETE FROM simulation_phases "
                        "WHERE COALESCE(ended_at, heartbeat_at) < NOW() - (%s * INTERVAL '1 hour')",
                        (retention_hours,),
                    )
    except psycopg2.Error:
        logger.exception("Failed to prune simulation_phases")


def fetch_reference_samples() -> list[tuple[dict, int]]:
    with get_conn() as conn:
        if conn is None:
            return []
        with conn.cursor() as cur:
            cur.execute("SELECT features, label FROM reference_samples")
            return cur.fetchall()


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


class PhaseLockHeld(RuntimeError):
    pass


class PhaseRecorder:
    LOCK_KEY = 0x5645494C4C45

    def __init__(self, dsn: str):
        self.dsn = dsn
        self.conn = None
        self.current_id = None
        self.current_phase = None

    def connect(self):
        self.close()
        conn = psycopg2.connect(
            self.dsn,
            connect_timeout=5,
            keepalives_idle=30,
            keepalives_interval=10,
            keepalives_count=3,
            options="-c statement_timeout=5s -c lock_timeout=5s",
        )
        try:
            conn.autocommit = True
            with conn.cursor() as cur:
                cur.execute("SELECT pg_try_advisory_lock(%s)", (self.LOCK_KEY,))
                if not cur.fetchone()[0]:
                    raise PhaseLockHeld(
                        "Another simulator holds the phase recorder lock"
                    )
                cur.execute(
                    "UPDATE simulation_phases SET ended_at = heartbeat_at WHERE ended_at IS NULL"
                )
            conn.autocommit = False
        except BaseException:
            conn.close()
            raise
        self.conn = conn

    def close(self):
        if self.conn is not None:
            self.conn.close()
            self.conn = None
        self.current_id = None
        self.current_phase = None

    def set_phase(self, phase: str):
        if self.conn is None:
            self.connect()
        with self.conn, self.conn.cursor() as cur:
            cur.execute(
                "UPDATE simulation_phases SET ended_at = NOW() WHERE ended_at IS NULL"
            )
            cur.execute(
                "INSERT INTO simulation_phases (phase) VALUES (%s) RETURNING id",
                (phase,),
            )
            phase_id = cur.fetchone()[0]
        self.current_id = phase_id
        self.current_phase = phase

    def heartbeat(self, phase: str):
        if self.current_phase == phase:
            with self.conn, self.conn.cursor() as cur:
                cur.execute(
                    "UPDATE simulation_phases SET heartbeat_at = NOW() "
                    "WHERE id = %s AND ended_at IS NULL",
                    (self.current_id,),
                )
                if cur.rowcount:
                    return
        self.set_phase(phase)
