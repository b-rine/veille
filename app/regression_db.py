import json

from psycopg2.extras import Json

from app.db import get_conn


def insert_regression_prediction(
    features: dict, prediction: float, uncertainty: float, latency_ms: float
) -> None:
    with get_conn() as conn:
        if conn is None:
            return
        with conn.cursor() as cur:
            cur.execute(
                """INSERT INTO regression_predictions
                   (features, prediction, uncertainty, latency_ms)
                   VALUES (%s, %s, %s, %s)""",
                (Json(features), prediction, uncertainty, latency_ms),
            )


def fetch_recent_regression_predictions(window: int) -> list[dict]:
    with get_conn() as conn:
        if conn is None:
            return []
        with conn.cursor() as cur:
            cur.execute(
                "SELECT features, prediction FROM regression_predictions ORDER BY ts DESC LIMIT %s",
                (window,),
            )
            rows = []
            for features, prediction in cur.fetchall():
                row = dict(features)
                row["prediction"] = prediction
                rows.append(row)
            return rows


def fetch_regression_reference_samples() -> list[dict]:
    with get_conn() as conn:
        if conn is None:
            return []
        with conn.cursor() as cur:
            cur.execute("SELECT features FROM regression_reference_samples")
            return [dict(features) for (features,) in cur.fetchall()]


def fetch_regression_reference_targets() -> list[float]:
    with get_conn() as conn:
        if conn is None:
            return []
        with conn.cursor() as cur:
            cur.execute("SELECT target FROM regression_reference_samples")
            return [target for (target,) in cur.fetchall()]


def seed_regression_reference_if_empty():
    from app.config import ACTIVE_MODEL, get_config

    if ACTIVE_MODEL != "diabetes":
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
            cur.execute("SELECT COUNT(*) FROM regression_reference_samples")
            if cur.fetchone()[0] > 0:
                return
            from sklearn.datasets import load_diabetes

            diabetes = load_diabetes()
            feature_names = get_config().feature_names
            rows = [
                (
                    Json(dict(zip(feature_names, map(float, row), strict=False))),
                    float(target),
                )
                for row, target in zip(diabetes.data, diabetes.target, strict=False)
            ]
            cur.executemany(
                "INSERT INTO regression_reference_samples (features, target) VALUES (%s, %s)",
                rows,
            )
            print(f"Seeded {len(diabetes.data)} diabetes reference samples")
