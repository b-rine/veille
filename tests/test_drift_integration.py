"""Integration tests for check_drift() against a real, seeded Postgres DB —
no mocking of app.db. Requires POSTGRES_DSN (set by CI's postgres service;
run `docker compose up -d postgres` locally with POSTGRES_DSN exported to
run these outside CI).
"""

import os

import pytest

import app.db as db
from drift import detector

pytestmark = pytest.mark.skipif(
    not os.getenv("POSTGRES_DSN"),
    reason="requires POSTGRES_DSN (real Postgres) — set by CI, or run "
    "docker compose up -d postgres locally and export POSTGRES_DSN",
)


@pytest.fixture(scope="module", autouse=True)
def _pool():
    db.init_pool()


@pytest.fixture(autouse=True)
def _clean_state():
    detector._alert_state.clear()
    with db.get_conn() as conn:
        with conn.cursor() as cur:
            cur.execute(
                "TRUNCATE predictions, reference_samples, alerts, drift_scores, "
                "simulation_phases RESTART IDENTITY"
            )
    yield


def _seed_predictions(prediction: int, count: int, feature_scale: float = 1.0):
    from app.config import get_config

    label = get_config().class_names[prediction]
    for _ in range(count):
        db.insert_prediction(
            features={
                "sepal_length": 5.1 * feature_scale,
                "sepal_width": 3.5 * feature_scale,
                "petal_length": 1.4 * feature_scale,
                "petal_width": 0.2 * feature_scale,
            },
            prediction=prediction,
            prediction_label=label,
            confidence=0.9,
            latency_ms=5.0,
        )


def test_check_drift_writes_scores_and_alerts_for_real_breach():
    db.seed_reference_if_empty()
    _seed_predictions(prediction=0, count=detector.DRIFT_WINDOW, feature_scale=3.0)

    detector.check_drift()

    with db.get_conn() as conn:
        with conn.cursor() as cur:
            cur.execute(
                "SELECT metric_name, score FROM drift_scores ORDER BY metric_name"
            )
            scores = dict(cur.fetchall())
            cur.execute("SELECT alert_type, feature_name FROM alerts ORDER BY id")
            alerts = cur.fetchall()

    assert set(scores) == {
        "prediction_chi_pvalue",
        "prediction_chi_stat",
        "ks_sepal_length",
        "ks_sepal_width",
        "ks_petal_length",
        "ks_petal_width",
    }
    # all predictions are class 0 -> chi-squared p-value should read as breach
    assert scores["prediction_chi_pvalue"] < detector.DRIFT_CHI_PVALUE
    assert ("prediction_drift", None) in alerts
    assert ("feature_drift", "petal_length") in alerts


def test_check_drift_cooldown_refreshes_row_instead_of_duplicating():
    db.seed_reference_if_empty()
    _seed_predictions(prediction=0, count=detector.DRIFT_WINDOW, feature_scale=3.0)

    detector.check_drift()
    with db.get_conn() as conn:
        with conn.cursor() as cur:
            cur.execute("SELECT COUNT(*) FROM alerts")
            first_count = cur.fetchone()[0]

    # second cycle, same persistent breach, well within the default cooldown
    detector.check_drift()
    with db.get_conn() as conn:
        with conn.cursor() as cur:
            cur.execute("SELECT COUNT(*) FROM alerts")
            second_count = cur.fetchone()[0]

    assert first_count > 0
    assert second_count == first_count
