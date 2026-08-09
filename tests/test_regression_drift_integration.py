"""Integration tests for check_drift() against a real, seeded Postgres DB —
no mocking of app.db/app.regression_db. Requires POSTGRES_DSN (set by CI's
postgres service; run `docker compose up -d postgres` locally with
POSTGRES_DSN exported to run these outside CI).
"""

import os

import pytest

import app.db as db
import app.regression_db as regression_db
from app import config
from drift import regression_detector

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
    regression_detector._alert_state.clear()
    with db.get_conn() as conn:
        with conn.cursor() as cur:
            cur.execute(
                "TRUNCATE regression_predictions, regression_reference_samples, alerts, drift_scores RESTART IDENTITY"
            )
    yield


@pytest.fixture(autouse=True)
def _active_model_diabetes(monkeypatch):
    monkeypatch.setattr(config, "ACTIVE_MODEL", "diabetes")
    config._config = None
    yield
    config._config = None


def _seed_predictions(prediction: float, count: int, feature_scale: float = 1.0):
    for _ in range(count):
        regression_db.insert_regression_prediction(
            features={
                "age": 0.038 * feature_scale,
                "sex": 0.05 * feature_scale,
                "bmi": 0.062 * feature_scale,
                "bp": 0.022 * feature_scale,
                "s1": -0.044 * feature_scale,
                "s2": -0.035 * feature_scale,
                "s3": -0.043 * feature_scale,
                "s4": -0.003 * feature_scale,
                "s5": 0.02 * feature_scale,
                "s6": -0.018 * feature_scale,
            },
            prediction=prediction,
            uncertainty=5.0,
            latency_ms=4.0,
        )


def test_check_drift_writes_scores_and_alerts_for_real_breach():
    regression_db.seed_regression_reference_if_empty()
    _seed_predictions(
        prediction=900.0, count=regression_detector.DRIFT_WINDOW, feature_scale=3.0
    )

    regression_detector.check_drift()

    with db.get_conn() as conn:
        with conn.cursor() as cur:
            cur.execute(
                "SELECT metric_name, score FROM drift_scores ORDER BY metric_name"
            )
            scores = dict(cur.fetchall())
            cur.execute("SELECT alert_type, feature_name FROM alerts ORDER BY id")
            alerts = cur.fetchall()

    assert set(scores) == {
        "ks_prediction",
        "ks_age",
        "ks_sex",
        "ks_bmi",
        "ks_bp",
        "ks_s1",
        "ks_s2",
        "ks_s3",
        "ks_s4",
        "ks_s5",
        "ks_s6",
    }
    # target=900 is far outside the diabetes dataset's ~25-346 range -> guaranteed KS breach
    assert scores["ks_prediction"] > regression_detector.DRIFT_KS_THRESHOLD
    assert ("prediction_drift", None) in alerts


def test_check_drift_cooldown_refreshes_row_instead_of_duplicating():
    regression_db.seed_regression_reference_if_empty()
    _seed_predictions(
        prediction=900.0, count=regression_detector.DRIFT_WINDOW, feature_scale=3.0
    )

    regression_detector.check_drift()
    with db.get_conn() as conn:
        with conn.cursor() as cur:
            cur.execute("SELECT COUNT(*) FROM alerts")
            first_count = cur.fetchone()[0]

    regression_detector.check_drift()
    with db.get_conn() as conn:
        with conn.cursor() as cur:
            cur.execute("SELECT COUNT(*) FROM alerts")
            second_count = cur.fetchone()[0]

    assert first_count > 0
    assert second_count == first_count
