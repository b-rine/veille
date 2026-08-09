"""Integration tests for app/regression_db.py — no mocking of the DB layer.
Requires POSTGRES_DSN (set by CI's postgres service; run
`docker compose up -d postgres` locally with POSTGRES_DSN exported to
run these outside CI).
"""

import os

import pytest

import app.db as db
import app.regression_db as regression_db
from app import config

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
    with db.get_conn() as conn:
        with conn.cursor() as cur:
            cur.execute(
                "TRUNCATE regression_predictions, regression_reference_samples RESTART IDENTITY"
            )
    yield


@pytest.fixture(autouse=True)
def _active_model_diabetes(monkeypatch):
    monkeypatch.setattr(config, "ACTIVE_MODEL", "diabetes")
    config._config = None
    yield
    config._config = None


def test_insert_and_fetch_prediction_roundtrips_features_dict():
    features = {
        "age": 0.038,
        "sex": 0.05,
        "bmi": 0.062,
        "bp": 0.022,
        "s1": -0.044,
        "s2": -0.035,
        "s3": -0.043,
        "s4": -0.003,
        "s5": 0.02,
        "s6": -0.018,
    }
    regression_db.insert_regression_prediction(
        features=features, prediction=142.5, uncertainty=12.3, latency_ms=4.2
    )

    rows = regression_db.fetch_recent_regression_predictions(window=10)

    assert len(rows) == 1
    row = rows[0]
    assert row["prediction"] == 142.5
    assert row["age"] == 0.038
    assert row["bmi"] == 0.062


def test_seed_regression_reference_if_empty_writes_flattened_features():
    regression_db.seed_regression_reference_if_empty()

    samples = regression_db.fetch_regression_reference_samples()
    targets = regression_db.fetch_regression_reference_targets()

    assert len(samples) == 442  # diabetes dataset size
    assert len(targets) == 442
    assert set(samples[0].keys()) == {
        "age",
        "sex",
        "bmi",
        "bp",
        "s1",
        "s2",
        "s3",
        "s4",
        "s5",
        "s6",
    }


def test_seed_regression_reference_if_empty_is_idempotent():
    regression_db.seed_regression_reference_if_empty()
    regression_db.seed_regression_reference_if_empty()

    samples = regression_db.fetch_regression_reference_samples()
    assert len(samples) == 442


def test_seed_regression_reference_if_empty_skips_for_non_diabetes_model(monkeypatch):
    monkeypatch.setattr(config, "ACTIVE_MODEL", "some-other-model")

    regression_db.seed_regression_reference_if_empty()

    samples = regression_db.fetch_regression_reference_samples()
    assert samples == []
