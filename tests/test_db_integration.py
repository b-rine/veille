"""Integration tests for app/db.py's JSONB features round-trip — no
mocking. Requires POSTGRES_DSN (set by CI's postgres service; run
`docker compose up -d postgres` locally with POSTGRES_DSN exported to
run these outside CI).
"""

import os

import pytest

import app.db as db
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
                "TRUNCATE predictions, reference_samples, alerts, drift_scores RESTART IDENTITY"
            )
    yield


def test_insert_and_fetch_prediction_roundtrips_features_dict():
    features = {
        "sepal_length": 5.1,
        "sepal_width": 3.5,
        "petal_length": 1.4,
        "petal_width": 0.2,
    }
    db.insert_prediction(
        features=features,
        prediction=0,
        prediction_label="setosa",
        confidence=0.97,
        latency_ms=4.2,
    )

    rows = db.fetch_recent_predictions(window=10)

    assert len(rows) == 1
    row = rows[0]
    assert row["prediction"] == 0
    assert row["sepal_length"] == 5.1
    assert row["sepal_width"] == 3.5
    assert row["petal_length"] == 1.4
    assert row["petal_width"] == 0.2


def test_seed_reference_if_empty_writes_flattened_features():
    db.seed_reference_if_empty()

    rows = db.fetch_reference_samples()

    assert len(rows) == 150  # Iris dataset size
    assert set(rows[0].keys()) == {
        "sepal_length",
        "sepal_width",
        "petal_length",
        "petal_width",
    }


def test_seed_reference_if_empty_is_idempotent():
    db.seed_reference_if_empty()
    db.seed_reference_if_empty()

    rows = db.fetch_reference_samples()

    assert len(rows) == 150


def test_seed_reference_if_empty_skips_for_non_iris_model(monkeypatch):
    monkeypatch.setattr(config, "ACTIVE_MODEL", "some-other-model")

    db.seed_reference_if_empty()

    rows = db.fetch_reference_samples()
    assert rows == []
