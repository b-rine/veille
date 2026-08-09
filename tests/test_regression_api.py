from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient

from app.regression_main import app
from app.regression_schemas import RegressionPredictResponse

DIABETES_SAMPLE = {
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


@pytest.fixture(autouse=True)
def _active_model_diabetes(monkeypatch):
    from app import config as config_module

    monkeypatch.setattr(config_module, "ACTIVE_MODEL", "diabetes")
    config_module._config = None
    yield
    config_module._config = None


@pytest.fixture
def client():
    # warm_up() and seed_regression_reference_if_empty() are patched out so
    # these API-layer tests don't need a real model.pkl loaded or real
    # Postgres — the task_type mismatch case is already covered at the
    # correct layer by test_regression_model.py, mirroring how
    # tests/test_model.py (not test_api.py) covers it for tabular
    # classification.
    with (
        patch("app.regression_main.regression_model.warm_up"),
        patch("app.regression_main.regression_db.seed_regression_reference_if_empty"),
    ):
        with TestClient(app) as c:
            yield c


@pytest.fixture(autouse=True)
def _reset_rate_limiter():
    from app.regression_main import limiter

    limiter.reset()
    yield


def test_health(client):
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json() == {"status": "ok"}


def test_predict_valid(client):
    fake_result = RegressionPredictResponse(prediction=142.5, uncertainty=12.3)
    with patch(
        "app.regression_main.regression_model.predict", return_value=fake_result
    ):
        resp = client.post("/predict", json=DIABETES_SAMPLE)
    assert resp.status_code == 200
    assert resp.json() == {"prediction": 142.5, "uncertainty": 12.3}


def test_predict_missing_field_rejected(client):
    sample = dict(DIABETES_SAMPLE)
    del sample["bmi"]
    resp = client.post("/predict", json=sample)
    assert resp.status_code == 422


def test_predict_extra_feature_rejected(client):
    sample = dict(DIABETES_SAMPLE)
    sample["bonus_feature"] = 1.0
    resp = client.post("/predict", json=sample)
    assert resp.status_code == 422


def test_metrics_exposes_regression_counters(client):
    fake_result = RegressionPredictResponse(prediction=142.5, uncertainty=12.3)
    with patch(
        "app.regression_main.regression_model.predict", return_value=fake_result
    ):
        client.post("/predict", json=DIABETES_SAMPLE)
    resp = client.get("/metrics")
    assert resp.status_code == 200
    assert "regression_requests_total" in resp.text
    assert "regression_latency_seconds" in resp.text


def test_predict_rate_limited_after_thirty_requests_per_minute(client):
    fake_result = RegressionPredictResponse(prediction=142.5, uncertainty=12.3)
    with patch(
        "app.regression_main.regression_model.predict", return_value=fake_result
    ):
        for _ in range(30):
            resp = client.post("/predict", json=DIABETES_SAMPLE)
            assert resp.status_code == 200
        resp = client.post("/predict", json=DIABETES_SAMPLE)
    assert resp.status_code == 429
