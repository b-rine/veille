from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient

from app.vision_main import app
from app.vision_model import Detection


@pytest.fixture
def client():
    # seed_reference_detections_if_empty() runs unconditionally in the app's
    # lifespan; when POSTGRES_DSN is set (e.g. in CI) it queries real
    # Postgres and, finding reference_detections empty, imports ultralytics
    # to seed it. These are API-layer unit tests with detect() mocked
    # per-test -- they shouldn't need ultralytics installed or real seeding.
    #
    # require_task_type() is also patched out here: it reads the real
    # ACTIVE_MODEL/config for whatever process runs the test suite, which is
    # "iris" (tabular_classification) by default -- these API-layer tests
    # shouldn't depend on the process-wide ACTIVE_MODEL actually being a
    # vision model. The mismatch behavior itself is covered separately by
    # test_lifespan_fails_fast_on_task_type_mismatch below, which builds its
    # own TestClient rather than using this fixture.
    with (
        patch("app.vision_main.vision_db.seed_reference_detections_if_empty"),
        patch("app.vision_main.require_task_type"),
    ):
        with TestClient(app) as c:
            yield c


@pytest.fixture(autouse=True)
def _reset_rate_limiter():
    from app.vision_main import limiter

    limiter.reset()
    yield


def test_health(client):
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json() == {"status": "ok"}


def test_predict_returns_detections(client):
    fake_detections = [Detection("person", 0.92, [10.0, 20.0, 100.0, 200.0])]
    with patch("app.vision_main.detect", return_value=fake_detections):
        resp = client.post(
            "/predict", files={"file": ("test.jpg", b"fake image bytes", "image/jpeg")}
        )
    assert resp.status_code == 200
    body = resp.json()
    assert body["detections"] == [
        {"class_name": "person", "confidence": 0.92, "bbox": [10.0, 20.0, 100.0, 200.0]}
    ]
    assert "latency_ms" in body


def test_predict_no_detections_returns_empty_list(client):
    with patch("app.vision_main.detect", return_value=[]):
        resp = client.post(
            "/predict", files={"file": ("test.jpg", b"fake image bytes", "image/jpeg")}
        )
    assert resp.status_code == 200
    assert resp.json()["detections"] == []


def test_metrics_exposes_detection_counters(client):
    with patch("app.vision_main.detect", return_value=[]):
        client.post("/predict", files={"file": ("test.jpg", b"fake", "image/jpeg")})
    resp = client.get("/metrics")
    assert resp.status_code == 200
    assert "detection_requests_total" in resp.text
    assert "detection_latency_seconds" in resp.text


def test_predict_rate_limited_after_ten_requests_per_minute(client):
    with patch("app.vision_main.detect", return_value=[]):
        for _ in range(10):
            resp = client.post(
                "/predict", files={"file": ("test.jpg", b"fake", "image/jpeg")}
            )
            assert resp.status_code == 200
        resp = client.post(
            "/predict", files={"file": ("test.jpg", b"fake", "image/jpeg")}
        )
    assert resp.status_code == 429


def test_lifespan_fails_fast_on_task_type_mismatch():
    with patch(
        "app.vision_main.require_task_type", side_effect=RuntimeError("mismatch")
    ):
        with pytest.raises(RuntimeError, match="mismatch"):
            with TestClient(app):
                pass
