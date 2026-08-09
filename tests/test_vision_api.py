from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient

from app.vision_main import app
from app.vision_model import Detection


@pytest.fixture
def client():
    with (
        patch("app.vision_main.vision_db.seed_reference_detections_if_empty"),
        patch("app.vision_main.vision_db.seed_reference_embeddings_if_empty"),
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
    with (
        patch("app.vision_main.detect", return_value=fake_detections),
        patch("app.vision_main.embed", return_value=[0.1, 0.2, 0.3]),
    ):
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
    with (
        patch("app.vision_main.detect", return_value=[]),
        patch("app.vision_main.embed", return_value=[0.1, 0.2, 0.3]),
    ):
        resp = client.post(
            "/predict", files={"file": ("test.jpg", b"fake image bytes", "image/jpeg")}
        )
    assert resp.status_code == 200
    assert resp.json()["detections"] == []


def test_predict_persists_embedding_when_request_id_present(client):
    with (
        patch("app.vision_main.detect", return_value=[]),
        patch("app.vision_main.embed", return_value=[0.1, 0.2, 0.3]),
        patch("app.vision_main.vision_db.insert_detection_request", return_value=42),
        patch("app.vision_main.vision_db.insert_detection_embedding") as mock_insert,
    ):
        client.post(
            "/predict", files={"file": ("test.jpg", b"fake image bytes", "image/jpeg")}
        )
    mock_insert.assert_called_once_with(42, [0.1, 0.2, 0.3])


def test_predict_skips_embedding_insert_when_no_request_id(client):
    with (
        patch("app.vision_main.detect", return_value=[]),
        patch("app.vision_main.embed", return_value=[0.1, 0.2, 0.3]),
        patch("app.vision_main.vision_db.insert_detection_request", return_value=None),
        patch("app.vision_main.vision_db.insert_detection_embedding") as mock_insert,
    ):
        client.post(
            "/predict", files={"file": ("test.jpg", b"fake image bytes", "image/jpeg")}
        )
    mock_insert.assert_not_called()


def test_metrics_exposes_detection_counters(client):
    with (
        patch("app.vision_main.detect", return_value=[]),
        patch("app.vision_main.embed", return_value=[0.1, 0.2, 0.3]),
    ):
        client.post("/predict", files={"file": ("test.jpg", b"fake", "image/jpeg")})
    resp = client.get("/metrics")
    assert resp.status_code == 200
    assert "detection_requests_total" in resp.text
    assert "detection_latency_seconds" in resp.text


def test_predict_rate_limited_after_ten_requests_per_minute(client):
    with (
        patch("app.vision_main.detect", return_value=[]),
        patch("app.vision_main.embed", return_value=[0.1, 0.2, 0.3]),
    ):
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
