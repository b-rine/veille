"""Integration tests for app/vision_db.py — no mocking of the DB layer.
Requires POSTGRES_DSN. Does NOT require ultralytics/torch — the
detect-from-bundled-images path (seed_reference_detections_if_empty) is
covered separately in tests/test_vision_real_inference.py.
"""

import os

import pytest

import app.db as db
import app.vision_db as vision_db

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
                "TRUNCATE detection_requests, detections, reference_detections, "
                "detection_embeddings, reference_embeddings RESTART IDENTITY CASCADE"
            )
    yield


class _FakeDetection:
    def __init__(self, class_name, confidence, bbox):
        self.class_name = class_name
        self.confidence = confidence
        self.bbox = bbox


def test_insert_and_fetch_detection_request_roundtrips():
    detections = [
        _FakeDetection("person", 0.92, [10.0, 20.0, 100.0, 200.0]),
        _FakeDetection("dog", 0.81, [5.0, 5.0, 50.0, 50.0]),
    ]
    vision_db.insert_detection_request(detections, detection_count=2, latency_ms=143.2)

    stats = vision_db.fetch_recent_detection_stats(window=10)

    assert len(stats) == 1
    assert stats[0]["detection_count"] == 2
    assert sorted(stats[0]["class_names"]) == ["dog", "person"]
    assert sorted(stats[0]["confidences"]) == [0.81, 0.92]


def test_fetch_reference_detection_stats_empty_by_default():
    stats = vision_db.fetch_reference_detection_stats()

    assert stats == {
        "detection_counts_by_image": {},
        "confidences": [],
        "class_names": [],
    }


def test_insert_detection_request_returns_request_id():
    detections = [_FakeDetection("person", 0.92, [10.0, 20.0, 100.0, 200.0])]

    request_id = vision_db.insert_detection_request(
        detections, detection_count=1, latency_ms=50.0
    )

    assert isinstance(request_id, int)


def test_insert_and_fetch_embedding_roundtrips():
    detections = [_FakeDetection("person", 0.92, [10.0, 20.0, 100.0, 200.0])]
    request_id = vision_db.insert_detection_request(
        detections, detection_count=1, latency_ms=50.0
    )
    fake_embedding = [0.1, 0.2, 0.3]

    vision_db.insert_detection_embedding(request_id, fake_embedding)

    recent = vision_db.fetch_recent_embeddings(window=10)

    assert recent == [fake_embedding]


def test_fetch_reference_embeddings_empty_by_default():
    embeddings = vision_db.fetch_reference_embeddings()

    assert embeddings == []
