from contextlib import ExitStack, contextmanager
from unittest.mock import patch

import pytest

from drift import vision_detector


@pytest.fixture(autouse=True)
def _reset_alert_cooldown():
    vision_detector._alert_state.clear()


_REFERENCE_EMBEDDINGS = [[1.0, 0.0, 0.0], [0.9, 0.1, 0.0]]


@contextmanager
def _patched(recent, reference, recent_embeddings=None, reference_embeddings=None):
    if reference_embeddings is None:
        reference_embeddings = _REFERENCE_EMBEDDINGS
    if recent_embeddings is None:
        recent_embeddings = reference_embeddings
    with ExitStack() as stack:
        stack.enter_context(
            patch(
                "drift.vision_detector.fetch_recent_detection_stats",
                return_value=recent,
            )
        )
        stack.enter_context(
            patch(
                "drift.vision_detector.fetch_reference_detection_stats",
                return_value=reference,
            )
        )
        stack.enter_context(
            patch(
                "drift.vision_detector.fetch_recent_embeddings",
                return_value=recent_embeddings,
            )
        )
        stack.enter_context(
            patch(
                "drift.vision_detector.fetch_reference_embeddings",
                return_value=reference_embeddings,
            )
        )
        mock_alert = stack.enter_context(patch("drift.vision_detector.insert_alert"))
        stack.enter_context(patch("drift.vision_detector.insert_drift_scores"))
        stack.enter_context(patch("drift.vision_detector.prune_drift_scores"))
        mock_touch = stack.enter_context(patch("drift.vision_detector.touch_alert"))
        yield mock_alert, mock_touch


_REFERENCE = {
    "detection_counts_by_image": {"bus.jpg": 6, "zidane.jpg": 3},
    "confidences": [0.9, 0.85, 0.8, 0.75, 0.7, 0.6, 0.5, 0.4, 0.3],
    "class_names": ["person"] * 5 + ["bus"] * 2 + ["tie"] * 2,
}


def test_skip_on_empty_recent():
    with _patched([], _REFERENCE) as (mock_alert, _mock_touch):
        vision_detector.check_drift()
        mock_alert.assert_not_called()


def test_skip_on_empty_reference():
    recent = [{"detection_count": 3, "confidences": [0.9], "class_names": ["person"]}]
    empty_reference = {
        "detection_counts_by_image": {},
        "confidences": [],
        "class_names": [],
    }
    with _patched(recent, empty_reference) as (mock_alert, _mock_touch):
        vision_detector.check_drift()
        mock_alert.assert_not_called()


def test_no_drift_when_similar_to_reference():
    # detection_count alternates between the reference's own two per-image
    # counts (3, 6) -- with only 2 reference images, KS is highly sensitive
    # to sample support, so matching those exact values (rather than e.g.
    # a constant 5) is what keeps this genuinely "similar" in KS terms.
    recent = [
        {
            "detection_count": 3 if i % 2 == 0 else 6,
            "confidences": [0.88, 0.7, 0.6, 0.5, 0.4],
            "class_names": ["person"] * 3 + ["bus", "tie"],
        }
        for i in range(20)
    ]
    with _patched(recent, _REFERENCE) as (mock_alert, _mock_touch):
        vision_detector.check_drift()
        alert_types = [call.args[0] for call in mock_alert.call_args_list]
        assert alert_types == []


def test_detection_count_drift_fires():
    # reference averages ~4.5 detections/image; recent is wildly higher
    recent = [
        {
            "detection_count": 25,
            "confidences": [0.9] * 25,
            "class_names": ["person"] * 25,
        }
        for _ in range(20)
    ]
    with _patched(recent, _REFERENCE) as (mock_alert, _mock_touch):
        vision_detector.check_drift()
        alert_types = [call.args[0] for call in mock_alert.call_args_list]
        assert "detection_count_drift" in alert_types


def test_class_distribution_drift_fires():
    # reference is mostly "person"/"bus"/"tie"; recent is a class the
    # reference never saw at all
    recent = [
        {
            "detection_count": 3,
            "confidences": [0.9, 0.8, 0.7],
            "class_names": ["cat"] * 3,
        }
        for _ in range(20)
    ]
    with _patched(recent, _REFERENCE) as (mock_alert, _mock_touch):
        vision_detector.check_drift()
        alert_types = [call.args[0] for call in mock_alert.call_args_list]
        assert "class_distribution_drift" in alert_types


def test_no_embedding_drift_when_similar_to_reference():
    recent = [
        {"detection_count": 3, "confidences": [0.9], "class_names": ["person"]}
        for _ in range(20)
    ]
    # Alternates between the reference's own two embedding vectors, rather
    # than repeating just one of them -- with only 2 reference images, KS is
    # highly sensitive to sample support (verified: repeating a single
    # matching vector 20 times gives KS=0.5, over threshold, a false
    # positive), the same lesson test_no_drift_when_similar_to_reference
    # above already had to apply for detection_count. Alternating between
    # both reference points matches the reference's own empirical
    # distribution shape and gives KS=0.0 (verified).
    similar_embeddings = [_REFERENCE_EMBEDDINGS[0], _REFERENCE_EMBEDDINGS[1]] * 10
    with _patched(recent, _REFERENCE, recent_embeddings=similar_embeddings) as (
        mock_alert,
        _mock_touch,
    ):
        vision_detector.check_drift()
        alert_types = [call.args[0] for call in mock_alert.call_args_list]
        assert "embedding_drift" not in alert_types


def test_embedding_drift_fires_on_shifted_vectors():
    recent = [
        {"detection_count": 3, "confidences": [0.9], "class_names": ["person"]}
        for _ in range(20)
    ]
    # Orthogonal to the reference centroid -- verified KS=1.0 (maximally
    # different), comfortably over the 0.3 threshold.
    shifted_embeddings = [[0.0, 1.0, 0.0]] * 20
    with _patched(recent, _REFERENCE, recent_embeddings=shifted_embeddings) as (
        mock_alert,
        _mock_touch,
    ):
        vision_detector.check_drift()
        alert_types = [call.args[0] for call in mock_alert.call_args_list]
        assert "embedding_drift" in alert_types
