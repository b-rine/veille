from unittest.mock import patch

import numpy as np
import pytest
from sklearn.datasets import load_iris

from drift import detector
from drift.detector import FEATURES, check_drift

_iris = load_iris()
_REFERENCE = [dict(zip(FEATURES, map(float, row), strict=False)) for row in _iris.data]


@pytest.fixture(autouse=True)
def _reset_alert_cooldown():
    detector._last_alert_ts.clear()


def _make_recent(predictions, feature_scale=1.0):
    rows = []
    for i, pred in enumerate(predictions):
        base = _iris.data[i % len(_iris.data)]
        row = {f: float(base[j]) * feature_scale for j, f in enumerate(FEATURES)}
        row["prediction"] = pred
        rows.append(row)
    return rows


def _patch(recent, reference=_REFERENCE):
    return (
        patch("drift.detector.fetch_recent_predictions", return_value=recent),
        patch("drift.detector.fetch_reference_samples", return_value=reference),
        patch("drift.detector.insert_alert"),
        patch("drift.detector.insert_drift_scores"),
    )


def test_skip_on_empty_predictions():
    with (
        patch("drift.detector.fetch_recent_predictions", return_value=[]),
        patch("drift.detector.fetch_reference_samples", return_value=_REFERENCE),
        patch("drift.detector.insert_alert") as mock_alert,
    ):
        check_drift()
        mock_alert.assert_not_called()


def test_no_prediction_drift_uniform():
    recent = _make_recent([0, 1, 2] * 33 + [0])
    p1, p2, mock_alert_patch, p4 = _patch(recent)
    with p1, p2, mock_alert_patch as mock_alert, p4:
        check_drift()
        alert_types = [call.args[0] for call in mock_alert.call_args_list]
        assert "prediction_drift" not in alert_types


def test_prediction_drift_skewed():
    recent = _make_recent([0] * 100)
    p1, p2, mock_alert_patch, p4 = _patch(recent)
    with p1, p2, mock_alert_patch as mock_alert, p4:
        check_drift()
        alert_types = [call.args[0] for call in mock_alert.call_args_list]
        assert "prediction_drift" in alert_types


def test_no_feature_drift_normal():
    rng = np.random.default_rng(42)
    indices = rng.integers(0, len(_iris.data), size=100)
    recent = [
        {
            **{f: float(_iris.data[i][j]) for j, f in enumerate(FEATURES)},
            "prediction": int(_iris.target[i]),
        }
        for i in indices
    ]
    p1, p2, mock_alert_patch, p4 = _patch(recent)
    with p1, p2, mock_alert_patch as mock_alert, p4:
        check_drift()
        alert_types = [call.args[0] for call in mock_alert.call_args_list]
        assert "feature_drift" not in alert_types


def test_feature_drift_shifted_petals():
    recent = _make_recent([i % 3 for i in range(100)], feature_scale=3.0)
    p1, p2, mock_alert_patch, p4 = _patch(recent)
    with p1, p2, mock_alert_patch as mock_alert, p4:
        check_drift()
        drifted_features = {
            call.args[1]
            for call in mock_alert.call_args_list
            if call.args[0] == "feature_drift"
        }
        assert "petal_length" in drifted_features
        assert "petal_width" in drifted_features


_NOW = (
    1_700_000_000.0  # realistic epoch time, well past any cooldown from a zero default
)


def test_alert_cooldown_suppresses_repeat_within_window():
    recent = _make_recent([0] * 100)
    p1, p2, mock_alert_patch, p4 = _patch(recent)
    with p1, p2, mock_alert_patch as mock_alert, p4:
        with patch("drift.detector.time.time", return_value=_NOW):
            check_drift()
        with patch("drift.detector.time.time", return_value=_NOW + 60):
            check_drift()
        alert_types = [call.args[0] for call in mock_alert.call_args_list]
        assert alert_types.count("prediction_drift") == 1


def test_alert_cooldown_expires_after_window():
    recent = _make_recent([0] * 100)
    p1, p2, mock_alert_patch, p4 = _patch(recent)
    with p1, p2, mock_alert_patch as mock_alert, p4:
        with patch("drift.detector.time.time", return_value=_NOW):
            check_drift()
        past_cooldown = _NOW + detector.ALERT_COOLDOWN_SECONDS + 1
        with patch("drift.detector.time.time", return_value=past_cooldown):
            check_drift()
        alert_types = [call.args[0] for call in mock_alert.call_args_list]
        assert alert_types.count("prediction_drift") == 2
