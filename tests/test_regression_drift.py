from contextlib import ExitStack, contextmanager
from unittest.mock import patch

import numpy as np
import pytest
from sklearn.datasets import load_diabetes

from drift import regression_detector
from drift.regression_detector import check_drift

_diabetes = load_diabetes()
FEATURES = list(_diabetes.feature_names)
_REFERENCE = [
    dict(zip(FEATURES, map(float, row), strict=False)) for row in _diabetes.data
]
_REFERENCE_TARGETS = [float(t) for t in _diabetes.target]


@pytest.fixture(autouse=True)
def _reset_alert_cooldown():
    regression_detector._alert_state.clear()


@pytest.fixture(autouse=True)
def _active_model_diabetes(monkeypatch):
    from app import config as config_module

    monkeypatch.setattr(config_module, "ACTIVE_MODEL", "diabetes")
    config_module._config = None
    yield
    config_module._config = None


def _make_recent(predictions, feature_scale=1.0):
    rows = []
    for i, pred in enumerate(predictions):
        base = _diabetes.data[i % len(_diabetes.data)]
        row = {f: float(base[j]) * feature_scale for j, f in enumerate(FEATURES)}
        row["prediction"] = pred
        rows.append(row)
    return rows


@contextmanager
def _patched(recent, reference=_REFERENCE, reference_targets=_REFERENCE_TARGETS):
    with ExitStack() as stack:
        stack.enter_context(
            patch(
                "drift.regression_detector.fetch_recent_regression_predictions",
                return_value=recent,
            )
        )
        stack.enter_context(
            patch(
                "drift.regression_detector.fetch_regression_reference_samples",
                return_value=reference,
            )
        )
        stack.enter_context(
            patch(
                "drift.regression_detector.fetch_regression_reference_targets",
                return_value=reference_targets,
            )
        )
        mock_alert = stack.enter_context(
            patch("drift.regression_detector.insert_alert")
        )
        stack.enter_context(patch("drift.regression_detector.insert_drift_scores"))
        stack.enter_context(patch("drift.regression_detector.prune_drift_scores"))
        mock_touch = stack.enter_context(patch("drift.regression_detector.touch_alert"))
        yield mock_alert, mock_touch


def test_skip_on_empty_predictions():
    with (
        patch(
            "drift.regression_detector.fetch_recent_regression_predictions",
            return_value=[],
        ),
        patch(
            "drift.regression_detector.fetch_regression_reference_samples",
            return_value=_REFERENCE,
        ),
        patch(
            "drift.regression_detector.fetch_regression_reference_targets",
            return_value=_REFERENCE_TARGETS,
        ),
        patch("drift.regression_detector.insert_alert") as mock_alert,
    ):
        check_drift()
        mock_alert.assert_not_called()


def test_skip_until_window_is_full():
    recent = _make_recent([900.0] * (regression_detector.DRIFT_WINDOW - 1))
    with (
        _patched(recent) as (alerts, _),
        patch("drift.regression_detector.insert_drift_scores") as scores,
        patch("drift.regression_detector.prune_drift_scores") as prune,
    ):
        check_drift()
    prune.assert_called_once_with(regression_detector.DRIFT_SCORES_RETENTION_DAYS)
    alerts.assert_not_called()
    scores.assert_not_called()


def test_no_prediction_drift_when_predictions_match_reference_distribution():
    recent = _make_recent(_REFERENCE_TARGETS[:100])
    with _patched(recent) as (mock_alert, _mock_touch):
        check_drift()
        alert_types = [call.args[0] for call in mock_alert.call_args_list]
        assert "prediction_drift" not in alert_types


def test_prediction_drift_when_predictions_are_shifted():
    shifted = [t + 500 for t in _REFERENCE_TARGETS[:100]]
    recent = _make_recent(shifted)
    with _patched(recent) as (mock_alert, _mock_touch):
        check_drift()
        alert_types = [call.args[0] for call in mock_alert.call_args_list]
        assert "prediction_drift" in alert_types


def test_no_feature_drift_normal():
    rng = np.random.default_rng(42)
    indices = rng.integers(0, len(_diabetes.data), size=100)
    recent = [
        {
            **{f: float(_diabetes.data[i][j]) for j, f in enumerate(FEATURES)},
            "prediction": float(_diabetes.target[i]),
        }
        for i in indices
    ]
    with _patched(recent) as (mock_alert, _mock_touch):
        check_drift()
        alert_types = [call.args[0] for call in mock_alert.call_args_list]
        assert "feature_drift" not in alert_types


def test_feature_drift_shifted():
    recent = _make_recent(_REFERENCE_TARGETS[:100], feature_scale=3.0)
    with _patched(recent) as (mock_alert, _mock_touch):
        check_drift()
        drifted_features = {
            call.args[1]
            for call in mock_alert.call_args_list
            if call.args[0] == "feature_drift"
        }
        assert "bmi" in drifted_features
        assert "bp" in drifted_features


def test_main_fails_fast_on_bad_config():
    with (
        patch(
            "drift.regression_detector.get_config", side_effect=FileNotFoundError
        ) as mock_config,
        patch("drift.regression_detector.init_pool") as mock_init_pool,
    ):
        with pytest.raises(FileNotFoundError):
            regression_detector.main()
        mock_config.assert_called_once()
        mock_init_pool.assert_not_called()
