from contextlib import ExitStack, contextmanager
from unittest.mock import patch

import numpy as np
import pytest
from sklearn.datasets import load_iris

from app.config import get_config
from drift import detector
from drift.detector import check_drift

FEATURES = get_config().feature_names

_iris = load_iris()
_REFERENCE = [
    (dict(zip(FEATURES, map(float, row), strict=False)), int(label))
    for row, label in zip(_iris.data, _iris.target, strict=True)
]


@pytest.fixture(autouse=True)
def _reset_alert_cooldown():
    detector._alert_state.clear()


def _make_recent(predictions, feature_scale=1.0):
    rows = []
    for i, pred in enumerate(predictions):
        base = _iris.data[i % len(_iris.data)]
        row = {f: float(base[j]) * feature_scale for j, f in enumerate(FEATURES)}
        row["prediction"] = pred
        rows.append(row)
    return rows


@contextmanager
def _patched(recent, reference=_REFERENCE):
    with ExitStack() as stack:
        stack.enter_context(
            patch("drift.detector.fetch_recent_predictions", return_value=recent)
        )
        stack.enter_context(
            patch("drift.detector.fetch_reference_samples", return_value=reference)
        )
        mock_alert = stack.enter_context(patch("drift.detector.insert_alert"))
        stack.enter_context(patch("drift.detector.insert_drift_scores"))
        stack.enter_context(patch("drift.detector.prune_drift_scores"))
        mock_touch = stack.enter_context(patch("drift.detector.touch_alert"))
        yield mock_alert, mock_touch


def test_skip_on_empty_predictions():
    with (
        patch("drift.detector.fetch_recent_predictions", return_value=[]),
        patch("drift.detector.fetch_reference_samples", return_value=_REFERENCE),
        patch("drift.detector.insert_alert") as mock_alert,
    ):
        check_drift()
        mock_alert.assert_not_called()


def test_skip_until_window_is_full():
    recent = _make_recent([0, 1, 2] * 3, feature_scale=3.0)
    with _patched(recent) as (mock_alert, _):
        with patch("drift.detector.insert_drift_scores") as mock_scores:
            check_drift()
    mock_alert.assert_not_called()
    mock_scores.assert_not_called()


@pytest.mark.parametrize(
    "reference_counts, recent_counts, stat, p_value",
    [
        ([80, 15, 5], [80, 15, 5], 0, 1),
        ([63, 37, 0], [50, 50, 0], 3.438104, 0.087),
        ([10, 0, 0], [100, 0, 0], 0, 1),
        ([9985, 15, 0], [99, 1, 0], 4.522790, 0.147),
        ([50, 0, 0], [90, 0, 10], 5.357143, 0.032),
    ],
)
def test_prediction_drift_two_samples(reference_counts, recent_counts, stat, p_value):
    features, _ = _REFERENCE[0]
    reference = [(features, label) for label in np.repeat([0, 1, 2], reference_counts)]
    recent = _make_recent(np.repeat([0, 1, 2], recent_counts))
    with (
        _patched(recent, reference) as (alerts, _),
        patch("drift.detector.insert_drift_scores") as scores,
    ):
        check_drift()
    metrics = scores.call_args.args[0]
    assert metrics["prediction_chi_stat"] == pytest.approx(stat, abs=1e-6)
    p = metrics["prediction_chi_pvalue"]
    assert p == pytest.approx(p_value, abs=0.01 if stat else 0)
    if p_value < detector.DRIFT_CHI_PVALUE:
        alerts.assert_any_call("prediction_drift", None, p, detector.DRIFT_CHI_PVALUE)
    else:
        assert all(c.args[0] != "prediction_drift" for c in alerts.call_args_list)


@pytest.mark.parametrize("value", [None, True, "1", np.nan, np.inf, -np.inf])
def test_ignore_invalid_reference_values(value):
    features, _ = _REFERENCE[0]
    reference = [(features, 0), ({**features, FEATURES[0]: value}, 1)]
    with (
        _patched(_make_recent([0] * 100), reference),
        patch("drift.detector.insert_drift_scores") as scores,
    ):
        check_drift()
    assert scores.call_args.args[0]["prediction_chi_pvalue"] == 1


def test_skip_without_compatible_reference(capsys):
    features, _ = _REFERENCE[0]
    reference = [({}, 0), (dict(features, extra=1), 0), (features, -1), (features, 3)]
    with (
        _patched(_make_recent([0] * 100), reference) as (alerts, _),
        patch("drift.detector.insert_drift_scores") as scores,
        patch("drift.detector.prune_drift_scores") as prune,
    ):
        check_drift()
    prune.assert_called_once_with(detector.DRIFT_SCORES_RETENTION_DAYS)
    alerts.assert_not_called()
    scores.assert_not_called()
    assert "no compatible reference" in capsys.readouterr().out


def test_no_prediction_drift_uniform():
    recent = _make_recent([0, 1, 2] * 33 + [0])
    with _patched(recent) as (mock_alert, _mock_touch):
        check_drift()
        alert_types = [call.args[0] for call in mock_alert.call_args_list]
        assert "prediction_drift" not in alert_types


def test_prediction_drift_skewed():
    recent = _make_recent([0] * 100)
    with _patched(recent) as (mock_alert, _mock_touch):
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
    with _patched(recent) as (mock_alert, _mock_touch):
        check_drift()
        alert_types = [call.args[0] for call in mock_alert.call_args_list]
        assert "feature_drift" not in alert_types


def test_feature_drift_shifted_petals():
    recent = _make_recent([i % 3 for i in range(100)], feature_scale=3.0)
    with _patched(recent) as (mock_alert, _mock_touch):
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
    with _patched(recent) as (mock_alert, mock_touch):
        mock_alert.return_value = 42
        with patch("drift.detector.time.time", return_value=_NOW):
            check_drift()
        with patch("drift.detector.time.time", return_value=_NOW + 60):
            check_drift()
        alert_types = [call.args[0] for call in mock_alert.call_args_list]
        assert alert_types.count("prediction_drift") == 1
        # the repeat within the cooldown window refreshes the existing row
        # instead of silently doing nothing, so "Active Alerts" doesn't look
        # stale while the condition is still ongoing
        first_score = next(
            call.args[2]
            for call in mock_alert.call_args_list
            if call.args[0] == "prediction_drift"
        )
        mock_touch.assert_any_call(42, first_score)


def test_alert_cooldown_expires_after_window():
    recent = _make_recent([0] * 100)
    with _patched(recent) as (mock_alert, _mock_touch):
        with patch("drift.detector.time.time", return_value=_NOW):
            check_drift()
        past_cooldown = _NOW + detector.ALERT_COOLDOWN_SECONDS + 1
        with patch("drift.detector.time.time", return_value=past_cooldown):
            check_drift()
        alert_types = [call.args[0] for call in mock_alert.call_args_list]
        assert alert_types.count("prediction_drift") == 2


def test_prunes_old_drift_scores_every_cycle():
    recent = _make_recent([0, 1, 2] * 33 + [0])
    with _patched(recent) as (_mock_alert, _mock_touch):
        with patch("drift.detector.prune_drift_scores") as mock_prune:
            check_drift()
            mock_prune.assert_called_once_with(detector.DRIFT_SCORES_RETENTION_DAYS)


def test_main_fails_fast_on_bad_config():
    with (
        patch(
            "drift.detector.get_config", side_effect=FileNotFoundError
        ) as mock_config,
        patch("drift.detector.init_pool") as mock_init_pool,
    ):
        with pytest.raises(FileNotFoundError):
            detector.main()
        mock_config.assert_called_once()
        mock_init_pool.assert_not_called()


@pytest.mark.parametrize("hours", [0, -1])
def test_main_rejects_nonpositive_retention(monkeypatch, hours):
    monkeypatch.setattr(detector, "PREDICTIONS_RETENTION_HOURS", hours)
    with (
        patch("drift.detector.get_config"),
        patch("drift.detector.init_pool") as mock_init_pool,
    ):
        with pytest.raises(SystemExit):
            detector.main()
        mock_init_pool.assert_not_called()


@pytest.mark.parametrize("scoring_error", [None, RuntimeError("scoring failed")])
def test_cleanup_has_its_own_scheduled_job(monkeypatch, scoring_error):
    from unittest.mock import Mock

    scheduler = Mock()
    monkeypatch.setattr(detector, "BlockingScheduler", lambda: scheduler)
    monkeypatch.setattr(detector, "init_pool", Mock())
    fetch = Mock(return_value=[], side_effect=scoring_error)
    monkeypatch.setattr(detector, "fetch_recent_predictions", fetch)
    prune = Mock()
    monkeypatch.setattr(detector, "prune_predictions", prune)
    detector.main()
    jobs = {
        call.args[0]: call.kwargs["seconds"]
        for call in scheduler.add_job.call_args_list
    }
    assert jobs == dict.fromkeys(
        [detector.check_drift, detector.prune_old_data], detector.DRIFT_INTERVAL_SECONDS
    )
    if scoring_error:
        with pytest.raises(RuntimeError, match="scoring failed"):
            detector.check_drift()
    else:
        detector.check_drift()
    detector.prune_old_data()
    fetch.assert_called_once_with(
        detector.DRIFT_WINDOW, max_age_hours=detector.PREDICTIONS_RETENTION_HOURS
    )
    prune.assert_called_once_with(detector.PREDICTIONS_RETENTION_HOURS)


def test_strict_threshold_stays_reachable(monkeypatch):
    import importlib

    with monkeypatch.context() as env:
        env.setenv("DRIFT_CHI_PVALUE", "0.0001")
        importlib.reload(detector)
        assert 1 / (detector.CHI_RESAMPLES + 1) < detector.DRIFT_CHI_PVALUE
        env.setenv("DRIFT_CHI_PVALUE", "0")
        with pytest.raises(ValueError):
            importlib.reload(detector)
    importlib.reload(detector)
