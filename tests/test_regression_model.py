from unittest.mock import patch

import pytest
from sklearn.datasets import load_diabetes

from app import config as config_module
from app import regression_model
from app.regression_schemas import RegressionPredictResponse

_diabetes = load_diabetes()
FEATURE_NAMES = list(_diabetes.feature_names)
SAMPLE = dict(zip(FEATURE_NAMES, map(float, _diabetes.data[0]), strict=False))


@pytest.fixture(autouse=True)
def _active_model_diabetes(monkeypatch):
    monkeypatch.setattr(config_module, "ACTIVE_MODEL", "diabetes")
    config_module._config = None
    yield
    config_module._config = None


def test_predict_returns_response():
    result = regression_model.predict(SAMPLE)
    assert isinstance(result, RegressionPredictResponse)


def test_prediction_is_finite_float():
    result = regression_model.predict(SAMPLE)
    assert isinstance(result.prediction, float)
    assert 0.0 < result.prediction < 400.0  # diabetes target range is roughly 25-346


def test_uncertainty_is_non_negative():
    result = regression_model.predict(SAMPLE)
    assert result.uncertainty >= 0.0


def test_warm_up_fails_fast_on_task_type_mismatch():
    with patch(
        "app.regression_model.require_task_type", side_effect=RuntimeError("mismatch")
    ) as mock_require:
        with pytest.raises(RuntimeError, match="mismatch"):
            regression_model.warm_up()
        mock_require.assert_called_once_with("tabular_regression")
