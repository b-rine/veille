from unittest.mock import patch

import pytest

from app import model as model_service
from app.config import get_config
from app.schemas import PredictResponse

SETOSA_SAMPLE = {
    "sepal_length": 5.1,
    "sepal_width": 3.5,
    "petal_length": 1.4,
    "petal_width": 0.2,
}


def test_predict_returns_response():
    result = model_service.predict(SETOSA_SAMPLE)
    assert isinstance(result, PredictResponse)


def test_prediction_in_valid_range():
    result = model_service.predict(SETOSA_SAMPLE)
    assert result.prediction in {0, 1, 2}


def test_confidence_in_valid_range():
    result = model_service.predict(SETOSA_SAMPLE)
    assert 0.0 < result.confidence <= 1.0


def test_class_name_matches_prediction():
    result = model_service.predict(SETOSA_SAMPLE)
    assert result.class_name == get_config().class_names[result.prediction]


def test_known_setosa_sample():
    result = model_service.predict(SETOSA_SAMPLE)
    assert result.prediction == 0
    assert result.class_name == "setosa"


def test_warm_up_fails_fast_on_task_type_mismatch():
    with patch(
        "app.model.require_task_type", side_effect=RuntimeError("mismatch")
    ) as mock_require:
        with pytest.raises(RuntimeError, match="mismatch"):
            model_service.warm_up()
        mock_require.assert_called_once_with("tabular_classification")
