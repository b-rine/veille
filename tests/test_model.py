import pytest

from app import model as model_service
from app.schemas import PredictRequest, PredictResponse

CLASS_NAMES = ["setosa", "versicolor", "virginica"]

SETOSA_SAMPLE = PredictRequest(
    sepal_length=5.1, sepal_width=3.5, petal_length=1.4, petal_width=0.2
)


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
    assert result.class_name == CLASS_NAMES[result.prediction]


def test_known_setosa_sample():
    result = model_service.predict(SETOSA_SAMPLE)
    assert result.prediction == 0
    assert result.class_name == "setosa"
