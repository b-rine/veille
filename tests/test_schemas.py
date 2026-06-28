import pytest
from pydantic import ValidationError

from app.schemas import PredictRequest, PredictResponse


def test_valid_request():
    req = PredictRequest(
        sepal_length=5.1, sepal_width=3.5, petal_length=1.4, petal_width=0.2
    )
    assert req.sepal_length == 5.1


@pytest.mark.parametrize(
    "field", ["sepal_length", "sepal_width", "petal_length", "petal_width"]
)
def test_zero_value_rejected(field):
    data = {
        "sepal_length": 5.1,
        "sepal_width": 3.5,
        "petal_length": 1.4,
        "petal_width": 0.2,
    }
    data[field] = 0.0
    with pytest.raises(ValidationError):
        PredictRequest(**data)


@pytest.mark.parametrize(
    "field", ["sepal_length", "sepal_width", "petal_length", "petal_width"]
)
def test_negative_value_rejected(field):
    data = {
        "sepal_length": 5.1,
        "sepal_width": 3.5,
        "petal_length": 1.4,
        "petal_width": 0.2,
    }
    data[field] = -1.0
    with pytest.raises(ValidationError):
        PredictRequest(**data)


def test_response_fields():
    resp = PredictResponse(prediction=0, class_name="setosa", confidence=1.0)
    assert isinstance(resp.prediction, int)
    assert isinstance(resp.class_name, str)
    assert isinstance(resp.confidence, float)
