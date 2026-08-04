import pytest

from app.schemas import PredictResponse, validate_features


def test_validate_features_accepts_exact_match():
    validate_features(
        {
            "sepal_length": 5.1,
            "sepal_width": 3.5,
            "petal_length": 1.4,
            "petal_width": 0.2,
        },
        ["sepal_length", "sepal_width", "petal_length", "petal_width"],
    )  # does not raise


def test_validate_features_rejects_missing_feature():
    with pytest.raises(ValueError, match="missing"):
        validate_features(
            {"sepal_length": 5.1, "sepal_width": 3.5, "petal_length": 1.4},
            ["sepal_length", "sepal_width", "petal_length", "petal_width"],
        )


def test_validate_features_rejects_unexpected_feature():
    with pytest.raises(ValueError, match="unexpected"):
        validate_features(
            {
                "sepal_length": 5.1,
                "sepal_width": 3.5,
                "petal_length": 1.4,
                "petal_width": 0.2,
                "extra_field": 1.0,
            },
            ["sepal_length", "sepal_width", "petal_length", "petal_width"],
        )


def test_validate_features_rejects_empty_dict():
    with pytest.raises(ValueError, match="missing"):
        validate_features({}, ["sepal_length"])


def test_validate_features_rejects_non_finite_value():
    with pytest.raises(ValueError, match="not finite"):
        validate_features(
            {
                "sepal_length": float("nan"),
                "sepal_width": 3.5,
                "petal_length": 1.4,
                "petal_width": 0.2,
            },
            ["sepal_length", "sepal_width", "petal_length", "petal_width"],
        )


def test_response_fields():
    resp = PredictResponse(prediction=0, class_name="setosa", confidence=1.0)
    assert isinstance(resp.prediction, int)
    assert isinstance(resp.class_name, str)
    assert isinstance(resp.confidence, float)
