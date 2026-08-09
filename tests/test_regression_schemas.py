from app.regression_schemas import RegressionPredictResponse


def test_response_fields():
    resp = RegressionPredictResponse(prediction=142.5, uncertainty=12.3)
    assert isinstance(resp.prediction, float)
    assert isinstance(resp.uncertainty, float)
