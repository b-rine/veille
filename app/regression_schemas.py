from pydantic import BaseModel


class RegressionPredictResponse(BaseModel):
    prediction: float
    uncertainty: float
