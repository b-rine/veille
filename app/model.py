import pathlib

import joblib
import numpy as np

from app.schemas import PredictRequest, PredictResponse

MODEL_PATH = pathlib.Path(__file__).parent.parent / "model" / "iris_rf.pkl"
CLASS_NAMES = ["setosa", "versicolor", "virginica"]

_clf = None


def _load():
    global _clf
    if _clf is None:
        _clf = joblib.load(MODEL_PATH)
    return _clf


def predict(req: PredictRequest) -> PredictResponse:
    clf = _load()
    features = np.array(
        [[req.sepal_length, req.sepal_width, req.petal_length, req.petal_width]]
    )
    prediction = int(clf.predict(features)[0])
    confidence = float(clf.predict_proba(features)[0][prediction])
    return PredictResponse(
        prediction=prediction,
        class_name=CLASS_NAMES[prediction],
        confidence=round(confidence, 4),
    )
