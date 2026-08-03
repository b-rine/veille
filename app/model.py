import joblib
import numpy as np

from app.config import get_config, model_path
from app.schemas import PredictResponse

_clf = None


def _load():
    global _clf
    if _clf is None:
        _clf = joblib.load(model_path())
    return _clf


def predict(features: dict[str, float]) -> PredictResponse:
    config = get_config()
    clf = _load()
    vector = np.array([[features[name] for name in config.feature_names]])
    prediction = int(clf.predict(vector)[0])
    confidence = float(clf.predict_proba(vector)[0][prediction])
    return PredictResponse(
        prediction=prediction,
        class_name=config.class_names[prediction],
        confidence=round(confidence, 4),
    )
