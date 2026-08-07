import joblib
import numpy as np

from app.config import get_config, model_path, require_task_type
from app.schemas import PredictResponse

_clf = None


def _load():
    global _clf
    if _clf is None:
        _clf = joblib.load(model_path())
    return _clf


def warm_up():
    """Force the model config and pickle to load now, rather than lazily on
    the first /predict request. Called at app startup so a typo'd
    ACTIVE_MODEL, a task_type/adapter mismatch, or a missing/corrupt
    model.pkl crashes the container at startup (visible in logs/
    orchestrator status) instead of surfacing as a 500 on the first real
    request while /health reports green.
    """
    require_task_type("tabular_classification")
    _load()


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
