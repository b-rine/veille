import joblib
import numpy as np

from app.config import get_config, model_path, require_task_type
from app.regression_schemas import RegressionPredictResponse

_reg = None


def _load():
    global _reg
    if _reg is None:
        _reg = joblib.load(model_path())
    return _reg


def warm_up():
    """Force the model config and pickle to load now, rather than lazily on
    the first /predict request. Mirrors app/model.py's warm_up()."""
    require_task_type("tabular_regression")
    _load()


def predict(features: dict[str, float]) -> RegressionPredictResponse:
    config = get_config()
    reg = _load()
    vector = np.array([[features[name] for name in config.feature_names]])
    prediction = float(reg.predict(vector)[0])
    tree_predictions = np.array([tree.predict(vector)[0] for tree in reg.estimators_])
    uncertainty = float(tree_predictions.std())
    return RegressionPredictResponse(
        prediction=round(prediction, 4),
        uncertainty=round(uncertainty, 4),
    )
