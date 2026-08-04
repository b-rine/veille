import math

from pydantic import BaseModel


class PredictResponse(BaseModel):
    prediction: int
    class_name: str
    confidence: float


def validate_features(features: dict, feature_names: list[str]) -> None:
    provided = set(features.keys())
    expected = set(feature_names)
    missing = expected - provided
    extra = provided - expected
    if missing or extra:
        parts = []
        if missing:
            parts.append(f"missing: {sorted(missing)}")
        if extra:
            parts.append(f"unexpected: {sorted(extra)}")
        raise ValueError(
            f"Feature mismatch ({', '.join(parts)}); expected: {sorted(feature_names)}"
        )
    non_finite = sorted(
        name for name, value in features.items() if not math.isfinite(value)
    )
    if non_finite:
        raise ValueError(
            f"Feature value(s) not finite (NaN/Infinity not allowed): {non_finite}"
        )
