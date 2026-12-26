import os
import pathlib

import yaml

ACTIVE_MODEL = os.getenv("ACTIVE_MODEL", "iris")
MODELS_DIR = pathlib.Path(__file__).parent.parent / "models"

SUPPORTED_TASK_TYPES = {
    "tabular_classification",
    "object_detection",
    "tabular_regression",
}


class ModelConfig:
    def __init__(
        self,
        task_type: str,
        feature_names: list[str] | None = None,
        class_names: list[str] | None = None,
        model_file: str | None = None,
    ):
        self.task_type = task_type
        self.feature_names = feature_names
        self.class_names = class_names
        self.model_file = model_file


def model_dir() -> pathlib.Path:
    return MODELS_DIR / ACTIVE_MODEL


def model_path() -> pathlib.Path:
    return model_dir() / "model.pkl"


def load_config() -> ModelConfig:
    path = model_dir() / "config.yaml"
    if not path.exists():
        raise FileNotFoundError(f"Model config not found: {path}")
    with open(path) as f:
        raw = yaml.safe_load(f)
    task_type = raw["task_type"]
    if task_type not in SUPPORTED_TASK_TYPES:
        raise ValueError(
            f"Unsupported task_type {task_type!r} for model {ACTIVE_MODEL!r}; "
            f"supported: {sorted(SUPPORTED_TASK_TYPES)}"
        )
    feature_names = raw.get("feature_names")
    if task_type == "tabular_classification" and "prediction" in (feature_names or []):
        raise ValueError("'prediction' is reserved and cannot be a classifier feature")
    return ModelConfig(
        task_type=task_type,
        feature_names=feature_names,
        class_names=raw.get("class_names"),
        model_file=raw.get("model_file"),
    )


_config: ModelConfig | None = None


def get_config() -> ModelConfig:
    global _config
    if _config is None:
        _config = load_config()
    return _config


def require_task_type(expected: str) -> ModelConfig:
    config = get_config()
    if config.task_type != expected:
        raise RuntimeError(
            f"ACTIVE_MODEL={ACTIVE_MODEL!r} has task_type={config.task_type!r}, "
            f"but this app expects task_type={expected!r}"
        )
    return config
