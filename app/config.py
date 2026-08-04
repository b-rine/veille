import os
import pathlib

import yaml

ACTIVE_MODEL = os.getenv("ACTIVE_MODEL", "iris")
MODELS_DIR = pathlib.Path(__file__).parent.parent / "models"

SUPPORTED_TASK_TYPES = {"tabular_classification"}


class ModelConfig:
    def __init__(
        self, task_type: str, feature_names: list[str], class_names: list[str]
    ):
        self.task_type = task_type
        self.feature_names = feature_names
        self.class_names = class_names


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
    return ModelConfig(
        task_type=task_type,
        feature_names=raw["feature_names"],
        class_names=raw["class_names"],
    )


_config: ModelConfig | None = None


def get_config() -> ModelConfig:
    global _config
    if _config is None:
        _config = load_config()
    return _config
