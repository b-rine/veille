import textwrap

import pytest

from app import config


@pytest.fixture(autouse=True)
def _reset_cache():
    config._config = None
    yield
    config._config = None


def _write_config(tmp_path, name, content):
    model_dir = tmp_path / name
    model_dir.mkdir()
    (model_dir / "config.yaml").write_text(textwrap.dedent(content))
    return model_dir


def test_load_config_valid_tabular(tmp_path, monkeypatch):
    _write_config(
        tmp_path,
        "iris",
        """
        task_type: tabular_classification
        feature_names: [sepal_length, sepal_width, petal_length, petal_width]
        class_names: [setosa, versicolor, virginica]
        """,
    )
    monkeypatch.setattr(config, "MODELS_DIR", tmp_path)
    monkeypatch.setattr(config, "ACTIVE_MODEL", "iris")

    result = config.load_config()

    assert result.task_type == "tabular_classification"
    assert result.feature_names == [
        "sepal_length",
        "sepal_width",
        "petal_length",
        "petal_width",
    ]
    assert result.class_names == ["setosa", "versicolor", "virginica"]
    assert result.model_file is None


def test_classifier_rejects_prediction_feature(tmp_path, monkeypatch):
    _write_config(
        tmp_path,
        "custom",
        """
        task_type: tabular_classification
        feature_names: [x, prediction]
        class_names: [a, b]
        """,
    )
    monkeypatch.setattr(config, "MODELS_DIR", tmp_path)
    monkeypatch.setattr(config, "ACTIVE_MODEL", "custom")

    with pytest.raises(ValueError, match="prediction"):
        config.load_config()


def test_load_config_valid_object_detection(tmp_path, monkeypatch):
    _write_config(
        tmp_path,
        "yolov8n",
        """
        task_type: object_detection
        model_file: yolov8n.pt
        """,
    )
    monkeypatch.setattr(config, "MODELS_DIR", tmp_path)
    monkeypatch.setattr(config, "ACTIVE_MODEL", "yolov8n")

    result = config.load_config()

    assert result.task_type == "object_detection"
    assert result.model_file == "yolov8n.pt"
    assert result.feature_names is None
    assert result.class_names is None


def test_load_config_valid_tabular_regression(tmp_path, monkeypatch):
    _write_config(
        tmp_path,
        "diabetes",
        """
        task_type: tabular_regression
        feature_names: [age, sex, bmi, bp, s1, s2, s3, s4, s5, s6]
        """,
    )
    monkeypatch.setattr(config, "MODELS_DIR", tmp_path)
    monkeypatch.setattr(config, "ACTIVE_MODEL", "diabetes")

    result = config.load_config()

    assert result.task_type == "tabular_regression"
    assert result.feature_names == [
        "age",
        "sex",
        "bmi",
        "bp",
        "s1",
        "s2",
        "s3",
        "s4",
        "s5",
        "s6",
    ]
    assert result.class_names is None


def test_load_config_missing_file(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "MODELS_DIR", tmp_path)
    monkeypatch.setattr(config, "ACTIVE_MODEL", "does-not-exist")

    with pytest.raises(FileNotFoundError):
        config.load_config()


def test_load_config_unsupported_task_type(tmp_path, monkeypatch):
    _write_config(
        tmp_path,
        "mystery",
        """
        task_type: some_future_task_type
        """,
    )
    monkeypatch.setattr(config, "MODELS_DIR", tmp_path)
    monkeypatch.setattr(config, "ACTIVE_MODEL", "mystery")

    with pytest.raises(ValueError, match="Unsupported task_type"):
        config.load_config()


def test_get_config_caches_result(tmp_path, monkeypatch):
    _write_config(
        tmp_path,
        "iris",
        """
        task_type: tabular_classification
        feature_names: [sepal_length]
        class_names: [setosa]
        """,
    )
    monkeypatch.setattr(config, "MODELS_DIR", tmp_path)
    monkeypatch.setattr(config, "ACTIVE_MODEL", "iris")

    first = config.get_config()
    (tmp_path / "iris" / "config.yaml").unlink()
    second = config.get_config()

    assert first is second


def test_require_task_type_passes_on_match(tmp_path, monkeypatch):
    _write_config(
        tmp_path,
        "iris",
        """
        task_type: tabular_classification
        feature_names: [sepal_length]
        class_names: [setosa]
        """,
    )
    monkeypatch.setattr(config, "MODELS_DIR", tmp_path)
    monkeypatch.setattr(config, "ACTIVE_MODEL", "iris")

    result = config.require_task_type("tabular_classification")

    assert result.task_type == "tabular_classification"


def test_require_task_type_raises_on_mismatch(tmp_path, monkeypatch):
    _write_config(
        tmp_path,
        "iris",
        """
        task_type: tabular_classification
        feature_names: [sepal_length]
        class_names: [setosa]
        """,
    )
    monkeypatch.setattr(config, "MODELS_DIR", tmp_path)
    monkeypatch.setattr(config, "ACTIVE_MODEL", "iris")

    with pytest.raises(RuntimeError, match="task_type"):
        config.require_task_type("object_detection")
