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


def test_load_config_valid(tmp_path, monkeypatch):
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
        task_type: object_detection
        feature_names: []
        class_names: []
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
    second = config.get_config()  # would raise FileNotFoundError if not cached

    assert first is second
