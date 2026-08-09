"""Runs real YOLOv8n inference against ultralytics' bundled sample images.
Requires `ultralytics` (and its `torch` dependency) actually installed --
skips otherwise, since this pulls in a much heavier dependency than the
rest of the test suite needs.
"""

import importlib.util

import pytest

pytestmark = pytest.mark.skipif(
    importlib.util.find_spec("ultralytics") is None,
    reason="requires ultralytics installed (pip install -r requirements-vision.txt)",
)


def test_detect_runs_real_inference_on_bundled_image(tmp_path, monkeypatch):
    from ultralytics import ASSETS

    from app import config, vision_model

    (tmp_path / "yolov8n").mkdir()
    (tmp_path / "yolov8n" / "config.yaml").write_text(
        "task_type: object_detection\nmodel_file: yolov8n.pt\n"
    )
    monkeypatch.setattr(config, "MODELS_DIR", tmp_path)
    monkeypatch.setattr(config, "ACTIVE_MODEL", "yolov8n")
    config._config = None
    vision_model._model = None

    bus_jpg = ASSETS / "bus.jpg"
    detections = vision_model.detect(str(bus_jpg))

    assert len(detections) > 0
    for d in detections:
        assert isinstance(d.class_name, str)
        assert 0.0 <= d.confidence <= 1.0
        assert len(d.bbox) == 4


def test_embed_runs_real_inference_on_bundled_image():
    from ultralytics import ASSETS

    from app import vision_model

    vision_model._embedder = None

    bus_jpg = ASSETS / "bus.jpg"
    embedding = vision_model.embed(str(bus_jpg))

    assert isinstance(embedding, list)
    assert len(embedding) == 512
    assert all(isinstance(x, float) for x in embedding)
