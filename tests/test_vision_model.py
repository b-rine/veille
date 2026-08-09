from unittest.mock import patch

from app import vision_model


class _FakeBox:
    def __init__(self, cls_id, conf, xyxy):
        self.cls = [cls_id]
        self.conf = [conf]
        self.xyxy = [_FakeTensor(xyxy)]


class _FakeTensor:
    def __init__(self, values):
        self._values = values

    def tolist(self):
        return self._values


class _FakeResults:
    def __init__(self, boxes, names):
        self.boxes = boxes
        self.names = names


class _FakeModel:
    def __init__(self, results):
        self._results = results

    def __call__(self, image_path, verbose=False):
        return [self._results]


def test_detect_parses_boxes_into_detections():
    fake_results = _FakeResults(
        boxes=[
            _FakeBox(cls_id=0, conf=0.92, xyxy=[10.0, 20.0, 100.0, 200.0]),
            _FakeBox(cls_id=16, conf=0.81, xyxy=[5.0, 5.0, 50.0, 50.0]),
        ],
        names={0: "person", 16: "dog"},
    )
    with patch.object(vision_model, "_load", return_value=_FakeModel(fake_results)):
        detections = vision_model.detect("fake.jpg")

    assert len(detections) == 2
    assert detections[0].class_name == "person"
    assert detections[0].confidence == 0.92
    assert detections[0].bbox == [10.0, 20.0, 100.0, 200.0]
    assert detections[1].class_name == "dog"
    assert detections[1].confidence == 0.81
    assert detections[1].bbox == [5.0, 5.0, 50.0, 50.0]


def test_detect_returns_empty_list_for_no_detections():
    fake_results = _FakeResults(boxes=[], names={})
    with patch.object(vision_model, "_load", return_value=_FakeModel(fake_results)):
        detections = vision_model.detect("fake.jpg")

    assert detections == []


def test_embed_returns_fixed_length_vector():
    fake_vector = [0.1] * 512
    with patch.object(
        vision_model, "_load_embedder", return_value=lambda path: fake_vector
    ):
        result = vision_model.embed("fake.jpg")

    assert result == fake_vector
    assert len(result) == 512
