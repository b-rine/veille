from app.config import get_config

_model = None


class Detection:
    def __init__(self, class_name: str, confidence: float, bbox: list[float]):
        self.class_name = class_name
        self.confidence = confidence
        self.bbox = bbox


def _load():
    global _model
    if _model is None:
        from ultralytics import YOLO

        config = get_config()
        _model = YOLO(config.model_file)
    return _model


def detect(image_path: str) -> list["Detection"]:
    model = _load()
    results = model(image_path, verbose=False)[0]
    detections = []
    for box in results.boxes:
        class_id = int(box.cls[0])
        class_name = results.names[class_id]
        confidence = float(box.conf[0])
        bbox = [float(x) for x in box.xyxy[0].tolist()]
        detections.append(Detection(class_name, confidence, bbox))
    return detections
