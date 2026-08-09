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


_embedder = None


def _load_embedder():
    """Returns a callable `image_path -> list[float]`. All torch/torchvision/
    PIL access is captured inside the closure this builds, so `embed()`
    itself never imports them directly — mirrors how `detect()` isolates
    all ultralytics access behind `_load()`, letting tests mock this one
    function instead of needing torch/torchvision/PIL physically installed.
    """
    global _embedder
    if _embedder is None:
        import torch
        from torchvision.models import ResNet18_Weights, resnet18

        weights = ResNet18_Weights.IMAGENET1K_V1
        model = resnet18(weights=weights)
        model.fc = torch.nn.Identity()  # drop the classification head
        model.eval()
        preprocess = weights.transforms()

        def run(image_path: str) -> list[float]:
            from PIL import Image

            image = Image.open(image_path).convert("RGB")
            with torch.no_grad():
                vector = model(preprocess(image).unsqueeze(0))[0]
            return vector.tolist()

        _embedder = run
    return _embedder


def embed(image_path: str) -> list[float]:
    run = _load_embedder()
    return run(image_path)
