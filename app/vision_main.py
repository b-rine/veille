import pathlib
import tempfile
import time
from contextlib import asynccontextmanager
from typing import Annotated

from fastapi import FastAPI, File, Request, Response, UploadFile
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Histogram, generate_latest
from slowapi import Limiter, _rate_limit_exceeded_handler
from slowapi.errors import RateLimitExceeded
from slowapi.util import get_remote_address

import app.db as db
import app.vision_db as vision_db
from app.config import require_task_type
from app.vision_model import detect, embed

DETECTION_REQUESTS = Counter(
    "detection_requests_total", "Total object detection requests"
)
DETECTION_LATENCY = Histogram(
    "detection_latency_seconds", "Object detection request latency in seconds"
)
limiter = Limiter(key_func=get_remote_address)


@asynccontextmanager
async def lifespan(app: FastAPI):
    require_task_type("object_detection")
    db.init_pool()
    vision_db.seed_reference_detections_if_empty()
    vision_db.seed_reference_embeddings_if_empty()
    yield


app = FastAPI(
    title="Veille (vision)",
    description="ML Observability Platform — object detection API",
    lifespan=lifespan,
)
app.state.limiter = limiter
app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/metrics")
def metrics():
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)


@app.post("/predict")
@limiter.limit("10/minute")
def predict(request: Request, file: Annotated[UploadFile, File()]):
    t0 = time.perf_counter()
    suffix = pathlib.Path(file.filename or "image.jpg").suffix
    with tempfile.NamedTemporaryFile(suffix=suffix) as tmp:
        tmp.write(file.file.read())
        tmp.flush()
        detections = detect(tmp.name)
        embedding = embed(tmp.name)
    latency_s = time.perf_counter() - t0
    latency_ms = round(latency_s * 1000, 3)

    request_id = vision_db.insert_detection_request(
        detections, len(detections), latency_ms
    )
    if request_id is not None:
        vision_db.insert_detection_embedding(request_id, embedding)
    DETECTION_REQUESTS.inc()
    DETECTION_LATENCY.observe(latency_s)

    return {
        "detections": [
            {
                "class_name": d.class_name,
                "confidence": round(d.confidence, 4),
                "bbox": d.bbox,
            }
            for d in detections
        ],
        "latency_ms": latency_ms,
    }
