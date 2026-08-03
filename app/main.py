import time
from contextlib import asynccontextmanager

from fastapi import FastAPI, Response
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Histogram, generate_latest

import app.db as db
import app.model as model_service
from app.schemas import PredictRequest, PredictResponse

PREDICT_REQUESTS = Counter(
    "predict_requests_total", "Total prediction requests", ["class_name"]
)
PREDICT_LATENCY = Histogram(
    "predict_latency_seconds", "Prediction request latency in seconds"
)


@asynccontextmanager
async def lifespan(app: FastAPI):
    db.init_pool()
    db.seed_reference_if_empty()
    yield


app = FastAPI(
    title="Veille",
    description="ML Observability Platform — prediction API",
    lifespan=lifespan,
)


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/metrics")
def metrics():
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)


@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest):
    t0 = time.perf_counter()
    result = model_service.predict(req)
    latency_s = time.perf_counter() - t0
    latency_ms = round(latency_s * 1000, 3)
    db.insert_prediction(
        req.sepal_length,
        req.sepal_width,
        req.petal_length,
        req.petal_width,
        result.prediction,
        result.confidence,
        latency_ms,
    )
    PREDICT_REQUESTS.labels(class_name=result.class_name).inc()
    PREDICT_LATENCY.observe(latency_s)
    return result
