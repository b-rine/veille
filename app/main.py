import time
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request, Response
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Histogram, generate_latest
from slowapi import Limiter, _rate_limit_exceeded_handler
from slowapi.errors import RateLimitExceeded
from slowapi.util import get_remote_address

import app.db as db
import app.model as model_service
from app.config import get_config
from app.schemas import PredictResponse, validate_features

PREDICT_REQUESTS = Counter(
    "predict_requests_total", "Total prediction requests", ["class_name"]
)
PREDICT_LATENCY = Histogram(
    "predict_latency_seconds", "Prediction request latency in seconds"
)
limiter = Limiter(key_func=get_remote_address)


@asynccontextmanager
async def lifespan(app: FastAPI):
    model_service.warm_up()
    db.init_pool()
    db.seed_reference_if_empty()
    yield


app = FastAPI(
    title="Veille",
    description="ML Observability Platform — prediction API",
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


@app.post("/predict", response_model=PredictResponse)
@limiter.limit("30/minute")
def predict(request: Request, features: dict[str, float]):
    config = get_config()
    try:
        validate_features(features, config.feature_names)
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e)) from e

    t0 = time.perf_counter()
    result = model_service.predict(features)
    latency_s = time.perf_counter() - t0
    latency_ms = round(latency_s * 1000, 3)
    db.insert_prediction(
        features=features,
        prediction=result.prediction,
        prediction_label=result.class_name,
        confidence=result.confidence,
        latency_ms=latency_ms,
    )
    PREDICT_REQUESTS.labels(class_name=result.class_name).inc()
    PREDICT_LATENCY.observe(latency_s)
    return result
