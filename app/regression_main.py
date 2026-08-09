import time
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request, Response
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Histogram, generate_latest
from slowapi import Limiter, _rate_limit_exceeded_handler
from slowapi.errors import RateLimitExceeded
from slowapi.util import get_remote_address

import app.db as db
import app.regression_db as regression_db
import app.regression_model as regression_model
from app.config import get_config
from app.regression_schemas import RegressionPredictResponse
from app.schemas import validate_features

REGRESSION_REQUESTS = Counter(
    "regression_requests_total", "Total regression prediction requests"
)
REGRESSION_LATENCY = Histogram(
    "regression_latency_seconds", "Regression prediction request latency in seconds"
)
limiter = Limiter(key_func=get_remote_address)


@asynccontextmanager
async def lifespan(app: FastAPI):
    regression_model.warm_up()
    db.init_pool()
    regression_db.seed_regression_reference_if_empty()
    yield


app = FastAPI(
    title="Veille (regression)",
    description="ML Observability Platform — regression prediction API",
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


@app.post("/predict", response_model=RegressionPredictResponse)
@limiter.limit("30/minute")
def predict(request: Request, features: dict[str, float]):
    config = get_config()
    try:
        validate_features(features, config.feature_names)
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e)) from e

    t0 = time.perf_counter()
    result = regression_model.predict(features)
    latency_s = time.perf_counter() - t0
    latency_ms = round(latency_s * 1000, 3)
    regression_db.insert_regression_prediction(
        features=features,
        prediction=result.prediction,
        uncertainty=result.uncertainty,
        latency_ms=latency_ms,
    )
    REGRESSION_REQUESTS.inc()
    REGRESSION_LATENCY.observe(latency_s)
    return result
