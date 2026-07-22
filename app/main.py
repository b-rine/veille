import time
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from slowapi import Limiter, _rate_limit_exceeded_handler
from slowapi.errors import RateLimitExceeded
from slowapi.util import get_remote_address

import app.db as db
import app.model as model_service
from app.schemas import PredictRequest, PredictResponse

limiter = Limiter(key_func=get_remote_address)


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
app.state.limiter = limiter
app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict", response_model=PredictResponse)
@limiter.limit("30/minute")
def predict(request: Request, req: PredictRequest):
    t0 = time.perf_counter()
    result = model_service.predict(req)
    latency_ms = round((time.perf_counter() - t0) * 1000, 3)
    db.insert_prediction(
        req.sepal_length,
        req.sepal_width,
        req.petal_length,
        req.petal_width,
        result.prediction,
        result.confidence,
        latency_ms,
    )
    return result
