from fastapi import FastAPI
from app.schemas import PredictRequest, PredictResponse
import app.model as model_service

app = FastAPI(title="Veille", description="ML Observability Platform — prediction API")


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest):
    return model_service.predict(req)
