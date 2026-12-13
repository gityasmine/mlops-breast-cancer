"""API d'inférence au contrat stable, indépendante du backend de serving.

Le client n'appelle que la gateway :
  POST /predict   {"patients": [{<30 mesures>}, ...]}  -> diagnostic + probabilité par patiente
  GET  /health    état de la gateway ET du backend
  GET  /model     modèle actuellement servi (famille, run MLflow, seuil)
  GET  /schema    liste des 30 mesures attendues + exemple
  GET  /metrics   métriques Prometheus (requêtes, latence, erreurs, diagnostics, probabilités)

Seule la classe `MlflowBackend` connaît le backend (aujourd'hui `mlflow models serve`, endpoint
/invocations). Passer à BentoML, KServe, TorchServe... ne change que cette classe.
"""
from __future__ import annotations

import json
import logging
import math
import os
import time
from pathlib import Path

import httpx
from fastapi import FastAPI, HTTPException, Request, Response
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Histogram, generate_latest
from pydantic import BaseModel, Field, create_model, field_validator

BACKEND_URL = os.getenv("BACKEND_URL", "http://localhost:8080")
TIMEOUT_S = float(os.getenv("BACKEND_TIMEOUT_S", "10"))
MAX_PATIENTS = 100
SCHEMA = json.loads((Path(__file__).parent / "features.json").read_text())
FEATURES: list[str] = SCHEMA["features"]
log = logging.getLogger("uvicorn.error")

# ---------- Monitoring ----------
REQUESTS = Counter("gateway_requests_total", "Requêtes HTTP", ["endpoint", "status"])
LATENCY = Histogram("gateway_request_latency_seconds", "Latence des requêtes", ["endpoint"],
                    buckets=(0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5))
BACKEND_ERRORS = Counter("gateway_backend_errors_total", "Erreurs du backend", ["kind"])
PREDICTIONS = Counter("model_predictions_total", "Diagnostics rendus", ["label", "model_run_id"])
PROBA = Histogram("model_probability_malignant", "Distribution de P(malin) (suivi de dérive)",
                  buckets=[i / 10 for i in range(1, 11)])

# ---------- Contrat public ----------
Patient = create_model("Patient", **{f: (float, Field(...)) for f in FEATURES})


class PredictRequest(BaseModel):
    patients: list[Patient] = Field(..., min_length=1, max_length=MAX_PATIENTS)  # type: ignore[valid-type]

    @field_validator("patients")
    @classmethod
    def finite(cls, v):
        for p in v:
            if any(not math.isfinite(x) for x in p.model_dump().values()):
                raise ValueError("valeurs non finies (NaN / inf) interdites")
        return v


class Prediction(BaseModel):
    diagnosis: str             # "malignant" | "benign"
    probability_malignant: float
    malignant: bool


class ModelInfo(BaseModel):
    family: str | None
    run_id: str | None
    decision_threshold: float


class PredictResponse(BaseModel):
    model: ModelInfo
    predictions: list[Prediction]
    latency_ms: float


# ---------- Adaptateur backend ----------
class BackendError(Exception):
    def __init__(self, status: int, detail: str):
        self.status, self.detail = status, detail


class MlflowBackend:
    name = "mlflow-pyfunc"

    def __init__(self, url: str):
        self.client = httpx.Client(base_url=url, timeout=TIMEOUT_S)

    def predict(self, records: list[dict]) -> tuple[ModelInfo, list[Prediction]]:
        try:
            r = self.client.post("/invocations", json={"dataframe_records": records})
        except httpx.HTTPError as e:
            BACKEND_ERRORS.labels("unreachable").inc()
            log.warning("backend injoignable : %s", e)
            raise BackendError(503, "backend d'inférence indisponible") from e
        if r.status_code != 200:
            BACKEND_ERRORS.labels(f"http_{r.status_code}").inc()
            log.warning("backend %s : %s", r.status_code, r.text[:300])
            raise BackendError(502, f"erreur du backend d'inférence (HTTP {r.status_code})")
        rows = r.json()["predictions"]
        info = ModelInfo(family=rows[0]["model_family"], run_id=rows[0]["model_run_id"],
                         decision_threshold=rows[0]["threshold"])
        preds = [Prediction(diagnosis=x["label"], probability_malignant=x["probability_malignant"],
                            malignant=bool(x["prediction"])) for x in rows]
        return info, preds

    def healthy(self) -> bool:
        try:
            return self.client.get("/ping", timeout=2).status_code == 200
        except httpx.HTTPError:
            return False


backend = MlflowBackend(BACKEND_URL)
app = FastAPI(title="Breast Cancer API", version="2.0",
              description="Aide au diagnostic (tumeur bénigne / maligne) à partir de 30 mesures cellulaires. "
                          "Projet pédagogique : ne remplace pas un avis médical.")


@app.middleware("http")
async def metrics_middleware(request: Request, call_next):
    t0 = time.perf_counter()
    response = await call_next(request)
    endpoint = request.url.path
    if endpoint != "/metrics":
        REQUESTS.labels(endpoint, str(response.status_code)).inc()
        LATENCY.labels(endpoint).observe(time.perf_counter() - t0)
    return response


@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest):
    t0 = time.perf_counter()
    try:
        info, preds = backend.predict([p.model_dump() for p in req.patients])
    except BackendError as e:
        raise HTTPException(status_code=e.status, detail=e.detail) from None
    for p in preds:
        PREDICTIONS.labels(p.diagnosis, info.run_id or "unknown").inc()
        PROBA.observe(p.probability_malignant)
    latency_ms = round((time.perf_counter() - t0) * 1000, 1)
    return PredictResponse(model=info, predictions=preds, latency_ms=latency_ms)


@app.get("/health")
def health():
    if not backend.healthy():
        raise HTTPException(status_code=503, detail={"status": "degraded", "backend": backend.name})
    return {"status": "ok", "backend": backend.name}


@app.get("/model", response_model=ModelInfo)
def model():
    """Le backend MLflow n'expose pas de route de métadonnées : on interroge le modèle sur l'exemple de
    référence, dont la sortie contient la famille, le run MLflow et le seuil."""
    try:
        info, _ = backend.predict([SCHEMA["reference_example"]])
    except BackendError as e:
        raise HTTPException(status_code=e.status, detail=e.detail) from None
    return info


@app.get("/schema")
def schema():
    return {"features": FEATURES, "example": {"patients": [SCHEMA["reference_example"]]}}


@app.get("/metrics")
def metrics():
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)
