"""Contrat de l'API gateway, avec un backend simulé (pas besoin de Docker)."""
import httpx
import pytest
from app import main
from fastapi.testclient import TestClient

EXAMPLE = main.SCHEMA["reference_example"]


def backend_ok(request: httpx.Request) -> httpx.Response:
    if request.url.path == "/ping":
        return httpx.Response(200)
    n = len(__import__("json").loads(request.content)["dataframe_records"])
    row = {"probability_malignant": 0.97, "prediction": 1, "label": "malignant", "threshold": 0.4,
           "model_family": "logreg", "model_run_id": "run123"}
    return httpx.Response(200, json={"predictions": [row] * n})


def set_backend(monkeypatch, handler):
    client = httpx.Client(base_url="http://backend", transport=httpx.MockTransport(handler))
    monkeypatch.setattr(main.backend, "client", client)


@pytest.fixture
def api(monkeypatch):
    set_backend(monkeypatch, backend_ok)
    return TestClient(main.app)


def test_predict_contract(api):
    r = api.post("/predict", json={"patients": [EXAMPLE, EXAMPLE]})
    assert r.status_code == 200
    body = r.json()
    assert body["model"] == {"family": "logreg", "run_id": "run123", "decision_threshold": 0.4}
    first = body["predictions"][0]
    assert first == {"diagnosis": "malignant", "probability_malignant": 0.97, "malignant": True}
    assert len(body["predictions"]) == 2


def test_missing_feature_is_rejected(api):
    bad = {k: v for k, v in EXAMPLE.items() if k != "mean_radius"}
    assert api.post("/predict", json={"patients": [bad]}).status_code == 422


def test_empty_and_too_many_patients(api):
    assert api.post("/predict", json={"patients": []}).status_code == 422
    assert api.post("/predict", json={"patients": [EXAMPLE] * 101}).status_code == 422


def test_backend_down_gives_503_without_internal_details(monkeypatch):
    def down(request):
        raise httpx.ConnectError("connexion refusée à model-backend:8080")
    set_backend(monkeypatch, down)
    r = TestClient(main.app).post("/predict", json={"patients": [EXAMPLE]})
    assert r.status_code == 503 and "model-backend" not in r.text


def test_backend_error_gives_502(monkeypatch):
    set_backend(monkeypatch, lambda req: httpx.Response(500, text="Traceback ..."))
    r = TestClient(main.app).post("/predict", json={"patients": [EXAMPLE]})
    assert r.status_code == 502 and "Traceback" not in r.text


def test_health_and_metrics(api):
    assert api.get("/health").json()["status"] == "ok"
    api.post("/predict", json={"patients": [EXAMPLE]})
    metrics = api.get("/metrics").text
    assert "gateway_requests_total" in metrics and 'model_predictions_total{label="malignant"' in metrics
