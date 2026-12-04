import numpy as np
import pytest
from fastapi.testclient import TestClient
from prometheus_client import REGISTRY

from src.api import main
from src.api.model import ModelInfo
from src.api.schemas import EXAMPLE

INFO = ModelInfo(name="credit-scoring", alias="champion", version="7", run_id="abc123")


class FakeModel:
    def predict_proba(self, x):
        p = np.full(len(x), 0.8)
        return np.column_stack([1 - p, p])


def value(name: str, labels: dict | None = None) -> float:
    return REGISTRY.get_sample_value(name, labels or {}) or 0.0


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(main, "load_champion", lambda: (FakeModel(), INFO))
    with TestClient(main.app) as test_client:
        yield test_client


def test_metrics_endpoint_is_exposed(client):
    response = client.get("/metrics")
    assert response.status_code == 200
    assert "http_requests_total" in response.text
    assert "credit_predictions_total" in response.text


def test_metrics_endpoint_is_hidden_from_docs(client):
    assert "/metrics" not in client.get("/openapi.json").json()["paths"]


def test_prediction_updates_model_metrics(client):
    defaults_before = value("credit_predictions_total", {"prediction": "1"})
    observed_before = value("credit_default_probability_count")

    client.post("/predict/batch", json={"applications": [EXAMPLE, EXAMPLE, EXAMPLE]})

    assert value("credit_predictions_total", {"prediction": "1"}) == defaults_before + 3
    assert value("credit_default_probability_count") == observed_before + 3


def test_invalid_request_is_not_counted_as_prediction(client):
    before = value("credit_default_probability_count")
    assert client.post("/predict", json={**EXAMPLE, "age": 5}).status_code == 422
    assert value("credit_default_probability_count") == before


def test_loaded_model_version_is_exposed(client):
    assert value("credit_model_loaded") == 1
    assert value("credit_model_version_info", {"version": "7"}) == 1


def test_failed_startup_reports_model_not_loaded(monkeypatch):
    def fail():
        raise RuntimeError("registre indisponible")

    monkeypatch.setattr(main, "load_champion", fail)
    with TestClient(main.app):
        assert value("credit_model_loaded") == 0


def test_reload_outcomes_are_counted(client, monkeypatch):
    success_before = value("credit_model_reloads_total", {"status": "success"})
    failure_before = value("credit_model_reloads_total", {"status": "failure"})

    assert client.post("/model/reload").status_code == 200

    def fail():
        raise RuntimeError("registre indisponible")

    monkeypatch.setattr(main, "load_champion", fail)
    assert client.post("/model/reload").status_code == 502

    assert value("credit_model_reloads_total", {"status": "success"}) == success_before + 1
    assert value("credit_model_reloads_total", {"status": "failure"}) == failure_before + 1
