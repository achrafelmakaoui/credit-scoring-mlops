"""Cohérence de la supervision : configuration Prometheus, alertes et tableau de bord Grafana."""

import json
import re
from pathlib import Path

import yaml
from prometheus_client import REGISTRY

import src.api.metrics  # noqa: F401  (enregistre les métriques du modèle)

ROOT = Path(__file__).resolve().parent.parent
MONITORING = ROOT / "monitoring"


def read_yaml(path: Path) -> dict:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def dashboard() -> dict:
    path = MONITORING / "grafana" / "dashboards" / "credit-scoring.json"
    return json.loads(path.read_text(encoding="utf-8"))


def dashboard_queries() -> list[str]:
    return [t["expr"] for p in dashboard()["panels"] for t in p.get("targets", [])]


def alert_rules() -> list[dict]:
    rules = read_yaml(MONITORING / "prometheus" / "alerts.yml")
    return [rule for group in rules["groups"] for rule in group["rules"]]


def exposed_sample_names() -> set[str]:
    return {sample.name for metric in REGISTRY.collect() for sample in metric.samples}


def test_prometheus_scrapes_the_api_service():
    config = read_yaml(MONITORING / "prometheus" / "prometheus.yml")
    targets = [
        target
        for job in config["scrape_configs"]
        if job["job_name"] == "credit-scoring-api"
        for static in job["static_configs"]
        for target in static["targets"]
    ]
    assert targets == ["api:8000"]


def test_expected_alerts_are_defined():
    names = {rule["alert"] for rule in alert_rules()}
    assert {"ApiDown", "ModelNotLoaded", "HighErrorRate", "HighLatencyP95"} <= names


def test_every_alert_has_a_severity_and_summary():
    for rule in alert_rules():
        assert rule["labels"]["severity"] in {"warning", "critical"}
        assert rule["annotations"]["summary"]


def test_dashboard_uses_the_provisioned_datasource():
    datasources = read_yaml(
        MONITORING / "grafana" / "provisioning" / "datasources" / "prometheus.yml"
    )
    uid = datasources["datasources"][0]["uid"]
    for panel in dashboard()["panels"]:
        if panel["type"] != "row":
            assert panel["datasource"]["uid"] == uid, panel["title"]


def test_model_metrics_used_in_dashboard_and_alerts_exist():
    """Un renommage de métrique dans l'API casse ce test, pas le tableau de bord en silence."""
    queries = dashboard_queries() + [rule["expr"] for rule in alert_rules()]
    used = {name for query in queries for name in re.findall(r"\bcredit_[a-z_]+", query)}
    assert used, "aucune métrique du modèle utilisée"
    assert used <= exposed_sample_names()


def test_compose_runs_the_monitoring_stack():
    services = read_yaml(ROOT / "docker-compose.yml")["services"]
    assert {"prometheus", "grafana"} <= set(services)
    assert "9090:9090" in services["prometheus"]["ports"]
    assert "3000:3000" in services["grafana"]["ports"]
