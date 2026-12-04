"""Métriques Prometheus propres au modèle.

Les métriques HTTP (requêtes, latence, codes de retour) sont ajoutées par
prometheus-fastapi-instrumentator dans main.py.
"""

from prometheus_client import Counter, Gauge, Histogram

PREDICTIONS = Counter(
    "credit_predictions_total",
    "Prédictions servies, par classe prédite (1 = défaut)",
    ["prediction"],
)
DEFAULT_PROBABILITY = Histogram(
    "credit_default_probability",
    "Distribution des probabilités de défaut retournées par le modèle",
    buckets=[0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0],
)
MODEL_LOADED = Gauge("credit_model_loaded", "1 si un modèle champion est chargé, 0 sinon")
MODEL_VERSION = Gauge(
    "credit_model_version_info",
    "Version du modèle champion en service (valeur toujours 1)",
    ["version"],
)
MODEL_RELOADS = Counter(
    "credit_model_reloads_total",
    "Rechargements du modèle demandés via l'API, par résultat",
    ["status"],
)

# Séries créées à zéro pour que rate() et les tableaux de bord fonctionnent dès le démarrage
for label in ("0", "1"):
    PREDICTIONS.labels(prediction=label)
for status in ("success", "failure"):
    MODEL_RELOADS.labels(status=status)


def record_predictions(probabilities, labels) -> None:
    for probability, label in zip(probabilities, labels, strict=True):
        DEFAULT_PROBABILITY.observe(float(probability))
        PREDICTIONS.labels(prediction=str(int(label))).inc()


def set_model_version(version: str) -> None:
    MODEL_VERSION.clear()
    MODEL_VERSION.labels(version=version).set(1)
    MODEL_LOADED.set(1)
