"""Validation du modèle sur les vraies données (data/processed).

Seuil de performance, format des sorties, déterminisme et cas limites.
Sans données, les tests sont ignorés en local ; en CI, REQUIRE_DATA=1 les rend obligatoires.
"""

import os
from pathlib import Path

import numpy as np
import pytest
import yaml

from src.api.main import to_frame
from src.api.schemas import EXAMPLE, CreditApplication
from src.models.train import TEST_PATH, TRAIN_PATH, build_pipeline, compute_metrics, load_data
from src.models.train import load_params as load_train_params

DATA_AVAILABLE = TRAIN_PATH.exists() and TEST_PATH.exists()

if not DATA_AVAILABLE and os.environ.get("REQUIRE_DATA") == "1":
    raise RuntimeError("REQUIRE_DATA=1 mais data/processed est absent : lancez dvc pull ou prepare")

pytestmark = pytest.mark.skipif(
    not DATA_AVAILABLE, reason="données absentes : dvc pull puis python -m src.data.prepare"
)


def min_auc() -> float:
    with open("params.yaml", encoding="utf-8") as handle:
        return yaml.safe_load(handle)["evaluate"]["min_auc"]


@pytest.fixture(scope="module")
def results():
    """Entraîne chaque modèle de params.yaml une fois pour tout le module."""
    params = load_train_params()
    x_train, y_train, x_test, y_test = load_data()
    out = {}
    for name, model_params in params["models"].items():
        pipeline = build_pipeline(name, model_params, params["random_seed"]).fit(x_train, y_train)
        y_score = pipeline.predict_proba(x_test)[:, 1]
        y_pred = pipeline.predict(x_test)
        out[name] = {
            "pipeline": pipeline,
            "y_score": y_score,
            "metrics": compute_metrics(y_test, y_pred, y_score),
        }
    write_ci_summary(out)
    return out


def write_ci_summary(results: dict) -> None:
    """Affiche les métriques dans le résumé du job GitHub Actions."""
    summary = os.environ.get("GITHUB_STEP_SUMMARY")
    if not summary:
        return
    lines = [
        "### Validation du modèle",
        "",
        f"Seuil de promotion : AUC ≥ {min_auc():.2f}",
        "",
        "| Modèle | ROC-AUC | Recall | Precision | F1 |",
        "|---|---|---|---|---|",
    ]
    for name, result in results.items():
        m = result["metrics"]
        values = " | ".join(f"{m[key]:.3f}" for key in ("roc_auc", "recall", "precision", "f1"))
        lines.append(f"| {name} | {values} |")
    Path(summary).open("a", encoding="utf-8").write("\n".join(lines) + "\n\n")


def best(results: dict) -> dict:
    return max(results.values(), key=lambda r: r["metrics"]["roc_auc"])


def test_best_model_meets_promotion_threshold(results):
    best_auc = best(results)["metrics"]["roc_auc"]
    assert best_auc >= min_auc(), f"meilleure AUC {best_auc:.3f} sous le seuil {min_auc():.2f}"


def test_every_model_beats_random_guessing(results):
    for name, result in results.items():
        assert result["metrics"]["roc_auc"] > 0.6, name


def test_outputs_are_valid_probabilities(results):
    for name, result in results.items():
        scores = result["y_score"]
        assert np.isfinite(scores).all(), name
        assert ((scores >= 0) & (scores <= 1)).all(), name


def test_training_is_deterministic(results):
    params = load_train_params()
    x_train, y_train, x_test, _ = load_data()
    name = "random_forest"
    again = build_pipeline(name, params["models"][name], params["random_seed"]).fit(
        x_train, y_train
    )
    np.testing.assert_allclose(again.predict_proba(x_test)[:, 1], results[name]["y_score"])


EDGE_CASES = {
    "valeurs minimales": {
        "duration_months": 1,
        "credit_amount": 1.0,
        "age": 18,
        "existing_credits": 1,
        "num_dependents": 0,
    },
    "valeurs maximales": {
        "duration_months": 120,
        "credit_amount": 1_000_000,
        "age": 100,
        "existing_credits": 10,
        "num_dependents": 10,
    },
    "catégorie rare": {"purpose": "A48", "other_debtors": "A102"},
}


@pytest.mark.parametrize("case", list(EDGE_CASES))
def test_edge_cases_through_api_schema(results, case):
    """Les bornes acceptées par l'API doivent produire une probabilité valide."""
    application = CreditApplication(**{**EXAMPLE, **EDGE_CASES[case]})
    frame = to_frame([application])
    for name, result in results.items():
        probability = result["pipeline"].predict_proba(frame)[0, 1]
        assert 0 <= probability <= 1, f"{name} / {case}"
