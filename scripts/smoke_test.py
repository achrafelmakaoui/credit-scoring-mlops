"""Test de bout en bout de la pile Docker démarrée (CI et démonstration).

Usage : python scripts/smoke_test.py [--api URL] [--prometheus URL] [--timeout 600]
N'utilise que la bibliothèque standard.
"""

import argparse
import json
import sys
import time
import urllib.error
import urllib.request

EXAMPLE = {
    "duration_months": 24,
    "credit_amount": 3500.0,
    "installment_rate": 3,
    "residence_since": 2,
    "age": 35,
    "existing_credits": 1,
    "num_dependents": 1,
    "checking_status": "A12",
    "credit_history": "A32",
    "purpose": "A43",
    "savings": "A61",
    "employment_since": "A73",
    "personal_status_sex": "A93",
    "other_debtors": "A101",
    "property": "A121",
    "other_installment_plans": "A143",
    "housing": "A152",
    "job": "A173",
    "telephone": "A192",
    "foreign_worker": "A201",
}


def request(url: str, payload: dict | None = None) -> tuple[int, str]:
    data = None if payload is None else json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=10) as response:
            return response.status, response.read().decode("utf-8")
    except urllib.error.HTTPError as error:
        return error.code, error.read().decode("utf-8")
    except (urllib.error.URLError, ConnectionError, TimeoutError):
        return 0, ""


def wait_for(description: str, check, timeout: float) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if check():
            print(f"OK   {description}")
            return
        time.sleep(5)
    raise AssertionError(f"délai dépassé ({timeout:.0f} s) : {description}")


def expect(condition: bool, description: str) -> None:
    if not condition:
        raise AssertionError(description)
    print(f"OK   {description}")


def prometheus_scrapes_api(prometheus: str) -> bool:
    status, body = request(f"{prometheus}/api/v1/targets")
    if status != 200:
        return False
    targets = json.loads(body)["data"]["activeTargets"]
    return any(
        t["labels"].get("job") == "credit-scoring-api" and t["health"] == "up" for t in targets
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--api", default="http://localhost:8000")
    parser.add_argument("--prometheus", default=None, help="ex. http://localhost:9090")
    parser.add_argument("--timeout", type=float, default=600, help="attente maximale en secondes")
    args = parser.parse_args()

    try:
        wait_for(
            "API prête (/ready = 200, modèle champion chargé)",
            lambda: request(f"{args.api}/ready")[0] == 200,
            args.timeout,
        )

        status, body = request(f"{args.api}/model-info")
        expect(status == 200, "/model-info répond")
        print(f"     modèle servi : version {json.loads(body)['model_version']}")

        status, body = request(f"{args.api}/predict", EXAMPLE)
        expect(status == 200, "/predict accepte une demande valide")
        prediction = json.loads(body)
        expect(0 <= prediction["default_probability"] <= 1, "probabilité entre 0 et 1")
        expect(prediction["prediction"] in (0, 1), "classe prédite 0 ou 1")

        status, _ = request(f"{args.api}/predict", {**EXAMPLE, "age": 5})
        expect(status == 422, "/predict rejette une entrée invalide (422)")

        status, body = request(f"{args.api}/metrics")
        expect(status == 200 and "credit_predictions_total" in body, "/metrics expose le modèle")

        if args.prometheus:
            wait_for(
                "Prometheus collecte l'API (cible UP)",
                lambda: prometheus_scrapes_api(args.prometheus),
                120,
            )
    except AssertionError as error:
        print(f"ÉCHEC {error}", file=sys.stderr)
        return 1

    print("Test de bout en bout réussi.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
