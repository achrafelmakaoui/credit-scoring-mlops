"""Envoie des demandes de crédit aléatoires à l'API pour alimenter Prometheus et Grafana.

Usage : python scripts/simulate_traffic.py --duration 120 --rate 5
N'utilise que la bibliothèque standard : aucune installation nécessaire.
"""

import argparse
import json
import random
import time
import urllib.error
import urllib.request

CATEGORIES = {
    "checking_status": ["A11", "A12", "A13", "A14"],
    "credit_history": ["A30", "A31", "A32", "A33", "A34"],
    "purpose": ["A40", "A41", "A42", "A43", "A44", "A45", "A46", "A48", "A49", "A410"],
    "savings": ["A61", "A62", "A63", "A64", "A65"],
    "employment_since": ["A71", "A72", "A73", "A74", "A75"],
    "personal_status_sex": ["A91", "A92", "A93", "A94"],
    "other_debtors": ["A101", "A102", "A103"],
    "property": ["A121", "A122", "A123", "A124"],
    "other_installment_plans": ["A141", "A142", "A143"],
    "housing": ["A151", "A152", "A153"],
    "job": ["A171", "A172", "A173", "A174"],
    "telephone": ["A191", "A192"],
    "foreign_worker": ["A201", "A202"],
}


def random_application() -> dict:
    application = {
        "duration_months": random.randint(4, 72),
        "credit_amount": round(random.uniform(250, 18000), 2),
        "installment_rate": random.randint(1, 4),
        "residence_since": random.randint(1, 4),
        "age": random.randint(19, 75),
        "existing_credits": random.randint(1, 4),
        "num_dependents": random.randint(1, 2),
    }
    application.update({field: random.choice(codes) for field, codes in CATEGORIES.items()})
    return application


def post(url: str, payload: dict) -> int:
    request = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=10) as response:
            return response.status
    except urllib.error.HTTPError as error:
        return error.code
    except urllib.error.URLError:
        return 0


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://localhost:8000")
    parser.add_argument("--duration", type=int, default=120, help="durée en secondes")
    parser.add_argument("--rate", type=float, default=5, help="requêtes par seconde")
    parser.add_argument(
        "--invalid-share", type=float, default=0.1, help="part de requêtes invalides"
    )
    args = parser.parse_args()

    counts: dict[int, int] = {}
    deadline = time.monotonic() + args.duration
    while time.monotonic() < deadline:
        application = random_application()
        if random.random() < args.invalid_share:
            application["age"] = 5  # volontairement invalide : doit renvoyer 422
        status = post(f"{args.url}/predict", application)
        counts[status] = counts.get(status, 0) + 1
        time.sleep(1 / args.rate)

    summary = ", ".join(f"{code}: {n}" for code, n in sorted(counts.items()))
    print(f"Terminé. Réponses par code HTTP -> {summary}")
    if 0 in counts:
        print("Code 0 = API injoignable : vérifiez que la pile Docker est démarrée.")


if __name__ == "__main__":
    main()
