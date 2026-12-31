"""Generate a small deterministic synthetic credit-risk dataset (stdlib only)."""

import csv
import math
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SEED = 20261231


def sigmoid(value: float) -> float:
    if value >= 0:
        return 1.0 / (1.0 + math.exp(-value))
    exp = math.exp(value)
    return exp / (1.0 + exp)


def make_rows(count: int, rng: random.Random):
    rows = []
    for _ in range(count):
        age = round(rng.uniform(21.0, 65.0), 2)
        income = round(rng.uniform(25000.0, 160000.0), 2)
        debt_ratio = round(rng.uniform(0.05, 0.85), 3)
        # Latent risk: higher debt and older/younger extremes are riskier;
        # income is protective, with random noise from the Bernoulli draw.
        logit = -2.4 + 4.8 * debt_ratio - 0.000012 * income + 0.015 * age
        probability = sigmoid(logit)
        default = 1.0 if rng.random() < probability else 0.0
        risky_notes = [
            "late payments high debt stress",
            "new risky profile overdraft history",
            "missed payments high debt stress",
            "unstable income late payments",
        ]
        stable_notes = [
            "stable long-term client loyal low risk",
            "steady income long relationship",
            "stable low risk loyal client",
            "long relationship steady income",
        ]
        neutral_notes = [
            "new customer profile",
            "requested credit review",
            "existing account review",
            "recent address change",
        ]
        if default == 1.0:
            notes = rng.choice(
                risky_notes if rng.random() < 0.65 else neutral_notes
            )
        else:
            notes = rng.choice(
                stable_notes if rng.random() < 0.65 else neutral_notes
            )
        rows.append(
            {
                "age": age,
                "income": income,
                "debt_ratio": debt_ratio,
                "notes": notes,
                "default": default,
            }
        )
    return rows


def write_csv(path: Path, rows):
    fieldnames = ["age", "income", "debt_ratio", "notes", "default"]
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main():
    rng = random.Random(SEED)
    train = make_rows(120, rng)
    test = make_rows(40, rng)
    write_csv(ROOT / "train.csv", train)
    write_csv(ROOT / "test.csv", test)
    print(f"train={len(train)} test={len(test)} seed={SEED}")


if __name__ == "__main__":
    main()
