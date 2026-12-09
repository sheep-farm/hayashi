"""Full-sample Christiano-Fitzgerald reference; no Hayashi values enter this fit."""

import csv
import json
from pathlib import Path

import numpy as np
from statsmodels.tsa.filters.cf_filter import cffilter

DATA = Path(__file__).resolve().parents[1] / "data/data.csv"
NOBS = 203
LOW, HIGH = 6, 32


def load_series(path=DATA):
    with Path(path).open(newline="", encoding="ascii") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != ["index", "realgdp"]:
            raise ValueError("Expected index,realgdp columns")
        rows = list(reader)
    if [row["index"] for row in rows] != [str(i) for i in range(1, NOBS + 1)]:
        raise ValueError("Expected 203 chronologically ordered observations")
    series = np.array([float(row["realgdp"]) for row in rows])
    if not np.isfinite(series).all() or (series <= 0).any():
        raise ValueError("Expected finite, strictly positive real GDP")
    return series


def cycle(log_series, drift):
    # statsmodels defaults to drift=True and Hayashi to drift=false, so the
    # option is always passed explicitly.
    values, _ = cffilter(log_series, low=LOW, high=HIGH, drift=drift)
    values = np.asarray(values, dtype=float)
    if values.shape != (NOBS,) or not np.isfinite(values).all():
        raise ValueError("Expected a finite cycle for every observation")
    return values


def reference_output():
    log_series = np.log(load_series())
    values = {}
    for label, drift in (("nodrift", False), ("drift", True)):
        values.update(
            {f"cycle_{label}_{i}": float(value)
             for i, value in enumerate(cycle(log_series, drift), 1)}
        )
    values["nobs"] = NOBS
    return {"coefficients": values}


if __name__ == "__main__":
    print(json.dumps(reference_output(), allow_nan=False))
