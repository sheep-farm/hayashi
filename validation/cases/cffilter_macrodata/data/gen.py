"""Write the quarterly US real GDP series distributed with statsmodels."""

import csv
import hashlib
from pathlib import Path

from statsmodels.datasets import macrodata

NOBS = 203
# SHA-256 of each value's shortest round-trip decimal followed by LF, in order.
VALUE_SHA256 = "8192deaa8f38f8fe8d63ac3cf1a4eb345b98ba22fa0664b27f5c9b16ddf2eed2"

data = macrodata.load_pandas().data
quarters = list(zip(data["year"].astype(int), data["quarter"].astype(int)))
expected = [(1959 + i // 4, 1 + i % 4) for i in range(NOBS)]
if quarters != expected:
    raise ValueError("Expected consecutive quarters from 1959Q1 to 2009Q3")

values = [repr(float(value)) for value in data["realgdp"]]
if any(float(value) <= 0 for value in values):
    raise ValueError("Expected strictly positive real GDP")
canonical = "".join(f"{value}\n" for value in values).encode("ascii")
if hashlib.sha256(canonical).hexdigest() != VALUE_SHA256:
    raise ValueError("Real GDP series differs from the recorded dataset")

path = Path(__file__).resolve().parent / "data.csv"
with path.open("w", newline="", encoding="ascii") as stream:
    writer = csv.writer(stream, lineterminator="\n")
    writer.writerow(["index", "realgdp"])
    writer.writerows((index, value) for index, value in enumerate(values, 1))
