# Christiano-Fitzgerald filter on log US real GDP

Validates `cffilter` at every observation, endpoints included, against
statsmodels. Background: releases up to and including 0.2.10-1 computed a
different filter
([#148](https://github.com/sheep-farm/hayashi/issues/148)); this case is the
regression guard for the repaired engine.

## Dataset

- **Name:** `statsmodels.datasets.macrodata`, column `realgdp`
- **Source:** FRED real GDP as distributed with statsmodels; `data/gen.py`
  writes it locally and checks it against a recorded SHA-256. No network fetch.
- **Licence:** public domain, as stated by the statsmodels dataset notice
- **Size:** 203 quarterly observations, 1959Q1 to 2009Q3

Both sides take the natural logarithm of the same written values.

## Analysis

Band-pass cycle of log real GDP keeping periods of 6 to 32 quarters, the
conventional business-cycle band, in two runs:

- `cffilter(df, y, low=6, high=32, drift=false)`
- `cffilter(df, yd, low=6, high=32, drift=true)`

## Reference implementation

- **Python:** `statsmodels.tsa.filters.cf_filter.cffilter(x, low=6, high=32,
  drift=...)`, cycle component. `drift` is always passed explicitly because the
  defaults differ: statsmodels uses `drift=True`, Hayashi `drift=false`.
- **R:** none declared. `mFilter::cffilter` implements the same filter but
  `mFilter` is not in `validation/renv.lock`; adding it is a separate
  dependency change.

The reference is classed `exact`: the same asymmetric random-walk filter, band
and drift convention on the same series. A single reference cannot rule out an
error shared by both implementations. Greeners' own regression tests compare
the same engine function against statsmodels and `mFilter` vectors.

## Compared quantities

407 labelled values: `cycle_nodrift_1..203`, `cycle_drift_1..203` and `nobs`.
The `std_err` column in the Hayashi CSV is a transport placeholder, not a
standard error.

## Tolerances and rationale

| Quantity | Tolerance | Rationale |
|---|---|---|
| cycle values | 1e-10 absolute | Linear filter of values near 10 in double precision; set before comparing, matching `decompose_simulated` |
| nobs | 0 | exact count |

## Observed results

Measured on Linux with statsmodels 0.14.6, maximum absolute difference from
the reference over all 203 observations:

| Engine | `drift=false` | `drift=true` | Values outside tolerance |
|---|---:|---:|---:|
| Greeners `dev` at `b7a34ec` (previous lock) | 3.92 | 1.04e-4 | 406 of 406 |
| Greeners `dev` at `000bb30` (repair commit; current `dev` includes it) | 2.9e-15 | 3.7e-15 | 0 of 406 |

The first row is why the case exists: with the old engine every value fails,
and without drift the error is several log points.

## Reproduce

From the repository root, with a built `hay` and the pinned Python
environment:

```bash
python validation/run.py --case cffilter_macrodata
python validation/run.py --check
```
