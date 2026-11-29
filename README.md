# drive-fleet-reliability

A personal prototype of fleet reliability analysis on Backblaze Drive Stats, the public daily SMART record of the drives in Backblaze's data centers. It pairs a hazard model of failure by drive age with an unsupervised ECOD detector that ranks drives by failure risk, with both evaluated on a held-out year (Q3 2025 to Q2 2026) after development on Q1 2024 to Q2 2025.

## Data Source

The analysis uses [Backblaze Drive Stats](https://www.backblaze.com/cloud-storage/resources/hard-drive-test-data). Backblaze asks users to cite it as the source, accept responsibility for how the data is used, and not sell the data itself. This repository stores no data (`data/` is ignored by git), and pipeline runs write results to `data/results/`.

## Results

On the held-out year, Backblaze's constant annualized failure rate per drive model predicted failures better than a Weibull hazard by age (Poisson deviance 896 against 948). A split inside development agreed (140 against 257 for the Weibull model and 281 for age bands). Backblaze retires drives from about age six, and failure does not keep rising with age among the drives that remain (details in `docs/hazard.md`).

In the top 1% of month-end checkpoints on the held-out year, ECOD on the five SMART counters of Backblaze's rule (SMART 5, 187, 188, 197, and 198) caught 40.3% (38.7 to 42.0) of drives failing within 30 days, against 32.8% (31.2 to 34.4) for ranking by the sum of those counters. In the top 0.1%, ECOD caught 14.0% against 8.5% (details in `docs/detector.md`).

## Running it

The project uses Python 3.12 with `uv`, DuckDB, PyOD, and `lifelines`. Run the pipeline commands from `src/` with the project's interpreter (`../.venv/bin/python`). The `download` stage fetches the ten quarters from Q1 2024 to Q2 2026 (about 12 GB of zips) while skipping any already present, and `ingest` reduces each quarter to a Parquet table in about 45 seconds a quarter.

```sh
# Pipeline stages (run from src/)
../.venv/bin/python -m main download
../.venv/bin/python -m main ingest
../.venv/bin/python -m main lifetimes
../.venv/bin/python -m main hazard
../.venv/bin/python validate.py
../.venv/bin/python detect_run.py choose
../.venv/bin/python detect_run.py test

# Tests and checks
uv run python -m pytest
uv run ruff check
uv run mypy
```

`lifetimes` builds the development per-drive table, `hazard` fits the hazard models on development and scores the held-out year once, and `validate.py` compares the hazard candidates on a split inside development. `detect_run.py choose` chooses the detector's features on a development split and records the choice, and `detect_run.py test` scores that choice once on the held-out year.

## Limits

The dataset is mostly hard drives, and the analysis uses SMART counters rather than SSD firmware error-management counts. One fleet's practice of retiring drives also shapes the old ages.
