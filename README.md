# drive-fleet-reliability

Unsupervised SMART anomaly ranking (ECOD) and survival hazard analysis across 10 quarters of Backblaze Drive Stats (Q1 2024 to Q2 2026).

---

## 1. The Problem (Whiteboard First)

A storage fleet operator has hundreds of thousands of spinning disks reporting daily health counters (SMART attributes), yet can only pull and inspect a tiny fraction of drives each month before they fail.

- **What goes wrong with the obvious rule:** Backblaze's standard five-counter rule flags every drive where any of five error counters is above zero. On our held-out year, that flags **289,326 checkpoints** (0.83% precision) with no priority ordering, so a team with a 1% or 0.1% monthly review budget cannot tell which flagged drives to pull first.
- **Two hidden traps in the raw data:** Older Seagate drives wrap their power-on hour counter (`SMART 9`) back to zero near 78,180 hours, which looks like corrupted telemetry if left raw, and Backblaze proactively retires healthy drives starting at age six, distorting age-based wear-out models.

```mermaid
flowchart LR
    A["10 Quarters Backblaze SMART\n(25-32M rows/quarter)"] --> B["Data Hygiene\nUnwrap SMART 9 >10k hr drops\n4,442 -> 117 dropped drives"]
    B --> C["Chronological Splits\nFit: 2024 | Val: H1 2025\nHeld-out test: Q3 2025-Q2 2026"]
    C --> D["Track A: Hazard Audit\nConstant AFR vs Weibull vs Age Bands"]
    C --> E["Track B: Monthly Ranking\nPer-model ECOD vs Counter Sum\nTop 0.1% / 0.5% / 1.0% budgets"]
```

---

## 2. Simplify (Baseline First)

Before adding complexity, both tracks anchor on the simplest defensible baseline:

1. **Anomaly ranking baseline:** Sum the five SMART error counters (`SMART 5, 187, 188, 197, 198`) and inspect the highest sums first. The single modeling upgrade is **per-model ECOD** (Empirical Cumulative Distribution Outlier Detection) on `log(1 + count)`: it estimates empirical tail rarity per drive model with zero failure labels and no hyperparameters to overfit.
2. **Survival hazard baseline:** Predict next-period failures from each drive model's constant annualized failure rate (AFR), then test whether age-aware Weibull or age-band hazards beat it once late entry is modeled properly.

---

## 3. Presentable Evidence

<p align="center">
  <img src="docs/figures/ecod-and-retirement.svg" alt="Held-out ECOD failure recall across review budgets compared against SMART counter sum and Backblaze healthy drive retirements by age" width="820" />
  <br />
  <em>Fig. 1. Held-out 30-day failure recall for per-model ECOD vs. SMART counter sum across top review budgets (left) and healthy drive retirement share by age band (right).</em>
</p>

Evaluated **once** on the held-out year (Q3 2025 to Q2 2026, 23 models for ECOD, 3,363 failures within 30 days, 0.18% base rate):

| Check | Measured Result | Baseline | What It Means |
| --- | ---: | ---: | --- |
| Top 0.1% review budget (3,506 drives) | **14.0%** `[12.9%, 15.3%]` | 8.5% `[7.6%, 9.5%]` | ECOD catches **1.65×** more imminent failures inside the tightest tier |
| Top 0.5% review budget (17,511 drives) | **31.7%** `[30.2%, 33.3%]` | 22.2% `[20.8%, 23.6%]` | **+9.5 pp** recall gain with non-overlapping 95% Wilson intervals |
| Top 1.0% review budget (35,032 drives) | **40.3%** `[38.7%, 42.0%]` | 32.8% `[31.2%, 34.4%]` | Four in ten 30-day failures land in the top 1% ECOD band |
| Mean average precision (mAP) | **0.089** | 0.064 | Ranking lift persists across the full score curve, not one cutoff |
| Hazard test deviance (24 models, 4,599 failures) | **896** (Constant AFR) | 948 (Weibull) | Constant AFR won because aging drives retire healthy (95.1% at age 9) |

---

## 4. Expound & Collaborate (Failure Modes & Where to Zoom In)

- **Circular evaluation caught on validation:** Comparing ECOD to Backblaze's yes/no rule at the rule's own flag count tied both at **76.5%** tautologically because all-zero drives receive ECOD's minimum score. Switching to fixed monthly review budgets (0.1%, 0.5%, 1.0%) revealed the ranking gain ([docs/detector.md](docs/detector.md)).
- **Feature selection before test:** Adding `SMART 199` and `SMART 12` lowered validation recall at every budget (41.2% → 38.7% at top 1%), so the five core counters were locked before scoring the held-out year.
- **Explicit limits:** The fleet is mostly spinning HDDs rather than SSD firmware error-management counters, and one operator's retirement schedule shapes old-age survival ([docs/hazard.md](docs/hazard.md)).
- **Zoom in together:**
  - Interactive budget and per-model explorer: [krutledge.com/apps/drive-fleet-reliability/](https://krutledge.com/apps/drive-fleet-reliability/)
  - Full ECOD protocol and Wilson intervals: [docs/detector.md](docs/detector.md)
  - Survival modeling and SMART 9 unwrapping: [docs/hazard.md](docs/hazard.md) · [src/lifetimes.py](src/lifetimes.py)

---

## Running & Verifying Locally

Data comes from [Backblaze Drive Stats](https://www.backblaze.com/cloud-storage/resources/hard-drive-test-data) (`data/` is git-ignored, while `download` fetches ~12 GB of zips and `ingest` writes Parquet in ~45s/quarter).

```bash
# Pipeline stages (run from src/)
../.venv/bin/python -m main download
../.venv/bin/python -m main ingest
../.venv/bin/python -m main lifetimes
../.venv/bin/python -m main hazard
../.venv/bin/python validate.py
../.venv/bin/python detect_run.py choose
../.venv/bin/python detect_run.py test

# Regenerate figure and run verification gates
uv run python scripts/render_figure.py
uv run python -m pytest
uv run ruff check
uv run mypy
```

## License

MIT. See [LICENSE](LICENSE).
