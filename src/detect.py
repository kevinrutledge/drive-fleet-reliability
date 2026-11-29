"""Fit an unsupervised ECOD detector per drive model on month-end SMART readings of hard drives. Compare it with
the sum of the five counters in Backblaze's rule (SMART 5, 187, 188, 197, 198) by recall of failures within
30 days at review budgets of the top 0.1, 0.5, and 1 percent of checkpoints."""

import math
from dataclasses import dataclass
from pathlib import Path

import duckdb
import numpy as np
from pyod.models.ecod import ECOD

__all__ = ["BUDGETS", "Score", "average_precision", "build_checkpoints", "caught_at", "score_models", "wilson"]

RULE = ["smart_5_raw", "smart_187_raw", "smart_188_raw", "smart_197_raw", "smart_198_raw"]
EXTRA = ["smart_199_raw", "smart_12_raw"]
HORIZON_DAYS = 30
BUDGETS = [0.001, 0.005, 0.01]
MIN_DRIVES = 1000
MIN_FAILURES = 10


def build_checkpoints(quarters: list[Path], out: Path) -> dict[str, int]:
    """Return one row per hard drive at each month-end, labeled by whether its first failure falls in the next
    30 days. Drop checkpoints whose 30-day window extends past the last day of data, and omit drive models that
    report no SMART 5 or 197 (SSDs)."""
    paths = ", ".join(f"'{p}'" for p in quarters)
    features = ", ".join(RULE + EXTRA)
    con = duckdb.connect()
    # Quarters total tens of millions of daily rows on a 16 GB machine, so spill to disk and drop insertion order.
    con.execute(f"SET temp_directory = '{out.parent / 'duckdb_tmp'}'")
    con.execute("SET preserve_insertion_order = false")
    con.execute(f"CREATE VIEW days AS SELECT * FROM read_parquet([{paths}])")
    end = con.execute("SELECT max(date) FROM days").fetchone()
    assert end is not None
    con.execute(f"""
        COPY (
            WITH month_ends AS (
                SELECT max(date) AS date FROM days GROUP BY date_trunc('month', date)
            ),
            failures AS (
                SELECT serial_number, min(date) AS failure_date FROM days WHERE failure = 1 GROUP BY serial_number
            ),
            checkpoint_rows AS (
                SELECT date, serial_number, model, {features} FROM days
                WHERE date IN (SELECT date FROM month_ends) AND date + INTERVAL {HORIZON_DAYS} DAY <= DATE '{end[0]}'
            ),
            hdd_models AS (
                SELECT model FROM checkpoint_rows GROUP BY model
                HAVING count(smart_5_raw) > 0.9 * count(*) AND count(smart_197_raw) > 0.9 * count(*)
            )
            SELECT c.*,
                   coalesce(f.failure_date > c.date AND f.failure_date <= c.date + INTERVAL {HORIZON_DAYS} DAY,
                            false)::INTEGER AS fails_soon
            FROM checkpoint_rows c
            JOIN hdd_models USING (model)
            LEFT JOIN failures f USING (serial_number)
            WHERE f.failure_date IS NULL OR f.failure_date > c.date
        ) TO '{out}' (FORMAT parquet)
    """)
    counts = con.execute(
        f"SELECT count(*), sum(fails_soon), count(DISTINCT model), count(DISTINCT date) FROM read_parquet('{out}')"
    ).fetchone()
    assert counts is not None
    con.close()
    return {"checkpoints": counts[0], "fails_soon": int(counts[1] or 0), "models": counts[2], "months": counts[3]}


def wilson(hits: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return 0.0, 1.0
    p = hits / n
    centre = p + z * z / (2 * n)
    spread = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (centre - spread) / (1 + z * z / n), (centre + spread) / (1 + z * z / n)


def average_precision(scores: np.ndarray, labels: np.ndarray) -> float:
    """Return the mean precision at each failure's rank, breaking score ties in a fixed order for reproducibility."""
    order = np.lexsort((np.arange(len(scores)), -scores))
    hits = labels[order]
    if hits.sum() == 0:
        return float("nan")
    precision = np.cumsum(hits) / np.arange(1, len(hits) + 1)
    return float(precision[hits == 1].mean())


@dataclass(frozen=True)
class Score:
    model: str
    rows: int
    failures: int
    flagged: int
    rule_caught: int
    ecod_caught: int
    ecod_average_precision: float
    sum_average_precision: float
    base_rate: float
    ecod_caught_at: list[int]
    sum_caught_at: list[int]
    flagged_at: list[int]


def load(path: Path, columns: list[str]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    query = f"SELECT model, {', '.join(columns)}, fails_soon FROM read_parquet('{path}') ORDER BY model, date, serial_number"
    table = duckdb.connect().execute(query).fetchnumpy()
    features = np.column_stack([np.nan_to_num(table[c].astype(float), nan=0.0) for c in columns])
    return np.asarray(table["model"]), np.log1p(np.clip(features, 0, None)), np.asarray(table["fails_soon"])


def caught_at(scores: np.ndarray, labels: np.ndarray, ks: list[int]) -> list[int]:
    order = np.lexsort((np.arange(len(scores)), -scores))
    return [int(labels[order[:k]].sum()) for k in ks]


def score_models(fit_path: Path, eval_path: Path, columns: list[str]) -> list[Score]:
    """Fit ECOD per drive model on unlabeled fit checkpoints and score the evaluation checkpoints. Report, per
    model, the failures caught at each review budget and the average precision for ECOD and the counter sum."""
    fit_models, fit_x, _ = load(fit_path, columns)
    eval_models, eval_x, eval_y = load(eval_path, columns)
    rule_idx = [columns.index(c) for c in RULE]
    scores = []
    for model in sorted(set(eval_models)):
        fit_mask = fit_models == model
        eval_mask = eval_models == model
        y = eval_y[eval_mask]
        if fit_mask.sum() < MIN_DRIVES or y.sum() < MIN_FAILURES:
            continue
        detector = ECOD()
        detector.fit(fit_x[fit_mask])
        s = detector.decision_function(eval_x[eval_mask])
        counts = np.expm1(eval_x[eval_mask][:, rule_idx])
        rule = (counts > 0).any(axis=1)
        counter_sum = counts.sum(axis=1)
        k = int(rule.sum())
        ks = [max(1, round(b * len(y))) for b in BUDGETS]
        top = np.lexsort((np.arange(len(s)), -s))[:k]
        scores.append(Score(model, int(eval_mask.sum()), int(y.sum()), k, int(y[rule].sum()), int(y[top].sum()),
                            average_precision(s, y), average_precision(counter_sum, y), float(y.mean()),
                            caught_at(s, y, ks), caught_at(counter_sum, y, ks), ks))
    return scores
