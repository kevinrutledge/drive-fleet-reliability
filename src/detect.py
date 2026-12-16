"""Build month-end SMART checkpoints and score per-model ECOD failure detectors.

Compares unsupervised ECOD anomaly rankings against Backblaze's five-counter rule
(SMART 5, 187, 188, 197, 198) by 30-day failure recall across review budgets.
Stage orchestration and report persistence live in ``detect_run.py``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import duckdb
import numpy as np
from pyod.models.ecod import ECOD

__all__ = [
    "BUDGETS",
    "EXTRA",
    "RULE",
    "Score",
    "average_precision",
    "build_checkpoints",
    "caught_at",
    "score_models",
    "wilson",
]

# Five SMART counters used in Backblaze's empirical hard-drive failure rule.
RULE = ["smart_5_raw", "smart_187_raw", "smart_188_raw", "smart_197_raw", "smart_198_raw"]
EXTRA = ["smart_199_raw", "smart_12_raw"]

# Prediction horizon (days) and top-fraction checkpoint review budgets.
HORIZON_DAYS = 30
BUDGETS = [0.001, 0.005, 0.01]

# Minimum model cohort size for stable unsupervised tail-probability estimates.
MIN_DRIVES = 1000
MIN_FAILURES = 10

# Require 90% SMART 5/197 population coverage to exclude SSD models that omit HDD counters.
MIN_HDD_SMART_COVERAGE = 0.9

# Two-sided 95% normal quantile for Wilson binomial intervals.
WILSON_Z_95 = 1.96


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


def build_checkpoints(quarters: list[Path], out: Path) -> dict[str, int]:
    """Write month-end HDD checkpoints labeled for failure within 30 days.

    Drops checkpoints whose 30-day label window extends past the last day in
    ``quarters``, as well as models lacking SMART 5 or 197 coverage (SSDs).
    """
    parquet_list = ", ".join(f"'{path}'" for path in quarters)
    feature_columns = ", ".join(RULE + EXTRA)

    with duckdb.connect() as con:
        # Multi-quarter scans exceed 16 GB RAM if held in memory, so enable disk spill and unordered execution.
        con.execute(f"SET temp_directory = '{out.parent / 'duckdb_tmp'}'")
        con.execute("SET preserve_insertion_order = false")
        con.execute(f"CREATE VIEW days AS SELECT * FROM read_parquet([{parquet_list}])")

        last_day_row = con.execute("SELECT max(date) FROM days").fetchone()
        assert last_day_row is not None
        last_day = last_day_row[0]

        con.execute(
            f"""
            COPY (
                WITH month_ends AS (
                    SELECT max(date) AS date
                    FROM days
                    GROUP BY date_trunc('month', date)
                ),
                first_failures AS (
                    SELECT serial_number, min(date) AS failure_date
                    FROM days
                    WHERE failure = 1
                    GROUP BY serial_number
                ),
                checkpoint_rows AS (
                    SELECT date, serial_number, model, {feature_columns}
                    FROM days
                    WHERE date IN (SELECT date FROM month_ends)
                      AND date + INTERVAL {HORIZON_DAYS} DAY <= DATE '{last_day}'
                ),
                hdd_models AS (
                    SELECT model
                    FROM checkpoint_rows
                    GROUP BY model
                    HAVING count(smart_5_raw) > {MIN_HDD_SMART_COVERAGE} * count(*)
                       AND count(smart_197_raw) > {MIN_HDD_SMART_COVERAGE} * count(*)
                )
                SELECT
                    c.*,
                    coalesce(
                        f.failure_date > c.date AND f.failure_date <= c.date + INTERVAL {HORIZON_DAYS} DAY,
                        false
                    )::INTEGER AS fails_soon
                FROM checkpoint_rows c
                JOIN hdd_models USING (model)
                LEFT JOIN first_failures f USING (serial_number)
                WHERE f.failure_date IS NULL OR f.failure_date > c.date
            ) TO '{out}' (FORMAT parquet)
            """
        )

        counts_row = con.execute(
            f"""
            SELECT count(*), sum(fails_soon), count(DISTINCT model), count(DISTINCT date)
            FROM read_parquet('{out}')
            """
        ).fetchone()
        assert counts_row is not None

    checkpoints_count, fails_soon_count, model_count, month_count = counts_row
    return {
        "checkpoints": int(checkpoints_count),
        "fails_soon": int(fails_soon_count or 0),
        "models": int(model_count),
        "months": int(month_count),
    }


def wilson(hits: int, n: int, z: float = WILSON_Z_95) -> tuple[float, float]:
    """Return the Wilson score interval for ``hits`` successes out of ``n`` trials.

    Returns ``(0.0, 1.0)`` when ``n == 0`` so an empty denominator stays bounded.

    Examples:
        wilson(0, 0) -> (0.0, 1.0)
        wilson(10, 10) -> (~0.722, 1.0)
    """
    # Zero trials carry no information about the rate, so return the full unit interval.
    if n == 0:
        return 0.0, 1.0

    proportion = hits / n
    z_squared = z * z
    denominator = 1.0 + z_squared / n
    center = proportion + z_squared / (2 * n)
    variance_term = proportion * (1.0 - proportion) / n + z_squared / (4 * n * n)
    spread = z * math.sqrt(variance_term)

    lower_bound = (center - spread) / denominator
    upper_bound = (center + spread) / denominator

    return lower_bound, upper_bound


def rank_descending(scores: np.ndarray) -> np.ndarray:
    """Return indices sorted by descending score with deterministic index tie-breaking."""
    tie_breaker = np.arange(len(scores))
    sorted_indices = np.lexsort((tie_breaker, -scores))

    return np.asarray(sorted_indices, dtype=int)


def average_precision(scores: np.ndarray, labels: np.ndarray) -> float:
    """Return mean precision at each positive rank under deterministic tie-breaking.

    Returns ``nan`` when ``labels`` contains zero positives.
    """
    sorted_indices = rank_descending(scores)
    ranked_labels = labels[sorted_indices]

    # Average precision is undefined with zero positives; return NaN rather than dividing by zero.
    if ranked_labels.sum() == 0:
        return float("nan")

    cumulative_hits = np.cumsum(ranked_labels)
    ranks = np.arange(1, len(ranked_labels) + 1)
    precision_at_rank = cumulative_hits / ranks
    positive_precisions = precision_at_rank[ranked_labels == 1]

    return float(positive_precisions.mean())


def caught_at(scores: np.ndarray, labels: np.ndarray, ks: list[int]) -> list[int]:
    """Return how many positives appear in the top ``k`` ranked items for each ``k`` in ``ks``."""
    order = rank_descending(scores)
    return [int(labels[order[:k]].sum()) for k in ks]


def load_checkpoints(path: Path, columns: list[str]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    column_sql = ", ".join(columns)
    query = (
        f"SELECT model, {column_sql}, fails_soon "
        f"FROM read_parquet('{path}') ORDER BY model, date, serial_number"
    )
    with duckdb.connect() as con:
        table = con.execute(query).fetchnumpy()

    raw_features = np.column_stack(
        [np.nan_to_num(table[col].astype(float), nan=0.0) for col in columns]
    )
    log_features = np.log1p(np.clip(raw_features, 0.0, None))
    return (
        np.asarray(table["model"], dtype=object),
        np.asarray(log_features, dtype=float),
        np.asarray(table["fails_soon"], dtype=int),
    )


def score_single_model(
    model_name: str,
    model_fit_features: np.ndarray,
    model_eval_features: np.ndarray,
    labels: np.ndarray,
    rule_indices: list[int],
) -> Score:
    detector = ECOD()
    detector.fit(model_fit_features)
    ecod_scores = np.asarray(detector.decision_function(model_eval_features), dtype=float)

    # Invert log1p to recover non-negative SMART counter counts for Backblaze's rule baseline.
    rule_counts = np.expm1(model_eval_features[:, rule_indices])
    rule_flagged = (rule_counts > 0).any(axis=1)
    counter_sum = rule_counts.sum(axis=1)

    rule_flag_count = int(rule_flagged.sum())
    budget_counts = [max(1, round(budget * len(labels))) for budget in BUDGETS]
    top_at_rule_budget = rank_descending(ecod_scores)[:rule_flag_count]

    return Score(
        model=model_name,
        rows=len(labels),
        failures=int(labels.sum()),
        flagged=rule_flag_count,
        rule_caught=int(labels[rule_flagged].sum()),
        ecod_caught=int(labels[top_at_rule_budget].sum()),
        ecod_average_precision=average_precision(ecod_scores, labels),
        sum_average_precision=average_precision(counter_sum, labels),
        base_rate=float(labels.mean()),
        ecod_caught_at=caught_at(ecod_scores, labels, budget_counts),
        sum_caught_at=caught_at(counter_sum, labels, budget_counts),
        flagged_at=budget_counts,
    )


def score_models(fit_path: Path, eval_path: Path, columns: list[str]) -> list[Score]:
    """Fit an ECOD detector per model on ``fit_path`` and score ``eval_path``."""
    fit_models, fit_features, _ = load_checkpoints(fit_path, columns)
    eval_models, eval_features, eval_labels = load_checkpoints(eval_path, columns)
    rule_indices = [columns.index(col) for col in RULE]

    scores: list[Score] = []
    for model in sorted(set(eval_models.tolist())):
        fit_mask = fit_models == model
        eval_mask = eval_models == model
        labels = eval_labels[eval_mask]

        # Skip small cohorts whose tail estimates and top-k recall counts are unstable.
        if int(fit_mask.sum()) < MIN_DRIVES or int(labels.sum()) < MIN_FAILURES:
            continue

        model_score = score_single_model(
            model_name=str(model),
            model_fit_features=fit_features[fit_mask],
            model_eval_features=eval_features[eval_mask],
            labels=labels,
            rule_indices=rule_indices,
        )
        scores.append(model_score)

    return scores
