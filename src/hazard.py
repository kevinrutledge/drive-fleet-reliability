"""Fit and evaluate per-model drive failure hazard models under late entry.

Implements Backblaze's constant annualized failure rate (AFR) baseline, a
Weibull hazard model, and an empirical-Bayes one-year age-band model. Checkpoint
anomaly detection lives in ``detect.py``.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any

import duckdb
import numpy as np
from lifelines import WeibullFitter
from scipy.stats import chi2

__all__ = [
    "BandFit",
    "DriveFit",
    "Prediction",
    "as_dicts",
    "band_exposure",
    "evaluate",
    "evaluate_bands",
    "fit_bands",
    "fit_models",
    "poisson_deviance",
    "poisson_interval",
    "summary",
]

# Julian year length matches Backblaze's annualized failure rate reporting.
DAYS_PER_YEAR = 365.25
BAND_DAYS = DAYS_PER_YEAR

# Minimum sample thresholds exclude small drive models whose Weibull shape fits diverge.
MIN_DRIVES = 1000
MIN_FAILURES = 20

# Empirical-Bayes shrinkage strength (pseudo-failures borrowed from the fleet age-band rate).
PRIOR_FAILURES = 2.0

# Lower floor prevents division by zero in empty age bands.
MIN_RATE_EPSILON = 1e-9


@dataclass(frozen=True)
class DriveFit:
    model: str
    drives: int
    failures: int
    drive_years: float
    afr: float
    weibull_scale_days: float
    weibull_shape: float


@dataclass(frozen=True)
class Prediction:
    model: str
    drives: int
    drive_years: float
    observed: int
    expected_weibull: float
    expected_afr: float
    observed_low: float
    observed_high: float


@dataclass(frozen=True)
class BandFit:
    model: str
    rates: list[float]


@dataclass(frozen=True)
class ModelLifetimes:
    entry_days: np.ndarray
    exit_days: np.ndarray
    failed: np.ndarray


def poisson_interval(count: int, level: float = 0.95) -> tuple[float, float]:
    """Return the exact Garwood confidence interval for a Poisson ``count``.

    Parameters:
        count: Non-negative observed event count.
        level: Two-sided confidence level in (0, 1), default 0.95.

    Returns:
        ``(low, high)`` bounds on the Poisson mean.

    Examples:
        poisson_interval(0) -> (0.0, ~3.689)
        poisson_interval(10) -> (~4.795, ~18.390)
    """
    alpha = 1.0 - level

    # A Poisson mean cannot be negative, so zero observed events pins the lower bound at 0.0.
    if count == 0:
        low = 0.0
    else:
        low = float(chi2.ppf(alpha / 2, 2 * count) / 2)

    high = float(chi2.ppf(1 - alpha / 2, 2 * count + 2) / 2)

    return low, high


def load_lifetime_columns(lifetimes_path: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    query = (
        f"SELECT model, entry_age_days, exit_age_days, failed "
        f"FROM read_parquet('{lifetimes_path}') ORDER BY model"
    )
    with duckdb.connect() as con:
        columns = con.execute(query).fetchnumpy()
    return (
        np.asarray(columns["model"], dtype=object),
        np.asarray(columns["entry_age_days"], dtype=float),
        np.asarray(columns["exit_age_days"], dtype=float),
        np.asarray(columns["failed"], dtype=int),
    )


def group_lifetimes_by_model(lifetimes_path: str) -> dict[str, ModelLifetimes]:
    models, entry_days, exit_days, failed = load_lifetime_columns(lifetimes_path)
    grouped: dict[str, ModelLifetimes] = {}
    for model in sorted(set(models.tolist())):
        mask = models == model
        grouped[str(model)] = ModelLifetimes(
            entry_days=entry_days[mask],
            exit_days=exit_days[mask],
            failed=failed[mask],
        )
    return grouped


def fit_models(lifetimes: str, start_at_median: bool = False) -> list[DriveFit]:
    """Fit constant AFR and Weibull hazards for models meeting drive and failure minimums."""
    fits: list[DriveFit] = []
    for model, cohort in group_lifetimes_by_model(lifetimes).items():
        drive_count = len(cohort.entry_days)
        failure_count = int(cohort.failed.sum())
        if drive_count < MIN_DRIVES or failure_count < MIN_FAILURES:
            continue

        elapsed_days = cohort.exit_days - cohort.entry_days
        drive_years = float(elapsed_days.sum() / DAYS_PER_YEAR)

        # lifelines' default start collapsed four models near shape 0; median exit age with shape 1 is tested alongside.
        if start_at_median:
            median_exit_days = float(np.median(cohort.exit_days))
            initial_point = np.array([median_exit_days, 1.0])
        else:
            initial_point = None

        fitter = WeibullFitter().fit(
            cohort.exit_days,
            event_observed=cohort.failed,
            entry=cohort.entry_days,
            initial_point=initial_point,
        )
        annualized_rate = failure_count / drive_years

        fits.append(
            DriveFit(
                model=model,
                drives=drive_count,
                failures=failure_count,
                drive_years=drive_years,
                afr=annualized_rate,
                weibull_scale_days=float(fitter.lambda_),
                weibull_shape=float(fitter.rho_),
            )
        )
    return fits


def cumulative_hazard(fit: DriveFit, age_days: np.ndarray) -> np.ndarray:
    return np.asarray((age_days / fit.weibull_scale_days) ** fit.weibull_shape, dtype=float)


def evaluate(fits: list[DriveFit], lifetimes: str) -> list[Prediction]:
    """Score fitted AFR and Weibull models on ``lifetimes`` against observed failure counts."""
    grouped = group_lifetimes_by_model(lifetimes)
    predictions: list[Prediction] = []
    for fit in fits:
        cohort = grouped.get(fit.model)
        if cohort is None:
            continue

        elapsed_years = (cohort.exit_days - cohort.entry_days) / DAYS_PER_YEAR
        drive_years = float(elapsed_years.sum())
        observed = int(cohort.failed.sum())

        exit_hazard = cumulative_hazard(fit, cohort.exit_days)
        entry_hazard = cumulative_hazard(fit, cohort.entry_days)
        expected_weibull = float((exit_hazard - entry_hazard).sum())
        expected_afr = float(fit.afr * drive_years)
        observed_low, observed_high = poisson_interval(observed)
        predictions.append(
            Prediction(
                model=fit.model,
                drives=len(cohort.entry_days),
                drive_years=drive_years,
                observed=observed,
                expected_weibull=expected_weibull,
                expected_afr=expected_afr,
                observed_low=observed_low,
                observed_high=observed_high,
            )
        )
    return predictions


def poisson_deviance(observed: int, expected: float) -> float:
    """Return the Poisson deviance contribution for one model count."""
    if observed == 0:
        return 2.0 * expected
    return 2.0 * (observed * math.log(observed / expected) - (observed - expected))


def summary(predictions: list[Prediction]) -> dict[str, float]:
    """Aggregate observed counts, expected failures, deviance, and interval coverage."""
    return {
        "models": len(predictions),
        "observed": sum(item.observed for item in predictions),
        "expected_weibull": sum(item.expected_weibull for item in predictions),
        "expected_afr": sum(item.expected_afr for item in predictions),
        "deviance_weibull": sum(
            poisson_deviance(item.observed, item.expected_weibull) for item in predictions
        ),
        "deviance_afr": sum(
            poisson_deviance(item.observed, item.expected_afr) for item in predictions
        ),
        "inside_weibull": sum(
            item.observed_low <= item.expected_weibull <= item.observed_high for item in predictions
        ),
        "inside_afr": sum(
            item.observed_low <= item.expected_afr <= item.observed_high for item in predictions
        ),
    }


def as_dicts(items: list[Any]) -> list[dict[str, Any]]:
    return [asdict(item) for item in items]


def band_exposure(entry: np.ndarray, exit_: np.ndarray, bands: int) -> np.ndarray:
    """Return a ``(drives, bands)`` matrix of drive-years spent in each one-year age band."""
    edges = np.arange(bands + 1) * BAND_DAYS
    band_low = np.maximum(entry[:, None], edges[None, :-1])
    band_high = np.minimum(exit_[:, None], edges[None, 1:])
    return np.asarray(np.clip(band_high - band_low, 0.0, None) / DAYS_PER_YEAR, dtype=float)


def fit_bands(lifetimes: str, models: list[str], bands: int) -> tuple[list[BandFit], list[float]]:
    """Estimate per-model age-band failure rates shrunk toward the fleet rate per band."""
    labels, entry_days, exit_days, failed = load_lifetime_columns(lifetimes)
    exposure = band_exposure(entry_days, exit_days, bands)
    failure_band = np.minimum((exit_days // BAND_DAYS).astype(int), bands - 1)

    fleet_failures = np.bincount(failure_band[failed == 1], minlength=bands).astype(float)
    fleet_exposure = np.maximum(exposure.sum(axis=0), MIN_RATE_EPSILON)
    fleet_rate = fleet_failures / fleet_exposure
    prior_years = PRIOR_FAILURES / np.maximum(fleet_rate, MIN_RATE_EPSILON)

    fits: list[BandFit] = []
    for model in models:
        mask = labels == model
        model_failures = np.bincount(failure_band[mask & (failed == 1)], minlength=bands).astype(float)
        model_exposure = exposure[mask].sum(axis=0)
        shrunk_rates = (model_failures + PRIOR_FAILURES) / (model_exposure + prior_years)
        fits.append(BandFit(model=model, rates=shrunk_rates.tolist()))
    return fits, fleet_rate.tolist()


def evaluate_bands(fits: list[BandFit], lifetimes: str, bands: int) -> dict[str, float]:
    """Predict expected failures per model from fitted age-band rates."""
    labels, entry_days, exit_days, _ = load_lifetime_columns(lifetimes)
    exposure = band_exposure(entry_days, exit_days, bands)
    expected: dict[str, float] = {}
    for fit in fits:
        model_exposure = exposure[labels == fit.model]
        expected[fit.model] = float((model_exposure @ np.asarray(fit.rates, dtype=float)).sum())
    return expected
