"""Fit per-model hazard models of drive failure by age with late entry: Backblaze's constant annualized failure
rate baseline, a Weibull hazard, and an age-band hazard. Each predicts expected failures over a drive's
observed span and is scored by Poisson deviance and the exact Poisson interval."""

import math
from dataclasses import asdict, dataclass

import duckdb
import numpy as np
from lifelines import WeibullFitter
from scipy.stats import chi2

__all__ = ["DriveFit", "Prediction", "evaluate", "fit_models", "poisson_interval"]

DAYS_PER_YEAR = 365.25
MIN_DRIVES = 1000
MIN_FAILURES = 20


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


def poisson_interval(count: int, level: float = 0.95) -> tuple[float, float]:
    """Return the exact (Garwood) interval for a Poisson count."""
    alpha = 1 - level
    low = 0.0 if count == 0 else chi2.ppf(alpha / 2, 2 * count) / 2
    high = chi2.ppf(1 - alpha / 2, 2 * count + 2) / 2
    return float(low), float(high)


def rows(lifetimes: str) -> list[tuple[str, float, float, int]]:
    query = f"SELECT model, entry_age_days, exit_age_days, failed FROM read_parquet('{lifetimes}') ORDER BY model"
    return duckdb.connect().execute(query).fetchall()


def fit_models(lifetimes: str, start_at_median: bool = False) -> list[DriveFit]:
    """Fit the constant rate and a Weibull hazard with late entry for each drive model with at least 1,000 drives
    and 20 failures."""
    by_model: dict[str, list[tuple[float, float, int]]] = {}
    for model, entry_age, exit_age, did_fail in rows(lifetimes):
        by_model.setdefault(model, []).append((entry_age, exit_age, did_fail))
    fits = []
    for model, items in sorted(by_model.items()):
        entry = np.array([i[0] for i in items])
        exit_ = np.array([i[1] for i in items])
        failed = np.array([i[2] for i in items])
        if len(items) < MIN_DRIVES or failed.sum() < MIN_FAILURES:
            continue
        drive_years = float((exit_ - entry).sum() / DAYS_PER_YEAR)
        # lifelines' default collapsed four models near shape 0, and median exit age and shape 1 also collapsed on dev.
        start = np.array([float(np.median(exit_)), 1.0]) if start_at_median else None
        fitter = WeibullFitter().fit(exit_, event_observed=failed, entry=entry, initial_point=start)
        fits.append(DriveFit(model, len(items), int(failed.sum()), drive_years, float(failed.sum() / drive_years),
                             float(fitter.lambda_), float(fitter.rho_)))
    return fits


def cumulative_hazard(fit: DriveFit, age_days: np.ndarray) -> np.ndarray:
    return (age_days / fit.weibull_scale_days) ** fit.weibull_shape


def evaluate(fits: list[DriveFit], lifetimes: str) -> list[Prediction]:
    """Return the expected failures each fit predicts for a model's drives over their observed spans, alongside the
    observed count and its exact Poisson interval."""
    by_model: dict[str, list[tuple[float, float, int]]] = {}
    for model, entry_age, exit_age, did_fail in rows(lifetimes):
        by_model.setdefault(model, []).append((entry_age, exit_age, did_fail))
    out = []
    for fit in fits:
        items = by_model.get(fit.model)
        if not items:
            continue
        entry = np.array([i[0] for i in items])
        exit_ = np.array([i[1] for i in items])
        observed = int(sum(i[2] for i in items))
        years = (exit_ - entry) / DAYS_PER_YEAR
        expected_weibull = float((cumulative_hazard(fit, exit_) - cumulative_hazard(fit, entry)).sum())
        low, high = poisson_interval(observed)
        out.append(Prediction(fit.model, len(items), float(years.sum()), observed, expected_weibull,
                              float(fit.afr * years.sum()), low, high))
    return out


def poisson_deviance(observed: int, expected: float) -> float:
    if observed == 0:
        return 2 * expected
    return 2 * (observed * math.log(observed / expected) - (observed - expected))


def summary(predictions: list[Prediction]) -> dict[str, float]:
    return {
        "models": len(predictions),
        "observed": sum(p.observed for p in predictions),
        "expected_weibull": sum(p.expected_weibull for p in predictions),
        "expected_afr": sum(p.expected_afr for p in predictions),
        "deviance_weibull": sum(poisson_deviance(p.observed, p.expected_weibull) for p in predictions),
        "deviance_afr": sum(poisson_deviance(p.observed, p.expected_afr) for p in predictions),
        "inside_weibull": sum(p.observed_low <= p.expected_weibull <= p.observed_high for p in predictions),
        "inside_afr": sum(p.observed_low <= p.expected_afr <= p.observed_high for p in predictions),
    }


def as_dicts(items: list) -> list[dict]:
    return [asdict(i) for i in items]


BAND_DAYS = 365.25
PRIOR_FAILURES = 2.0


def band_exposure(entry: np.ndarray, exit_: np.ndarray, bands: int) -> np.ndarray:
    """Return the years each drive spent in each one-year age band as a matrix of drives by bands."""
    edges = np.arange(bands + 1) * BAND_DAYS
    low = np.maximum(entry[:, None], edges[None, :-1])
    high = np.minimum(exit_[:, None], edges[None, 1:])
    return np.clip(high - low, 0, None) / DAYS_PER_YEAR


@dataclass(frozen=True)
class BandFit:
    model: str
    rates: list[float]


def fit_bands(lifetimes: str, models: list[str], bands: int) -> tuple[list[BandFit], list[float]]:
    """Estimate failures per drive-year in each one-year age band per model, shrinking each band toward the fleet
    rate for that band with a prior worth two failures so thin bands borrow from the fleet."""
    data = rows(lifetimes)
    entry = np.array([r[1] for r in data])
    exit_ = np.array([r[2] for r in data])
    failed = np.array([r[3] for r in data])
    exposure = band_exposure(entry, exit_, bands)
    fail_band = np.minimum((exit_ // BAND_DAYS).astype(int), bands - 1)
    fleet_failures = np.bincount(fail_band[failed == 1], minlength=bands).astype(float)
    fleet_rate = fleet_failures / np.maximum(exposure.sum(axis=0), 1e-9)
    labels = np.array([r[0] for r in data])
    fits = []
    for model in models:
        mask = labels == model
        f = np.bincount(fail_band[mask & (failed == 1)], minlength=bands).astype(float)
        e = exposure[mask].sum(axis=0)
        prior_years = PRIOR_FAILURES / np.maximum(fleet_rate, 1e-9)
        fits.append(BandFit(model, list((f + PRIOR_FAILURES) / (e + prior_years))))
    return fits, list(fleet_rate)


def evaluate_bands(fits: list[BandFit], lifetimes: str, bands: int) -> dict[str, float]:
    data = rows(lifetimes)
    labels = np.array([r[0] for r in data])
    entry = np.array([r[1] for r in data])
    exit_ = np.array([r[2] for r in data])
    exposure = band_exposure(entry, exit_, bands)
    return {fit.model: float((exposure[labels == fit.model] @ np.array(fit.rates)).sum()) for fit in fits}
