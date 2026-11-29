from pathlib import Path

import duckdb
import numpy as np
import pytest

from hazard import DriveFit, evaluate, fit_models, poisson_interval


def write_lifetimes(path: Path, model: str, entry: np.ndarray, exit_: np.ndarray, failed: np.ndarray) -> str:
    con = duckdb.connect()
    con.execute("CREATE TABLE t (model VARCHAR, entry_age_days DOUBLE, exit_age_days DOUBLE, failed INTEGER)")
    con.executemany("INSERT INTO t VALUES (?, ?, ?, ?)",
                    [(model, float(a), float(b), int(c)) for a, b, c in zip(entry, exit_, failed, strict=True)])
    con.execute(f"COPY t TO '{path}' (FORMAT parquet)")
    return str(path)


def weibull_drives(seed: int, n: int, scale: float, shape: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    life = scale * rng.weibull(shape, n)
    entry = rng.uniform(0, 1500, n)
    alive = life > entry
    entry, life = entry[alive], life[alive]
    end = entry + 540
    failed = (life <= end).astype(int)
    return entry, np.minimum(life, end), failed


def test_the_fit_recovers_a_wear_out_shape_from_late_entries(tmp_path: Path) -> None:
    entry, exit_, failed = weibull_drives(7, 60_000, scale=4000.0, shape=2.0)
    fits = fit_models(write_lifetimes(tmp_path / "l.parquet", "m", entry, exit_, failed))
    assert len(fits) == 1
    assert fits[0].weibull_shape == pytest.approx(2.0, rel=0.05)
    assert fits[0].weibull_scale_days == pytest.approx(4000.0, rel=0.05)


def test_expected_failures_are_the_cumulative_hazard_over_each_span(tmp_path: Path) -> None:
    fit = DriveFit("m", 1000, 20, 1.0, 0.5, weibull_scale_days=100.0, weibull_shape=1.0)
    path = write_lifetimes(tmp_path / "t.parquet", "m", np.array([0.0, 50.0]), np.array([10.0, 70.0]),
                           np.array([0, 1]))
    [prediction] = evaluate([fit], path)
    assert prediction.expected_weibull == pytest.approx(0.1 + 0.2)
    assert prediction.observed == 1
    assert prediction.expected_afr == pytest.approx(0.5 * 30 / 365.25)


def test_the_poisson_interval_matches_the_exact_tables() -> None:
    assert poisson_interval(0)[1] == pytest.approx(3.689, abs=1e-3)
    low, high = poisson_interval(10)
    assert low == pytest.approx(4.795, abs=1e-3)
    assert high == pytest.approx(18.390, abs=1e-3)


def test_band_exposure_splits_a_span_across_age_bands() -> None:
    from hazard import band_exposure
    years = band_exposure(np.array([300.0]), np.array([800.0]), bands=3)
    assert years[0] == pytest.approx(np.array([65.25, 365.25, 69.5]) / 365.25)


def test_a_thin_model_is_pulled_toward_the_fleet_rate(tmp_path: Path) -> None:
    from hazard import fit_bands
    con = duckdb.connect()
    con.execute("CREATE TABLE t (model VARCHAR, entry_age_days DOUBLE, exit_age_days DOUBLE, failed INTEGER)")
    big = [("big", 0.0, 365.0, int(i < 100)) for i in range(10_000)]
    thin = [("thin", 0.0, 365.0, 1)]
    con.executemany("INSERT INTO t VALUES (?, ?, ?, ?)", big + thin)
    path = tmp_path / "l.parquet"
    con.execute(f"COPY t TO '{path}' (FORMAT parquet)")
    fits, fleet = fit_bands(str(path), ["big", "thin"], bands=1)
    raw_thin = 1 / (365.0 / 365.25)
    assert fits[0].rates[0] == pytest.approx(100 / (10_000 * 365.0 / 365.25), rel=0.01)
    assert fleet[0] < fits[1].rates[0] < raw_thin
    assert fits[1].rates[0] == pytest.approx(3 / (365.0 / 365.25 + 2 / fleet[0]))


def test_band_expectations_sum_over_a_models_drives(tmp_path: Path) -> None:
    from hazard import BandFit, evaluate_bands
    path = write_lifetimes(tmp_path / "t.parquet", "m", np.array([0.0, 0.0]), np.array([365.25, 365.25]),
                           np.array([0, 0]))
    expected = evaluate_bands([BandFit("m", [0.1, 0.5])], str(path), bands=2)
    assert expected["m"] == pytest.approx(0.2)
