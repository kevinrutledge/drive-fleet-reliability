from datetime import date, timedelta
from pathlib import Path

import duckdb
import numpy as np
import pytest

from detect import RULE, average_precision, build_checkpoints, score_models, wilson
from ingest import COLUMNS


def write_days(path: Path, rows: list[dict]) -> Path:
    con = duckdb.connect()
    con.execute("CREATE TABLE days (" + ", ".join(f"{n} {k}" for n, k in COLUMNS.items()) + ")")
    for row in rows:
        names = ", ".join(row)
        con.execute(f"INSERT INTO days ({names}) VALUES ({', '.join('?' for _ in row)})", list(row.values()))
    con.execute(f"COPY days TO '{path}' (FORMAT parquet)")
    return path


def day(serial: str, d: date, failure: int = 0, model: str = "hdd") -> dict:
    return {"serial_number": serial, "model": model, "date": d, "failure": failure, "smart_5_raw": 0.0,
            "smart_197_raw": 0.0, "smart_9_raw": 1.0}


def test_a_checkpoint_is_labeled_by_a_failure_within_thirty_days(tmp_path: Path) -> None:
    start = date(2024, 1, 1)
    rows = [day("A", start + timedelta(days=i)) for i in range(70)]
    rows += [day("B", start + timedelta(days=i)) for i in range(45)] + [day("B", start + timedelta(days=45), failure=1)]
    out = tmp_path / "c.parquet"
    counts = build_checkpoints([write_days(tmp_path / "d.parquet", rows)], out)
    table = duckdb.connect().execute(f"SELECT serial_number, date, fails_soon FROM read_parquet('{out}') ORDER BY 1, 2").fetchall()
    assert table == [("A", date(2024, 1, 31), 0), ("B", date(2024, 1, 31), 1)]
    assert counts["fails_soon"] == 1


def test_wilson_matches_a_known_interval() -> None:
    low, high = wilson(10, 10)
    assert low == pytest.approx(0.722, abs=1e-3)
    assert high == pytest.approx(1.0)


def test_average_precision_of_a_perfect_and_a_reversed_ranking() -> None:
    labels = np.array([1, 0, 0, 1])
    assert average_precision(np.array([4.0, 1.0, 2.0, 3.0]), labels) == pytest.approx(1.0)
    assert average_precision(np.array([1.0, 4.0, 3.0, 2.0]), labels) == pytest.approx((1 / 3 + 2 / 4) / 2)


def test_ecod_is_compared_at_the_rules_flag_count(tmp_path: Path) -> None:
    rng = np.random.default_rng(3)
    n = 3000
    con = duckdb.connect()
    cols = ", ".join(f"{c} DOUBLE" for c in [*RULE, "smart_199_raw", "smart_12_raw"])
    con.execute(f"CREATE TABLE c (date DATE, serial_number VARCHAR, model VARCHAR, {cols}, fails_soon INTEGER)")
    rows = []
    for i in range(n):
        bad = i < 30
        values = [float(rng.integers(5, 50)) if bad else 0.0] + [0.0] * 4 + [0.0, float(rng.integers(1, 20))]
        rows.append([date(2024, 1, 31), f"S{i}", "hdd", *values, int(bad)])
    con.executemany(f"INSERT INTO c VALUES ({', '.join('?' for _ in rows[0])})", rows)
    path = tmp_path / "c.parquet"
    con.execute(f"COPY c TO '{path}' (FORMAT parquet)")
    [score] = score_models(path, path, [*RULE, "smart_199_raw", "smart_12_raw"])
    assert score.flagged == 30
    assert score.rule_caught == 30
    assert score.ecod_caught == 30


def test_caught_at_counts_failures_in_the_top_k() -> None:
    from detect import caught_at
    assert caught_at(np.array([0.9, 0.1, 0.8, 0.2]), np.array([1, 0, 0, 1]), [1, 2, 4]) == [1, 1, 2]
