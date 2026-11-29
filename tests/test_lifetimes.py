from datetime import date
from pathlib import Path

import duckdb

from ingest import COLUMNS
from lifetimes import build_lifetimes


def write_days(path: Path, rows: list[tuple[str, str, date, float | None, int]]) -> Path:
    con = duckdb.connect()
    cols = ", ".join(f"{name} {kind}" for name, kind in COLUMNS.items())
    con.execute(f"CREATE TABLE days ({cols})")
    for serial, model, day, hours, failure in rows:
        con.execute(
            "INSERT INTO days (serial_number, model, date, smart_9_raw, failure, datacenter) VALUES (?, ?, ?, ?, ?, 'dc')",
            [serial, model, day, hours, failure],
        )
    con.execute(f"COPY days TO '{path}' (FORMAT parquet)")
    return path


def lifetimes(tmp_path: Path, rows: list[tuple[str, str, date, float | None, int]]) -> tuple[dict, list[tuple]]:
    days = write_days(tmp_path / "days.parquet", rows)
    out = tmp_path / "lifetimes.parquet"
    counts = build_lifetimes([days], out)
    table = duckdb.connect().execute(
        f"SELECT serial_number, failed, entry_age_days, exit_age_days FROM read_parquet('{out}') ORDER BY 1"
    ).fetchall()
    return counts, table


def test_a_drive_that_fails_exits_at_its_failure_and_one_still_running_is_censored(tmp_path: Path) -> None:
    counts, table = lifetimes(tmp_path, [
        ("A", "m", date(2024, 1, 1), 2400.0, 0),
        ("A", "m", date(2024, 1, 2), 2424.0, 1),
        ("B", "m", date(2024, 1, 1), 480.0, 0),
        ("B", "m", date(2024, 1, 3), 528.0, 0),
    ])
    assert table == [("A", 1, 100.0, 101.0), ("B", 0, 20.0, 22.0)]
    assert counts["failures"] == 1


def test_rows_after_a_failure_are_ignored(tmp_path: Path) -> None:
    _, table = lifetimes(tmp_path, [
        ("A", "m", date(2024, 1, 1), 24.0, 0),
        ("A", "m", date(2024, 1, 2), 48.0, 1),
        ("A", "m", date(2024, 1, 9), 216.0, 0),
    ])
    assert table == [("A", 1, 1.0, 2.0)]


def test_drives_without_usable_hours_are_dropped_and_counted(tmp_path: Path) -> None:
    counts, table = lifetimes(tmp_path, [
        ("A", "m", date(2024, 1, 1), None, 0),
        ("A", "m", date(2024, 1, 2), None, 0),
        ("B", "m", date(2024, 1, 1), 500.0, 0),
        ("B", "m", date(2024, 1, 2), 400.0, 0),
        ("C", "m", date(2024, 1, 1), 24.0, 0),
        ("C", "m", date(2024, 1, 2), 48.0, 0),
    ])
    assert [row[0] for row in table] == ["C"]
    assert counts["missing_hours"] == 1
    assert counts["hours_not_increasing"] == 1


def test_a_power_on_counter_that_wraps_is_unwrapped(tmp_path: Path) -> None:
    counts, table = lifetimes(tmp_path, [
        ("A", "m", date(2024, 1, 1), 78150.0, 0),
        ("A", "m", date(2024, 1, 2), 78174.0, 0),
        ("A", "m", date(2024, 1, 3), 6.0, 0),
        ("A", "m", date(2024, 1, 4), 30.0, 1),
    ])
    assert table == [("A", 1, 78150.0 / 24, (78174.0 + 30.0) / 24)]
    assert counts["hours_not_increasing"] == 0
