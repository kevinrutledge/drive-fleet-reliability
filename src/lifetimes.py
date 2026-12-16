"""Aggregate daily drive observations into one survival lifetime row per drive.

Computes entry and exit age in days from power-on hours (``smart_9_raw``) and
truncates observations after each drive's first failure. Model fitting and
scoring live in ``hazard.py``.
"""

from __future__ import annotations

from pathlib import Path

import duckdb

__all__ = ["build_lifetimes"]

HOURS_PER_DAY = 24.0

# Seagate ST8000DM002/ST6000DX000 counters wrap near 78,180 hours; larger drops are counter wraps, smaller are noise.
WRAP_DROP_HOURS = 10_000


def build_lifetimes(quarters: list[Path], out: Path) -> dict[str, int]:
    """Write a per-drive Parquet table to ``out`` and return attrition counts.

    Drops drives whose power-on hours are missing or fail to increase across the
    observed span, returning total, dropped, failure, and kept counts.
    """
    parquet_list = ", ".join(f"'{path}'" for path in quarters)

    with duckdb.connect() as con:
        con.execute(f"CREATE VIEW days AS SELECT * FROM read_parquet([{parquet_list}])")
        con.execute(
            f"""
            CREATE TABLE per_drive AS
            WITH first_failure AS (
                SELECT serial_number, min(date) AS failure_date
                FROM days
                WHERE failure = 1
                GROUP BY serial_number
            ),
            active_days AS (
                SELECT d.*
                FROM days d
                LEFT JOIN first_failure f USING (serial_number)
                WHERE f.failure_date IS NULL OR d.date <= f.failure_date
            ),
            stepped_hours AS (
                SELECT
                    serial_number,
                    date,
                    smart_9_raw,
                    lag(smart_9_raw) OVER (PARTITION BY serial_number ORDER BY date) AS previous_hours
                FROM active_days
                WHERE smart_9_raw IS NOT NULL
            ),
            unwrapped_hours AS (
                SELECT
                    serial_number,
                    date,
                    smart_9_raw + sum(
                        CASE
                            WHEN previous_hours - smart_9_raw > {WRAP_DROP_HOURS} THEN previous_hours
                            ELSE 0
                        END
                    ) OVER (PARTITION BY serial_number ORDER BY date) AS hours
                FROM stepped_hours
            ),
            observed AS (
                SELECT a.* EXCLUDE (smart_9_raw), u.hours AS smart_9_raw
                FROM active_days a
                LEFT JOIN unwrapped_hours u USING (serial_number, date)
            )
            SELECT
                serial_number,
                arg_min(model, date) AS model,
                arg_min(capacity_bytes, date) AS capacity_bytes,
                arg_min(datacenter, date) AS datacenter,
                min(date) AS first_date,
                max(date) AS last_date,
                arg_min(smart_9_raw, date) AS entry_hours,
                arg_max(smart_9_raw, date) AS exit_hours,
                count(*) AS days_seen,
                count(smart_9_raw) AS days_with_hours,
                max(failure) AS failed
            FROM observed
            GROUP BY serial_number
            """
        )
        con.execute(
            f"""
            COPY (
                SELECT
                    *,
                    entry_hours / {HOURS_PER_DAY} AS entry_age_days,
                    exit_hours / {HOURS_PER_DAY} AS exit_age_days
                FROM per_drive
                WHERE entry_hours IS NOT NULL
                  AND exit_hours IS NOT NULL
                  AND exit_hours > entry_hours
            ) TO '{out}' (FORMAT parquet)
            """
        )

        summary_row = con.execute(
            """
            SELECT
                count(*),
                count(*) FILTER (WHERE entry_hours IS NULL OR exit_hours IS NULL),
                count(*) FILTER (
                    WHERE entry_hours IS NOT NULL
                      AND exit_hours IS NOT NULL
                      AND exit_hours <= entry_hours
                ),
                sum(failed)
            FROM per_drive
            """
        ).fetchone()
        kept_row = con.execute(f"SELECT count(*), sum(failed) FROM read_parquet('{out}')").fetchone()
        assert summary_row is not None and kept_row is not None

    total_drives, missing_hours, non_increasing_hours, total_failures = summary_row
    kept_drives, kept_failures = kept_row
    return {
        "drives": int(total_drives),
        "missing_hours": int(missing_hours),
        "hours_not_increasing": int(non_increasing_hours),
        "failures": int(total_failures or 0),
        "kept": int(kept_drives),
        "kept_failures": int(kept_failures or 0),
    }
