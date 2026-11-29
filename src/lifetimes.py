"""Build one row per drive across a set of quarters, recording entry and exit age from power-on hours (SMART 9)
and failure status. Ignore rows after a drive's first failure, and drop and count drives whose hours are
missing or fall."""

from pathlib import Path

import duckdb

__all__ = ["build_lifetimes"]

HOURS_PER_DAY = 24.0
# ST8000DM002/ST6000DX000 wrap SMART 9 near 78,180 hours, so larger falls are wraps and smaller are bad data.
WRAP_DROP_HOURS = 10_000


def build_lifetimes(quarters: list[Path], out: Path) -> dict[str, int]:
    """Write the per-drive table and return counts of drives kept, dropped for missing hours, and dropped for
    falling hours, along with their failures."""
    paths = ", ".join(f"'{p}'" for p in quarters)
    con = duckdb.connect()
    con.execute(f"CREATE VIEW days AS SELECT * FROM read_parquet([{paths}])")
    con.execute(f"""
        CREATE TABLE per_drive AS
        WITH failed AS (
            SELECT serial_number, min(date) AS failure_date FROM days WHERE failure = 1 GROUP BY serial_number
        ),
        kept AS (
            SELECT d.* FROM days d LEFT JOIN failed f USING (serial_number)
            WHERE f.failure_date IS NULL OR d.date <= f.failure_date
        ),
        stepped AS (
            SELECT *, lag(smart_9_raw) OVER (PARTITION BY serial_number ORDER BY date) AS previous_hours
            FROM kept WHERE smart_9_raw IS NOT NULL
        ),
        unwrapped AS (
            SELECT serial_number, date, smart_9_raw + sum(
                CASE WHEN previous_hours - smart_9_raw > {WRAP_DROP_HOURS} THEN previous_hours ELSE 0 END
            ) OVER (PARTITION BY serial_number ORDER BY date) AS hours
            FROM stepped
        ),
        observed AS (
            SELECT k.* EXCLUDE (smart_9_raw), u.hours AS smart_9_raw
            FROM kept k LEFT JOIN unwrapped u USING (serial_number, date)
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
        FROM observed GROUP BY serial_number
    """)
    con.execute(f"""
        COPY (
            SELECT *, entry_hours / {HOURS_PER_DAY} AS entry_age_days, exit_hours / {HOURS_PER_DAY} AS exit_age_days
            FROM per_drive
            WHERE entry_hours IS NOT NULL AND exit_hours IS NOT NULL AND exit_hours > entry_hours
        ) TO '{out}' (FORMAT parquet)
    """)
    counts = con.execute("""
        SELECT
            count(*),
            count(*) FILTER (WHERE entry_hours IS NULL OR exit_hours IS NULL),
            count(*) FILTER (WHERE entry_hours IS NOT NULL AND exit_hours IS NOT NULL AND exit_hours <= entry_hours),
            sum(failed)
        FROM per_drive
    """).fetchone()
    assert counts is not None
    kept = con.execute(f"SELECT count(*), sum(failed) FROM read_parquet('{out}')").fetchone()
    assert kept is not None
    return {"drives": counts[0], "missing_hours": counts[1], "hours_not_increasing": counts[2],
            "failures": int(counts[3] or 0), "kept": kept[0], "kept_failures": int(kept[1] or 0)}
