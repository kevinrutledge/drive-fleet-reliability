"""Reduce a Backblaze Drive Stats quarterly zip into a normalized Parquet table.

Downloads and downstream feature/lifetime aggregations live outside this module;
this file handles archive extraction, schema validation, and idempotent Parquet
writes keyed by the source zip's SHA-256 digest.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import zipfile
from pathlib import Path
from typing import Any

import duckdb

__all__ = ["COLUMNS", "IngestError", "ingest_quarter", "sha256"]

# Read in 1 MiB blocks so multi-gigabyte quarterly archives hash without buffering the whole file.
HASH_CHUNK_BYTES = 1 << 20

IDENTITY_COLUMNS: dict[str, str] = {
    "date": "DATE",
    "serial_number": "VARCHAR",
    "model": "VARCHAR",
    "capacity_bytes": "BIGINT",
    "failure": "INTEGER",
    "datacenter": "VARCHAR",
    "pod_id": "VARCHAR",
}

# SMART attributes used by Backblaze's failure rule, power-on age, and wear/temperature diagnostics.
SMART_ATTRIBUTES = (1, 5, 9, 12, 173, 177, 187, 188, 194, 197, 198, 199, 231, 233, 241, 242)
COLUMNS: dict[str, str] = {
    **IDENTITY_COLUMNS,
    **{f"smart_{attr}_raw": "DOUBLE" for attr in SMART_ATTRIBUTES},
}
REQUIRED_COLUMNS = ("date", "serial_number", "model", "failure", "smart_9_raw")


class IngestError(Exception):
    """Raised when a quarterly archive violates the expected schema or key invariants."""


def sha256(path: Path) -> str:
    """Return the hex SHA-256 digest of ``path``."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(HASH_CHUNK_BYTES):
            digest.update(chunk)
    return digest.hexdigest()


def load_manifest(manifest_path: Path) -> dict[str, Any]:
    if not manifest_path.exists():
        return {}
    return dict(json.loads(manifest_path.read_text(encoding="utf-8")))


def extract_quarter_csvs(zip_path: Path, scratch_dir: Path) -> list[str]:
    with zipfile.ZipFile(zip_path) as archive:
        csv_members = [
            name
            for name in archive.namelist()
            if name.endswith(".csv") and "__MACOSX" not in name
        ]
        archive.extractall(scratch_dir, csv_members)
    return csv_members


def build_projection_sql(present_columns: set[str]) -> str:
    expressions: list[str] = []
    for name, sql_type in COLUMNS.items():
        if name in present_columns:
            expressions.append(f"TRY_CAST({name} AS {sql_type}) AS {name}")
        else:
            expressions.append(f"CAST(NULL AS {sql_type}) AS {name}")
    return ", ".join(expressions)


def ingest_quarter(zip_path: Path, out_dir: Path, scratch: Path) -> Path:
    """Convert ``zip_path`` to ``out_dir/<quarter>.parquet`` and record its digest.

    Returns the existing Parquet file immediately when ``out_dir/manifest.json``
    already matches ``zip_path``'s SHA-256 hash. Raises :class:`IngestError` if
    required columns are missing or any output row lacks a date or serial number.
    """
    quarter = zip_path.stem.removeprefix("data_")
    output_path = out_dir / f"{quarter}.parquet"
    manifest_path = out_dir / "manifest.json"
    manifest = load_manifest(manifest_path)
    source_hash = sha256(zip_path)

    existing_entry = manifest.get(quarter, {})
    if output_path.exists() and existing_entry.get("sha256") == source_hash:
        return output_path

    # A quarterly archive unpacks to ~12 GB of daily CSVs, so extract to scratch and delete it right after.
    extract_dir = scratch / quarter
    shutil.rmtree(extract_dir, ignore_errors=True)
    extract_dir.mkdir(parents=True)
    try:
        csv_members = extract_quarter_csvs(zip_path, extract_dir)
        csv_glob = str(extract_dir / "**" / "*.csv")

        with duckdb.connect() as con:
            # Daily CSV schemas evolve across quarters and drive models, so align columns by name.
            con.execute(
                f"CREATE VIEW raw AS SELECT * FROM read_csv('{csv_glob}', union_by_name = true, all_varchar = true)"
            )
            present_columns = {row[0] for row in con.execute("DESCRIBE raw").fetchall()}
            missing_columns = [name for name in REQUIRED_COLUMNS if name not in present_columns]
            if missing_columns:
                raise IngestError(f"{zip_path.name} lacks required columns {missing_columns}")

            out_dir.mkdir(parents=True, exist_ok=True)
            partial_path = output_path.with_suffix(".parquet.partial")
            projection = build_projection_sql(present_columns)
            con.execute(f"COPY (SELECT {projection} FROM raw) TO '{partial_path}' (FORMAT parquet)")

            null_key_row = con.execute(
                f"SELECT count(*) FROM read_parquet('{partial_path}') WHERE date IS NULL OR serial_number IS NULL"
            ).fetchone()
            total_row = con.execute(f"SELECT count(*) FROM read_parquet('{partial_path}')").fetchone()
            assert null_key_row is not None and total_row is not None
            null_key_count = int(null_key_row[0])
            row_count = int(total_row[0])

            if null_key_count > 0:
                raise IngestError(f"{zip_path.name} has {null_key_count} rows with no date or serial")
            partial_path.replace(output_path)
    finally:
        shutil.rmtree(extract_dir, ignore_errors=True)

    manifest[quarter] = {"sha256": source_hash, "rows": row_count, "files": len(csv_members)}
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return output_path
