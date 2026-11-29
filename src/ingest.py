"""Reduce one Backblaze Drive Stats quarter (a zip of daily CSVs) to a Parquet table of the columns the analysis
reads. Because a quarter unpacks to about 12 GB, extract it to a scratch folder, read it once, and remove it
while keeping the downloaded zip so derived tables can be rebuilt."""

import hashlib
import json
import shutil
import zipfile
from pathlib import Path

import duckdb

__all__ = ["COLUMNS", "IngestError", "ingest_quarter", "sha256"]

IDENTITY = {
    "date": "DATE",
    "serial_number": "VARCHAR",
    "model": "VARCHAR",
    "capacity_bytes": "BIGINT",
    "failure": "INTEGER",
    "datacenter": "VARCHAR",
    "pod_id": "VARCHAR",
}
SMART = [1, 5, 9, 12, 173, 177, 187, 188, 194, 197, 198, 199, 231, 233, 241, 242]
COLUMNS = {**IDENTITY, **{f"smart_{n}_raw": "DOUBLE" for n in SMART}}
REQUIRED = ["date", "serial_number", "model", "failure", "smart_9_raw"]


class IngestError(Exception):
    pass


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def ingest_quarter(zip_path: Path, out_dir: Path, scratch: Path) -> Path:
    """Write `out_dir/<quarter>.parquet` and record the source zip hash in `out_dir/manifest.json`, so rerunning
    on an unchanged zip returns the existing table."""
    quarter = zip_path.stem.removeprefix("data_")
    out = out_dir / f"{quarter}.parquet"
    manifest_path = out_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
    source_hash = sha256(zip_path)
    if out.exists() and manifest.get(quarter, {}).get("sha256") == source_hash:
        return out

    target = scratch / quarter
    shutil.rmtree(target, ignore_errors=True)
    target.mkdir(parents=True)
    try:
        with zipfile.ZipFile(zip_path) as archive:
            members = [m for m in archive.namelist() if m.endswith(".csv") and "__MACOSX" not in m]
            archive.extractall(target, members)
        pattern = str(target / "**" / "*.csv")
        con = duckdb.connect()
        # SMART columns in daily CSVs vary across years and drive models, so combine files by column name.
        con.execute(f"CREATE VIEW raw AS SELECT * FROM read_csv('{pattern}', union_by_name = true, all_varchar = true)")
        present = {row[0] for row in con.execute("DESCRIBE raw").fetchall()}
        missing = [c for c in REQUIRED if c not in present]
        if missing:
            raise IngestError(f"{zip_path.name} lacks required columns {missing}")
        select = ", ".join(
            f"TRY_CAST({name} AS {kind}) AS {name}" if name in present else f"CAST(NULL AS {kind}) AS {name}"
            for name, kind in COLUMNS.items()
        )
        out_dir.mkdir(parents=True, exist_ok=True)
        partial = out.with_suffix(".parquet.partial")
        con.execute(f"COPY (SELECT {select} FROM raw) TO '{partial}' (FORMAT parquet)")
        bad = con.execute(
            f"SELECT count(*) FROM read_parquet('{partial}') WHERE date IS NULL OR serial_number IS NULL"
        ).fetchone()
        rows = con.execute(f"SELECT count(*) FROM read_parquet('{partial}')").fetchone()
        assert bad is not None and rows is not None
        if bad[0]:
            raise IngestError(f"{zip_path.name} has {bad[0]} rows with no date or serial")
        partial.replace(out)
    finally:
        shutil.rmtree(target, ignore_errors=True)

    manifest[quarter] = {"sha256": source_hash, "rows": rows[0], "files": len(members)}
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    return out
