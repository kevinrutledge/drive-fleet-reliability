import shutil
import zipfile
from pathlib import Path

import duckdb
import pytest

from ingest import COLUMNS, IngestError, ingest_quarter

FIXTURE = Path(__file__).parent / "fixtures" / "data_Q4_2025.zip"


def test_reduces_a_quarter_to_the_named_columns(tmp_path: Path) -> None:
    out = ingest_quarter(FIXTURE, tmp_path / "quarters", tmp_path / "scratch")
    con = duckdb.connect()
    names = [row[0] for row in con.execute(f"DESCRIBE SELECT * FROM read_parquet('{out}')").fetchall()]
    rows = con.execute(f"SELECT count(*), count(DISTINCT date) FROM read_parquet('{out}')").fetchone()
    assert names == list(COLUMNS)
    assert rows == (80, 2)
    assert not (tmp_path / "scratch" / "Q4_2025").exists()


def test_a_rerun_on_the_same_zip_keeps_the_table(tmp_path: Path) -> None:
    first = ingest_quarter(FIXTURE, tmp_path / "quarters", tmp_path / "scratch")
    stamp = first.stat().st_mtime_ns
    second = ingest_quarter(FIXTURE, tmp_path / "quarters", tmp_path / "scratch")
    assert second == first
    assert second.stat().st_mtime_ns == stamp


def test_a_quarter_without_power_on_hours_fails(tmp_path: Path) -> None:
    source = tmp_path / "src" / "data_Q4_2025"
    source.mkdir(parents=True)
    with zipfile.ZipFile(FIXTURE) as archive:
        text = archive.read("data_Q4_2025/2025-10-01.csv").decode()
    header, *rows = text.splitlines()
    drop = header.split(",").index("smart_9_raw")
    kept = [",".join(v for i, v in enumerate(line.split(",")) if i != drop) for line in [header, *rows]]
    (source / "2025-10-01.csv").write_text("\n".join(kept) + "\n")
    broken = tmp_path / "data_Q4_2025.zip"
    shutil.make_archive(str(broken.with_suffix("")), "zip", tmp_path / "src")
    with pytest.raises(IngestError, match="smart_9_raw"):
        ingest_quarter(broken, tmp_path / "quarters", tmp_path / "scratch")
