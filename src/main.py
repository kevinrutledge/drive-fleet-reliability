"""Command-line entry point for the download, ingest, lifetimes, and hazard stages.

Validation comparisons live in ``validate.py`` and anomaly detection lives in
``detect_run.py``.
"""

from __future__ import annotations

import argparse
import json
import urllib.request
from pathlib import Path
from typing import Any

from hazard import as_dicts, evaluate, fit_models, summary
from ingest import ingest_quarter, sha256
from lifetimes import build_lifetimes

__all__ = ["DEV_QUARTERS", "TEST_QUARTERS", "main"]

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
DEV_QUARTERS = ("Q1_2024", "Q2_2024", "Q3_2024", "Q4_2024", "Q1_2025", "Q2_2025")
TEST_QUARTERS = ("Q3_2025", "Q4_2025", "Q1_2026", "Q2_2026")
BACKBLAZE_BASE_URL = "https://f001.backblazeb2.com/file/Backblaze-Hard-Drive-Data"


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def run_download() -> None:
    raw_dir = DATA_DIR / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    for quarter in (*DEV_QUARTERS, *TEST_QUARTERS):
        target_path = raw_dir / f"data_{quarter}.zip"
        if not target_path.exists():
            urllib.request.urlretrieve(f"{BACKBLAZE_BASE_URL}/data_{quarter}.zip", target_path)
        print(target_path)


def run_ingest() -> None:
    for zip_path in sorted((DATA_DIR / "raw").glob("data_Q*.zip")):
        output_path = ingest_quarter(zip_path, DATA_DIR / "quarters", DATA_DIR / "scratch")
        print(output_path)


def run_lifetimes() -> None:
    dev_paths = [DATA_DIR / "quarters" / f"{quarter}.parquet" for quarter in DEV_QUARTERS]
    print(build_lifetimes(dev_paths, DATA_DIR / "lifetimes_dev.parquet"))


def run_hazard() -> None:
    dev_path = DATA_DIR / "lifetimes_dev.parquet"
    test_path = DATA_DIR / "lifetimes_test.parquet"
    results_dir = DATA_DIR / "results"
    results_dir.mkdir(exist_ok=True)

    fits = fit_models(str(dev_path))
    write_json(
        results_dir / "hazard_fits.json",
        {"source": dev_path.name, "sha256": sha256(dev_path), "fits": as_dicts(fits)},
    )

    test_paths = [DATA_DIR / "quarters" / f"{quarter}.parquet" for quarter in TEST_QUARTERS]
    counts = build_lifetimes(test_paths, test_path)
    predictions = evaluate(fits, str(test_path))
    report = {
        "test_lifetimes": counts,
        "summary": summary(predictions),
        "by_model": as_dicts(predictions),
    }
    write_json(results_dir / "hazard_test.json", report)
    print(json.dumps(report["summary"], indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description="Run a Backblaze drive reliability pipeline stage.")
    parser.add_argument("stage", choices=["download", "ingest", "lifetimes", "hazard"])
    stage = parser.parse_args().stage

    if stage == "download":
        run_download()
    elif stage == "ingest":
        run_ingest()
    elif stage == "lifetimes":
        run_lifetimes()
    elif stage == "hazard":
        run_hazard()


if __name__ == "__main__":
    main()
