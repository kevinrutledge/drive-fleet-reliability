"""Command-line entry point for `python -m main` running the download, ingest, lifetimes, or hazard stage."""

import argparse
import json
import urllib.request
from pathlib import Path

from hazard import as_dicts, evaluate, fit_models, summary
from ingest import ingest_quarter, sha256
from lifetimes import build_lifetimes

DATA = Path(__file__).resolve().parent.parent / "data"
DEV = ["Q1_2024", "Q2_2024", "Q3_2024", "Q4_2024", "Q1_2025", "Q2_2025"]
TEST = ["Q3_2025", "Q4_2025", "Q1_2026", "Q2_2026"]
SOURCE = "https://f001.backblazeb2.com/file/Backblaze-Hard-Drive-Data"



def hazard() -> None:
    dev = DATA / "lifetimes_dev.parquet"
    test = DATA / "lifetimes_test.parquet"
    fits = fit_models(str(dev))
    results = DATA / "results"
    results.mkdir(exist_ok=True)
    (results / "hazard_fits.json").write_text(json.dumps(
        {"source": dev.name, "sha256": sha256(dev), "fits": as_dicts(fits)}, indent=2) + "\n")
    counts = build_lifetimes([DATA / "quarters" / f"{q}.parquet" for q in TEST], test)
    predictions = evaluate(fits, str(test))
    report = {"test_lifetimes": counts, "summary": summary(predictions), "by_model": as_dicts(predictions)}
    (results / "hazard_test.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report["summary"], indent=2))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["download", "ingest", "lifetimes", "hazard"])
    args = parser.parse_args()
    if args.stage == "download":
        (DATA / "raw").mkdir(parents=True, exist_ok=True)
        for quarter in DEV + TEST:
            target = DATA / "raw" / f"data_{quarter}.zip"
            if not target.exists():
                urllib.request.urlretrieve(f"{SOURCE}/data_{quarter}.zip", target)
            print(target)
    if args.stage == "ingest":
        for zip_path in sorted((DATA / "raw").glob("data_Q*.zip")):
            out = ingest_quarter(zip_path, DATA / "quarters", DATA / "scratch")
            print(out)
    if args.stage == "lifetimes":
        quarters = [DATA / "quarters" / f"{q}.parquet" for q in DEV]
        print(build_lifetimes(quarters, DATA / "lifetimes_dev.parquet"))
    if args.stage == "hazard":
        hazard()


if __name__ == "__main__":
    main()

