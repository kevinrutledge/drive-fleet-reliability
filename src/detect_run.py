"""Run checkpoint feature selection on development data and one-shot held-out testing.

Feature definitions and ECOD scoring live in ``detect.py``; this CLI orchestrates
quarter splits, pools per-model metrics, and persists JSON reports.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

from detect import BUDGETS, EXTRA, RULE, Score, build_checkpoints, score_models, wilson

__all__ = ["FEATURE_SETS", "QUARTER_SPLITS", "main", "pooled"]

DATA_DIR = Path(__file__).resolve().parent.parent / "data"

# Temporal splits keep 2024->H1 2025 for feature selection and Q3 2025->Q2 2026 strictly held out.
QUARTER_SPLITS: dict[str, list[str]] = {
    "fit": ["Q1_2024", "Q2_2024", "Q3_2024", "Q4_2024"],
    "val": ["Q1_2025", "Q2_2025"],
    "dev": ["Q1_2024", "Q2_2024", "Q3_2024", "Q4_2024", "Q1_2025", "Q2_2025"],
    "test": ["Q3_2025", "Q4_2025", "Q1_2026", "Q2_2026"],
}

FEATURE_SETS: dict[str, list[str]] = {
    "rule_five": RULE,
    "rule_five_plus": RULE + EXTRA,
}


def summarize_budget(scores: list[Score], budget_index: int, budget: float, total_failures: int) -> dict[str, Any]:
    ecod_hits = sum(item.ecod_caught_at[budget_index] for item in scores)
    sum_hits = sum(item.sum_caught_at[budget_index] for item in scores)
    return {
        "budget": budget,
        "flagged": sum(item.flagged_at[budget_index] for item in scores),
        "ecod_recall": ecod_hits / total_failures,
        "ecod_recall_ci": wilson(ecod_hits, total_failures),
        "sum_recall": sum_hits / total_failures,
        "sum_recall_ci": wilson(sum_hits, total_failures),
    }


def pooled(scores: list[Score]) -> dict[str, Any]:
    """Pool failure recall, precision, and mean average precision across drive models."""
    total_failures = sum(item.failures for item in scores)
    total_flagged = sum(item.flagged for item in scores)
    rule_hits = sum(item.rule_caught for item in scores)
    ecod_hits = sum(item.ecod_caught for item in scores)
    model_count = len(scores)

    budgets_report = [
        summarize_budget(scores, index, budget, total_failures)
        for index, budget in enumerate(BUDGETS)
    ]
    return {
        "models": model_count,
        "failures": total_failures,
        "flagged": total_flagged,
        "rule_recall": rule_hits / total_failures,
        "rule_recall_ci": wilson(rule_hits, total_failures),
        "ecod_recall": ecod_hits / total_failures,
        "ecod_recall_ci": wilson(ecod_hits, total_failures),
        "rule_precision": rule_hits / total_flagged,
        "ecod_precision": ecod_hits / total_flagged,
        "ecod_mean_average_precision": sum(item.ecod_average_precision for item in scores) / model_count,
        "sum_mean_average_precision": sum(item.sum_average_precision for item in scores) / model_count,
        "budgets": budgets_report,
        "mean_base_rate": sum(item.base_rate for item in scores) / model_count,
    }


def ensure_checkpoints(split_name: str) -> Path:
    output_path = DATA_DIR / f"checkpoints_{split_name}.parquet"
    if not output_path.exists():
        quarter_paths = [DATA_DIR / "quarters" / f"{quarter}.parquet" for quarter in QUARTER_SPLITS[split_name]]
        counts = build_checkpoints(quarter_paths, output_path)
        print(split_name, counts, flush=True)
    return output_path


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def run_choose(results_dir: Path) -> None:
    fit_path = ensure_checkpoints("fit")
    val_path = ensure_checkpoints("val")
    report: dict[str, Any] = {}

    for feature_name, columns in FEATURE_SETS.items():
        scores = score_models(fit_path, val_path, columns)
        report[feature_name] = {"pooled": pooled(scores), "by_model": [asdict(item) for item in scores]}
        print(feature_name, json.dumps(report[feature_name]["pooled"], indent=2), flush=True)

    write_json(results_dir / "detector_validation.json", report)
    best_name = max(report, key=lambda name: report[name]["pooled"]["ecod_mean_average_precision"])
    write_json(
        results_dir / "detector_choice.json",
        {
            "features": best_name,
            "rule": "highest ECOD mean average precision on detector_validation.json",
        },
    )


def run_test(results_dir: Path) -> None:
    choice = json.loads((results_dir / "detector_choice.json").read_text(encoding="utf-8"))
    chosen_name = str(choice["features"])
    scores = score_models(ensure_checkpoints("dev"), ensure_checkpoints("test"), FEATURE_SETS[chosen_name])
    result: dict[str, Any] = {
        "features": chosen_name,
        "pooled": pooled(scores),
        "by_model": [asdict(item) for item in scores],
    }
    write_json(results_dir / "detector_test.json", result)
    print(json.dumps(result["pooled"], indent=2))


def main(stage: str | None = None) -> None:
    if stage is None:
        parser = argparse.ArgumentParser(description="Run ECOD checkpoint feature selection or held-out evaluation.")
        parser.add_argument("stage", choices=["choose", "test"])
        stage = parser.parse_args().stage

    results_dir = DATA_DIR / "results"
    results_dir.mkdir(exist_ok=True)
    if stage == "choose":
        run_choose(results_dir)
    elif stage == "test":
        run_test(results_dir)
    else:
        raise ValueError(f"Unsupported stage: {stage!r}")


if __name__ == "__main__":
    main()
