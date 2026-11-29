"""Build the checkpoint tables, select the detector's features on a development split (fit on 2024, scored on
H1 2025) and record the choice, then score the selected set once on the held-out year."""

import json
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Any

from detect import BUDGETS, EXTRA, RULE, Score, build_checkpoints, score_models, wilson

DATA = Path(__file__).resolve().parent.parent / "data"
Q = {
    "fit": ["Q1_2024", "Q2_2024", "Q3_2024", "Q4_2024"],
    "val": ["Q1_2025", "Q2_2025"],
    "dev": ["Q1_2024", "Q2_2024", "Q3_2024", "Q4_2024", "Q1_2025", "Q2_2025"],
    "test": ["Q3_2025", "Q4_2025", "Q1_2026", "Q2_2026"],
}
SETS = {"rule_five": RULE, "rule_five_plus": RULE + EXTRA}


def pooled(scores: list[Score]) -> dict:
    failures = sum(s.failures for s in scores)
    flagged = sum(s.flagged for s in scores)
    rule = sum(s.rule_caught for s in scores)
    ecod = sum(s.ecod_caught for s in scores)
    aps = [s.ecod_average_precision for s in scores]
    return {"models": len(scores), "failures": failures, "flagged": flagged,
            "rule_recall": rule / failures, "rule_recall_ci": wilson(rule, failures),
            "ecod_recall": ecod / failures, "ecod_recall_ci": wilson(ecod, failures),
            "rule_precision": rule / flagged, "ecod_precision": ecod / flagged,
            "ecod_mean_average_precision": sum(aps) / len(aps),
            "sum_mean_average_precision": sum(x.sum_average_precision for x in scores) / len(scores),
            "budgets": [{"budget": b,
                         "flagged": sum(x.flagged_at[i] for x in scores),
                         "ecod_recall": sum(x.ecod_caught_at[i] for x in scores) / failures,
                         "ecod_recall_ci": wilson(sum(x.ecod_caught_at[i] for x in scores), failures),
                         "sum_recall": sum(x.sum_caught_at[i] for x in scores) / failures,
                         "sum_recall_ci": wilson(sum(x.sum_caught_at[i] for x in scores), failures)}
                        for i, b in enumerate(BUDGETS)],
            "mean_base_rate": sum(s.base_rate for s in scores) / len(scores)}


def checkpoints(name: str) -> Path:
    out = DATA / f"checkpoints_{name}.parquet"
    if not out.exists():
        print(name, build_checkpoints([DATA / "quarters" / f"{q}.parquet" for q in Q[name]], out), flush=True)
    return out


def main(stage: str) -> None:
    results = DATA / "results"
    results.mkdir(exist_ok=True)
    if stage == "choose":
        fit, val = checkpoints("fit"), checkpoints("val")
        report: dict[str, Any] = {}
        for name, columns in SETS.items():
            scores = score_models(fit, val, columns)
            report[name] = {"pooled": pooled(scores), "by_model": [asdict(s) for s in scores]}
            print(name, json.dumps(report[name]["pooled"], indent=2), flush=True)
        (results / "detector_validation.json").write_text(json.dumps(report, indent=2) + "\n")
        best = max(report, key=lambda name: report[name]["pooled"]["ecod_mean_average_precision"])
        (results / "detector_choice.json").write_text(json.dumps(
            {"features": best, "rule": "highest ECOD mean average precision on detector_validation.json"}) + "\n")
    if stage == "test":
        chosen = json.loads((results / "detector_choice.json").read_text())["features"]
        scores = score_models(checkpoints("dev"), checkpoints("test"), SETS[chosen])
        result: dict[str, Any] = {"features": chosen, "pooled": pooled(scores), "by_model": [asdict(s) for s in scores]}
        (results / "detector_test.json").write_text(json.dumps(result, indent=2) + "\n")
        print(json.dumps(result["pooled"], indent=2))


if __name__ == "__main__":
    main(sys.argv[1])
