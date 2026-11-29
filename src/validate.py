"""Compare the hazard candidates on a split inside the development quarters (fit on 2024, scored on the first
half of 2025), so model selection does not use the held-out year."""

import json
from pathlib import Path
from typing import Any

from hazard import evaluate, evaluate_bands, fit_bands, fit_models, poisson_deviance, poisson_interval

__all__ = ["compare"]

BANDS = 12


def compare(fit_path: Path, val_path: Path) -> dict:
    weibull = fit_models(str(fit_path))
    weibull_start = fit_models(str(fit_path), start_at_median=True)
    models = [f.model for f in weibull]
    bands, _ = fit_bands(str(fit_path), models, BANDS)
    base = {p.model: p for p in evaluate(weibull, str(val_path))}
    start = {p.model: p for p in evaluate(weibull_start, str(val_path))}
    banded = evaluate_bands(bands, str(val_path), BANDS)
    table: list[dict[str, Any]] = []
    for model, p in base.items():
        low, high = poisson_interval(p.observed)
        table.append({"model": model, "observed": p.observed, "afr": p.expected_afr, "weibull": p.expected_weibull,
                      "weibull_start": start[model].expected_weibull, "bands": banded[model], "low": low, "high": high})
    report: dict = {"models": len(table), "observed": sum(r["observed"] for r in table)}
    for name in ["afr", "weibull", "weibull_start", "bands"]:
        report[name] = {
            "expected": sum(r[name] for r in table),
            "deviance": sum(poisson_deviance(r["observed"], r[name]) for r in table),
            "inside": sum(r["low"] <= r[name] <= r["high"] for r in table),
        }
    report["shapes_start"] = {f.model: f.weibull_shape for f in weibull_start}
    report["by_model"] = table
    return report


if __name__ == "__main__":
    data = Path(__file__).resolve().parent.parent / "data"
    result = compare(data / "lifetimes_fit.parquet", data / "lifetimes_val.parquet")
    (data / "results" / "hazard_validation.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({k: v for k, v in result.items() if k not in ("by_model", "shapes_start")}, indent=2))
    print("collapsed shapes with the median start:", {m: s for m, s in result["shapes_start"].items() if s < 0.1})
