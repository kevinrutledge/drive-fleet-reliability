"""Compare candidate hazard models on an internal development split.

Fits on 2024 and scores on H1 2025 so model selection never touches the held-out
year (Q3 2025 through Q2 2026).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from hazard import (
    evaluate,
    evaluate_bands,
    fit_bands,
    fit_models,
    poisson_deviance,
    poisson_interval,
)

__all__ = ["compare"]

# Twelve one-year age bands span the observed drive ages in Backblaze's fleet.
AGE_BAND_COUNT = 12
COLLAPSED_SHAPE_THRESHOLD = 0.1
CANDIDATE_NAMES = ("afr", "weibull", "weibull_start", "bands")


def compare(fit_path: Path, val_path: Path) -> dict[str, Any]:
    """Fit AFR, Weibull, median-initialized Weibull, and age-band hazards and score on ``val_path``."""
    weibull_fits = fit_models(str(fit_path))
    median_start_fits = fit_models(str(fit_path), start_at_median=True)
    model_names = [fit.model for fit in weibull_fits]
    band_fits, _ = fit_bands(str(fit_path), model_names, AGE_BAND_COUNT)

    base_predictions = {pred.model: pred for pred in evaluate(weibull_fits, str(val_path))}
    median_predictions = {pred.model: pred for pred in evaluate(median_start_fits, str(val_path))}
    banded_expected = evaluate_bands(band_fits, str(val_path), AGE_BAND_COUNT)

    by_model: list[dict[str, Any]] = []
    for model, pred in base_predictions.items():
        low, high = poisson_interval(pred.observed)
        by_model.append(
            {
                "model": model,
                "observed": pred.observed,
                "afr": pred.expected_afr,
                "weibull": pred.expected_weibull,
                "weibull_start": median_predictions[model].expected_weibull,
                "bands": banded_expected[model],
                "low": low,
                "high": high,
            }
        )

    report: dict[str, Any] = {
        "models": len(by_model),
        "observed": sum(row["observed"] for row in by_model),
    }
    for name in CANDIDATE_NAMES:
        report[name] = {
            "expected": sum(row[name] for row in by_model),
            "deviance": sum(poisson_deviance(row["observed"], row[name]) for row in by_model),
            "inside": sum(row["low"] <= row[name] <= row["high"] for row in by_model),
        }
    report["shapes_start"] = {fit.model: fit.weibull_shape for fit in median_start_fits}
    report["by_model"] = by_model
    return report


def main() -> None:
    data_dir = Path(__file__).resolve().parent.parent / "data"
    result = compare(data_dir / "lifetimes_fit.parquet", data_dir / "lifetimes_val.parquet")
    (data_dir / "results" / "hazard_validation.json").write_text(
        json.dumps(result, indent=2) + "\n", encoding="utf-8"
    )
    overview = {key: value for key, value in result.items() if key not in ("by_model", "shapes_start")}
    print(json.dumps(overview, indent=2))
    collapsed = {
        model: shape
        for model, shape in result["shapes_start"].items()
        if shape < COLLAPSED_SHAPE_THRESHOLD
    }
    print("collapsed shapes with the median start:", collapsed)


if __name__ == "__main__":
    main()
