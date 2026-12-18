"""Verify the README SVG summary figure stays aligned with committed results."""

from __future__ import annotations

import importlib.util
import sys
import types
from pathlib import Path


def _load_renderer() -> types.ModuleType:
    script_path = Path(__file__).resolve().parent.parent / "scripts" / "render_figure.py"
    spec = importlib.util.spec_from_file_location("render_figure", script_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_svg_figure_matches_committed_artifact_and_clears_ci_whiskers() -> None:
    renderer = _load_renderer()
    svg = renderer.render_svg()

    for expected in ("40.3%", "32.8%", "14.0%", "8.5%", "95.1%", "896", "948"):
        assert expected in svg

    for row in renderer.HELD_OUT_BUDGETS:
        assert renderer.clear_label_y_pct(row.ecod_pct, row.ecod_high_pct) > row.ecod_high_pct
        assert renderer.clear_label_y_pct(row.sum_pct, row.sum_high_pct) > row.sum_high_pct

    committed = Path(__file__).resolve().parent.parent / "docs" / "figures" / "ecod-and-retirement.svg"
    assert committed.exists()
    assert committed.read_text(encoding="utf-8") == svg
