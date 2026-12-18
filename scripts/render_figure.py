"""Render the publication-grade SVG summary figure for drive-fleet-reliability.

Uses only the Python standard library so the figure reproduces identically
without extra plotting dependencies and stays crisp in both GitHub light and
dark themes.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

SVG_WIDTH = 960
SVG_HEIGHT = 430
LABEL_CLEARANCE_PCT = 2.4


@dataclass(frozen=True)
class BudgetBar:
    label: str
    ecod_pct: float
    ecod_low_pct: float
    ecod_high_pct: float
    sum_pct: float
    sum_low_pct: float
    sum_high_pct: float


@dataclass(frozen=True)
class RetirementPoint:
    age_bucket: str
    exit_share_pct: float


# Held-out year (Q3 2025 to Q2 2026) metrics recorded in docs/detector.md.
HELD_OUT_BUDGETS: tuple[BudgetBar, ...] = (
    BudgetBar("Top 0.1%", 14.0, 12.9, 15.3, 8.5, 7.6, 9.5),
    BudgetBar("Top 0.5%", 31.7, 30.2, 33.3, 22.2, 20.8, 23.6),
    BudgetBar("Top 1.0%", 40.3, 38.7, 42.0, 32.8, 31.2, 34.4),
)

# Healthy exit share by drive age recorded in docs/hazard.md.
RETIREMENT_WAVE: tuple[RetirementPoint, ...] = (
    RetirementPoint("< 5 yr", 0.6),
    RetirementPoint("6 yr", 10.7),
    RetirementPoint("7 yr", 16.5),
    RetirementPoint("8 yr", 60.2),
    RetirementPoint("9 yr", 95.1),
)


def clear_label_y_pct(value_pct: float, ci_high_pct: float) -> float:
    """Return a y-value strictly above both the bar top and its upper 95% CI cap."""
    return max(value_pct, ci_high_pct) + LABEL_CLEARANCE_PCT


def render_svg() -> str:
    """Build the two-panel ECOD recall + healthy retirement wave SVG document."""
    lines: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {SVG_WIDTH} {SVG_HEIGHT}" '
        f'width="{SVG_WIDTH}" height="{SVG_HEIGHT}" role="img" '
        'aria-label="Backblaze held-out ECOD failure recall vs counter sum and healthy retirement wave">',
        "  <defs>",
        "    <style>",
        "      .sans { font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Inter, sans-serif; }",
        "      .mono { font-family: 'JetBrains Mono', ui-monospace, SFMono-Regular, Menlo, monospace; }",
        "    </style>",
        "  </defs>",
        f'  <rect x="0.5" y="0.5" width="{SVG_WIDTH - 1}" height="{SVG_HEIGHT - 1}" rx="12" '
        'fill="#ffffff" stroke="#e2e8f0" />',
        # Header
        '  <text x="32" y="34" class="mono" font-size="11" font-weight="600" fill="#1d4ed8">'
        "HELD-OUT YEAR (Q3 2025 TO Q2 2026) · 23 DRIVE MODELS · 3,363 FAILURES WITHIN 30 DAYS</text>",
        '  <text x="32" y="59" class="sans" font-size="18" font-weight="700" fill="#0b1220">'
        "ECOD catches more failures at every budget; fleet retirements flatten age-based hazards</text>",
    ]

    # Left panel: ECOD vs Counter Sum (x: 58..460, y: 112..340)
    left_x0, left_x1 = 68.0, 452.0
    y_top, y_bottom = 116.0, 336.0
    max_pct = 50.0

    def map_left_y(pct: float) -> float:
        return y_bottom - (pct / max_pct) * (y_bottom - y_top)

    lines.append(
        '  <text x="32" y="92" class="sans" font-size="13" font-weight="700" fill="#0b1220">'
        "A. 30-day failure recall by monthly inspection budget (95% Wilson CI)</text>"
    )
    # Legend for Left panel
    lines.extend(
        [
            '  <rect x="32" y="101" width="10" height="10" rx="2" fill="#1d4ed8" />',
            '  <text x="47" y="110" class="sans" font-size="11" fill="#475569">ECOD (5 SMART counters)</text>',
            '  <rect x="196" y="101" width="10" height="10" rx="2" fill="#94a3b8" />',
            '  <text x="211" y="110" class="sans" font-size="11" fill="#475569">SMART Counter Sum</text>',
        ]
    )

    for tick in (0, 10, 20, 30, 40, 50):
        ty = map_left_y(float(tick))
        stroke = "#cbd5e1" if tick == 0 else "#e2e8f0"
        dash = "" if tick == 0 else ' stroke-dasharray="3 3"'
        lines.append(
            f'  <line x1="{left_x0:.1f}" y1="{ty:.1f}" x2="{left_x1:.1f}" y2="{ty:.1f}" stroke="{stroke}"{dash} />'
        )
        lines.append(
            f'  <text x="{left_x0 - 8:.1f}" y="{ty + 4:.1f}" text-anchor="end" class="mono" font-size="10" fill="#64748b">{tick}%</text>'
        )

    group_step = (left_x1 - left_x0) / len(HELD_OUT_BUDGETS)
    bar_w = 34.0
    gap = 10.0
    for idx, row in enumerate(HELD_OUT_BUDGETS):
        cx = left_x0 + group_step * (idx + 0.5)
        ecod_x = cx - gap / 2 - bar_w
        sum_x = cx + gap / 2

        for bx, val, low, high, fill in (
            (ecod_x, row.ecod_pct, row.ecod_low_pct, row.ecod_high_pct, "#1d4ed8"),
            (sum_x, row.sum_pct, row.sum_low_pct, row.sum_high_pct, "#94a3b8"),
        ):
            top_y = map_left_y(val)
            bar_h = y_bottom - top_y
            lines.append(
                f'  <rect x="{bx:.1f}" y="{top_y:.1f}" width="{bar_w:.1f}" height="{bar_h:.1f}" rx="3" fill="{fill}" />'
            )
            # 95% Wilson CI whisker
            wx = bx + bar_w / 2
            low_y = map_left_y(low)
            high_y = map_left_y(high)
            lines.append(
                f'  <line x1="{wx:.1f}" y1="{low_y:.1f}" x2="{wx:.1f}" y2="{high_y:.1f}" stroke="#0b1220" stroke-width="1.5" />'
            )
            lines.append(
                f'  <line x1="{wx - 4:.1f}" y1="{low_y:.1f}" x2="{wx + 4:.1f}" y2="{low_y:.1f}" stroke="#0b1220" stroke-width="1.5" />'
            )
            lines.append(
                f'  <line x1="{wx - 4:.1f}" y1="{high_y:.1f}" x2="{wx + 4:.1f}" y2="{high_y:.1f}" stroke="#0b1220" stroke-width="1.5" />'
            )
            # Collision-free label strictly above upper CI cap
            label_y = map_left_y(clear_label_y_pct(val, high))
            lines.append(
                f'  <text x="{wx:.1f}" y="{label_y:.1f}" text-anchor="middle" class="mono" font-size="11" font-weight="600" fill="#0b1220">{val:.1f}%</text>'
            )

        lift = row.ecod_pct - row.sum_pct
        lines.append(
            f'  <text x="{cx:.1f}" y="{y_bottom + 18:.1f}" text-anchor="middle" class="sans" font-size="11" font-weight="600" fill="#0b1220">{row.label}</text>'
        )
        lines.append(
            f'  <text x="{cx:.1f}" y="{y_bottom + 33:.1f}" text-anchor="middle" class="mono" font-size="10" font-weight="600" fill="#047857">+{lift:.1f} pp</text>'
        )

    # Vertical divider
    lines.append('  <line x1="484" y1="86" x2="484" y2="372" stroke="#e2e8f0" />')

    # Right panel: Healthy Retirement Wave (x: 546..920, y: 116..336)
    right_x0, right_x1 = 552.0, 916.0

    def map_right_y(pct: float) -> float:
        return y_bottom - (pct / 105.0) * (y_bottom - y_top)

    lines.append(
        '  <text x="508" y="92" class="sans" font-size="13" font-weight="700" fill="#0b1220">'
        "B. Why Constant AFR (896) beat Weibull (948): retirement wave</text>"
    )
    lines.append(
        '  <text x="508" y="110" class="sans" font-size="11" fill="#475569">'
        "Healthy drives exit before wear-out (share of non-failing exits by age)</text>"
    )

    for tick in (0, 25, 50, 75, 100):
        ty = map_right_y(float(tick))
        stroke = "#cbd5e1" if tick == 0 else "#e2e8f0"
        dash = "" if tick == 0 else ' stroke-dasharray="3 3"'
        lines.append(
            f'  <line x1="{right_x0:.1f}" y1="{ty:.1f}" x2="{right_x1:.1f}" y2="{ty:.1f}" stroke="{stroke}"{dash} />'
        )
        lines.append(
            f'  <text x="{right_x0 - 8:.1f}" y="{ty + 4:.1f}" text-anchor="end" class="mono" font-size="10" fill="#64748b">{tick}%</text>'
        )

    step_r = (right_x1 - right_x0) / (len(RETIREMENT_WAVE) - 1)
    coords: list[tuple[float, float, RetirementPoint]] = []
    for idx, pt in enumerate(RETIREMENT_WAVE):
        px = right_x0 + step_r * idx
        py = map_right_y(pt.exit_share_pct)
        coords.append((px, py, pt))

    poly_points = " ".join(f"{px:.1f},{py:.1f}" for px, py, _ in coords)
    area_points = f"{right_x0:.1f},{y_bottom:.1f} {poly_points} {right_x1:.1f},{y_bottom:.1f}"
    lines.append(f'  <polygon points="{area_points}" fill="#d97706" fill-opacity="0.10" />')
    lines.append(f'  <polyline points="{poly_points}" fill="none" stroke="#d97706" stroke-width="2.5" />')

    for px, py, pt in coords:
        lines.append(
            f'  <circle cx="{px:.1f}" cy="{py:.1f}" r="4.5" fill="#d97706" stroke="#ffffff" stroke-width="1.5" />'
        )
        label_y = py - 10.0
        anchor = "end" if pt.age_bucket == "9 yr" else "middle"
        dx = -4.0 if pt.age_bucket == "9 yr" else 0.0
        lines.append(
            f'  <text x="{px + dx:.1f}" y="{label_y:.1f}" text-anchor="{anchor}" class="mono" font-size="11" font-weight="600" fill="#0b1220">{pt.exit_share_pct:.1f}%</text>'
        )
        lines.append(
            f'  <text x="{px:.1f}" y="{y_bottom + 18:.1f}" text-anchor="middle" class="sans" font-size="11" font-weight="600" fill="#0b1220">{pt.age_bucket}</text>'
        )

    lines.append(
        '  <text x="552" y="370" class="mono" font-size="10" fill="#475569">'
        "SMART 9 wrap unwrapping cut dropped drives: 4,442 -&gt; 117</text>"
    )

    # Bottom method footer
    lines.append(f'  <line x1="32" y1="388" x2="{SVG_WIDTH - 32}" y2="388" stroke="#e2e8f0" />')
    lines.append(
        '  <text x="32" y="410" class="sans" font-size="11.5" fill="#475569">'
        '<tspan font-weight="700" fill="#0b1220">Method: </tspan>'
        "30-day failure recall across 23 held-out drive models with 95% Wilson CIs (left), "
        "paired with cohort retirement share by drive age (right).</text>"
    )
    lines.append("</svg>\n")
    return "\n".join(lines)


def main() -> None:
    repo_root = Path(__file__).resolve().parent.parent
    out_path = repo_root / "docs" / "figures" / "ecod-and-retirement.svg"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(render_svg(), encoding="utf-8")
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
