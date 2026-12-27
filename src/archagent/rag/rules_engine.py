"""Deterministic Indian residential setbacks, coverage, FAR, and INR cost engine."""

from __future__ import annotations

import json
from pathlib import Path

from archagent.config import get_settings
from archagent.schemas import (
    ArchitecturalBrief,
    BuildableBounds,
    CostBreakdown,
    Direction,
    FinishTier,
    Setbacks,
)

# Indicative Indian residential setbacks (NBC 2016 / BBMP-style) matching knowledge_base/


def compute_setbacks(plot_width_ft: float, plot_length_ft: float) -> Setbacks:
    """Return mandatory setback deductions based on plot area tier."""
    area = plot_width_ft * plot_length_ft
    if area <= 650:
        sb = Setbacks(front_ft=3.0, rear_ft=2.0, left_ft=1.5, right_ft=1.5)
    elif area <= 1050:
        sb = Setbacks(front_ft=4.0, rear_ft=2.5, left_ft=2.0, right_ft=2.0)
    elif area <= 1600:
        sb = Setbacks(front_ft=5.0, rear_ft=3.0, left_ft=2.5, right_ft=2.5)
    elif area <= 2600:
        sb = Setbacks(front_ft=6.0, rear_ft=4.0, left_ft=3.5, right_ft=3.5)
    else:
        sb = Setbacks(front_ft=8.0, rear_ft=5.0, left_ft=4.5, right_ft=4.5)

    # Safety clamp for narrow/shallow plots so buildable box always remains habitable
    if plot_width_ft - (sb.left_ft + sb.right_ft) < 12.0:
        side = max(1.0, round((plot_width_ft - 12.0) / 2.0, 2))
        sb = sb.model_copy(update={"left_ft": side, "right_ft": side})
    if plot_length_ft - (sb.front_ft + sb.rear_ft) < 16.0:
        front = max(2.0, round((plot_length_ft - 16.0) * 0.6, 2))
        rear = max(1.5, round((plot_length_ft - 16.0) * 0.4, 2))
        sb = sb.model_copy(update={"front_ft": front, "rear_ft": rear})

    return sb


def compute_buildable_bounds(
    plot_width_ft: float,
    plot_length_ft: float,
    setbacks: Setbacks,
) -> BuildableBounds:
    """Compute exact buildable rectangle inside plot (y=0 is front/road edge)."""
    bx = round(setbacks.left_ft, 4)
    by = round(setbacks.front_ft, 4)
    bw = round(max(10.0, plot_width_ft - setbacks.left_ft - setbacks.right_ft), 4)
    bh = round(max(14.0, plot_length_ft - setbacks.front_ft - setbacks.rear_ft), 4)
    return BuildableBounds(x=bx, y=by, width=bw, height=bh)


RATE_TABLE_INR_PER_SQFT: dict[FinishTier, tuple[float, float]] = {
    "basic": (1450.0, 1750.0),
    "standard": (1850.0, 2350.0),
    "luxury": (2600.0, 3600.0),
}


def load_active_rate_table() -> dict[FinishTier, tuple[float, float]]:
    """Load editable local INR/sq.ft overrides from knowledge_base/cost_sheets/local_rates.json if present."""
    override_path: Path = get_settings().kb_dir / "cost_sheets" / "local_rates.json"
    if not override_path.exists():
        return RATE_TABLE_INR_PER_SQFT
    try:
        raw = json.loads(override_path.read_text(encoding="utf-8"))
        rates = raw.get("rates_inr_per_sqft", {})
        merged = dict(RATE_TABLE_INR_PER_SQFT)
        for tier in ("basic", "standard", "luxury"):
            pair = rates.get(tier)
            if isinstance(pair, list) and len(pair) == 2:
                lo, hi = float(pair[0]), float(pair[1])
                if 500.0 <= lo <= hi <= 20000.0:
                    merged[tier] = (lo, hi)  # type: ignore[index]
        return merged
    except Exception:
        return RATE_TABLE_INR_PER_SQFT

COST_ALLOCATION_PCT: dict[str, float] = {
    "Foundation & RCC Structure (30%)": 0.30,
    "Masonry, Plaster & Waterproofing (18%)": 0.18,
    "Flooring, Doors, Windows & Painting (22%)": 0.22,
    "Plumbing, Sanitary & Electrical (15%)": 0.15,
    "Kitchen, Elevation & Site Misc (10%)": 0.10,
    "Contingency Buffer (5%)": 0.05,
}


def compute_cost_estimate(
    built_up_area_sqft: float,
    finish_tier: FinishTier,
    budget_inr: float | None = None,
) -> CostBreakdown:
    """Compute deterministic INR construction cost range and itemized breakdown."""
    rate_low, rate_high = load_active_rate_table()[finish_tier]
    total_low = round(built_up_area_sqft * rate_low, 0)
    total_high = round(built_up_area_sqft * rate_high, 0)
    midpoint = round((total_low + total_high) / 2.0, 0)
    categories = {label: round(midpoint * pct, 0) for label, pct in COST_ALLOCATION_PCT.items()}

    within_budget: bool | None = None
    if budget_inr is not None and budget_inr > 0:
        within_budget = budget_inr >= total_low

    return CostBreakdown(
        finish_tier=finish_tier,
        built_up_area_sqft=round(built_up_area_sqft, 2),
        rate_low_inr_per_sqft=rate_low,
        rate_high_inr_per_sqft=rate_high,
        total_low_inr=total_low,
        total_high_inr=total_high,
        midpoint_inr=midpoint,
        categories_inr=categories,
        within_budget=within_budget,
    )


def max_recommended_coverage_pct(plot_area_sqft: float) -> float:
    if plot_area_sqft <= 650:
        return 80.0
    if plot_area_sqft <= 1050:
        return 75.0
    if plot_area_sqft <= 1600:
        return 65.0
    if plot_area_sqft <= 2600:
        return 65.0
    return 55.0


def orientation_guidelines_for_facing(facing: Direction) -> list[str]:
    """Deterministic baseline orientation tips aligned with Indian Vastu & sun-path KB."""
    facing_notes: dict[Direction, list[str]] = {
        "N": [
            "North-facing entry favors diffused daylight in the Living Room (front zone).",
            "Place Pooja room in the North-East (front-right/front-left relative) and Kitchen toward South-East.",
            "Keep Master Bedroom toward the quiet South-West rear corner for thermal buffering & privacy.",
        ],
        "E": [
            "East-facing front welcomes soft morning sun into foyer, living room, and pooja niche.",
            "Position Kitchen in South-East for early daylight and natural ventilation.",
            "Locate Master Bedroom at the South-West rear corner away from morning street noise.",
        ],
        "W": [
            "West-facing entry gets strong afternoon heat — use foyer, porch, or parking as a front buffer.",
            "Add shading chajjas/deep lintels on front-facing windows and keep larger openings facing East/North.",
            "Keep Kitchen toward South-East rear and quiet bedrooms separated from direct western glare.",
        ],
        "S": [
            "South-facing plots benefit from a shaded front sit-out or parking bay to block peak sun.",
            "Locate main living access slightly toward South-East with strong cross-ventilation northward.",
            "Keep Master Bedroom enclosed in South-West/rear zone and use bright northern windows for daytime rooms.",
        ],
    }
    base = facing_notes.get(facing[0], facing_notes["N"])
    return base + ["Group Kitchen with Dining & Utility to reduce plumbing runs and improve daily flow."]


def evaluate_compliance_baseline(brief: ArchitecturalBrief) -> dict:
    """Run all deterministic setback, coverage, area-scaling, and cost calculations."""
    setbacks = compute_setbacks(brief.plot_width_ft, brief.plot_length_ft)
    buildable = compute_buildable_bounds(brief.plot_width_ft, brief.plot_length_ft, setbacks)
    plot_area = round(brief.plot_width_ft * brief.plot_length_ft, 2)
    buildable_area = buildable.area_sqft
    coverage_pct = round((buildable_area / max(plot_area, 1.0)) * 100.0, 1)
    estimated_far = round((buildable_area * brief.floors) / max(plot_area, 1.0), 2)
    req_area = round(sum(r.target_area_sqft for r in brief.rooms), 2)
    max_cov = max_recommended_coverage_pct(plot_area)

    area_scale = 1.0
    flags: list[str] = []
    if req_area > 0 and req_area > buildable_area * brief.floors:
        area_scale = round((buildable_area * brief.floors) / req_area, 3)
        flags.append(
            f"Requested room program ({req_area:.0f} sq.ft) exceeds buildable footprint "
            f"({buildable_area:.0f} sq.ft); target areas will be scaled proportionally ({area_scale:.2f}x)."
        )
    if coverage_pct > max_cov:
        flags.append(
            f"Buildable ground coverage ({coverage_pct:.1f}%) slightly exceeds indicative tier target ({max_cov:.0f}%). "
            "Verify exact permissible setbacks with your local municipal bye-laws."
        )
    if buildable.width < 16.0:
        flags.append(
            f"Narrow buildable width ({buildable.width:.1f} ft): consider open living-dining layouts to avoid tight corridors."
        )

    cost = compute_cost_estimate(
        built_up_area_sqft=buildable_area * brief.floors,
        finish_tier=brief.finish_tier,
        budget_inr=brief.budget_inr,
    )
    if cost.within_budget is False and brief.budget_inr is not None:
        flags.append(
            f"Target budget (INR {brief.budget_inr:,.0f}) is below the estimated {brief.finish_tier} range "
            f"(INR {cost.total_low_inr:,.0f} – {cost.total_high_inr:,.0f}). Consider Basic tier or a more compact footprint."
        )
    elif cost.within_budget is True and brief.budget_inr is not None:
        flags.append(
            f"Target budget (INR {brief.budget_inr:,.0f}) fits within or covers the estimated {brief.finish_tier} cost range."
        )

    return {
        "setbacks": setbacks,
        "buildable": buildable,
        "plot_area_sqft": plot_area,
        "buildable_area_sqft": buildable_area,
        "ground_coverage_pct": coverage_pct,
        "estimated_far": estimated_far,
        "requested_program_area_sqft": req_area,
        "area_scale_factor": area_scale,
        "cost": cost,
        "compliance_flags": flags,
        "orientation_tips": orientation_guidelines_for_facing(brief.facing),
    }
