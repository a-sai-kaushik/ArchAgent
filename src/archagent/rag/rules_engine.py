"""Deterministic conceptual setbacks, coverage, FAR, and INR cost engine.

IMPORTANT (AUD-001 / AUD-002 / AUD-003):
- Hardcoded setback tiers are CONCEPTUAL ASSUMPTIONS only, NOT mandatory statutory requirements.
- Buildable bounds are NEVER silently clamped to fabricated minimums (no max(10.0, ...)/max(14.0, ...)).
- Cost estimation NEVER silently falls back to hardcoded INR rates when local_rates.json is
  missing or invalid and no user-supplied rate is provided.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

from archagent.config import get_settings
from archagent.schemas import (
    ArchitecturalBrief,
    BuildableBounds,
    CostBreakdown,
    Direction,
    FinishTier,
    SetbackEvaluation,
    Setbacks,
)

# Conceptual tier assumptions ONLY (NOT statutory/mandatory municipal setbacks).
# Verify applicable setbacks against local municipal bye-laws before design/construction.


def _conceptual_setback_tier(plot_width_ft: float, plot_length_ft: float) -> Setbacks:
    area = plot_width_ft * plot_length_ft
    if area <= 650:
        return Setbacks(front_ft=3.0, rear_ft=2.0, left_ft=1.5, right_ft=1.5)
    if area <= 1050:
        return Setbacks(front_ft=4.0, rear_ft=2.5, left_ft=2.0, right_ft=2.0)
    if area <= 1600:
        return Setbacks(front_ft=5.0, rear_ft=3.0, left_ft=2.5, right_ft=2.5)
    if area <= 2600:
        return Setbacks(front_ft=6.0, rear_ft=4.0, left_ft=3.5, right_ft=3.5)
    return Setbacks(front_ft=8.0, rear_ft=5.0, left_ft=4.5, right_ft=4.5)


def compute_setbacks(
    plot_width_ft: float,
    plot_length_ft: float,
    user_setbacks: Setbacks | None = None,
    use_conceptual_defaults: bool = True,
) -> Setbacks:
    """Return setbacks as user-supplied values or conceptual_assumption defaults.

    NOTE: Default tier values are conceptual assumptions only — NOT mandatory statutory setbacks.
    Setbacks are NOT silently shrunk on narrow/shallow plots; call evaluate_setbacks() to check feasibility.
    """
    if user_setbacks is not None:
        return user_setbacks
    if use_conceptual_defaults:
        return _conceptual_setback_tier(plot_width_ft, plot_length_ft)
    return Setbacks(front_ft=0.0, rear_ft=0.0, left_ft=0.0, right_ft=0.0)


def _floor_4dp(val: float) -> float:
    return math.floor(val * 10000.0 + 1e-12) / 10000.0


def evaluate_buildable_bounds(
    plot_width_ft: float,
    plot_length_ft: float,
    setbacks: Setbacks,
) -> dict:
    """Evaluate exact buildable rectangle inside plot without silent minimum clamping.

    Returns a dict with:
      feasible (bool), bounds (BuildableBounds | None),
      raw_width_ft (float), raw_height_ft (float),
      inside_plot (bool), infeasible_reason (str).
    """
    bx = round(setbacks.left_ft, 4)
    by = round(setbacks.front_ft, 4)
    raw_w = round(plot_width_ft - setbacks.left_ft - setbacks.right_ft, 4)
    raw_h = round(plot_length_ft - setbacks.front_ft - setbacks.rear_ft, 4)

    if plot_width_ft <= 0.0 or plot_length_ft <= 0.0:
        return {
            "feasible": False,
            "bounds": None,
            "raw_width_ft": raw_w,
            "raw_height_ft": raw_h,
            "inside_plot": False,
            "infeasible_reason": (
                f"Plot dimensions must be positive (got {plot_width_ft:.2f} x {plot_length_ft:.2f} ft)."
            ),
        }

    if setbacks.left_ft < 0 or setbacks.right_ft < 0 or setbacks.front_ft < 0 or setbacks.rear_ft < 0:
        return {
            "feasible": False,
            "bounds": None,
            "raw_width_ft": raw_w,
            "raw_height_ft": raw_h,
            "inside_plot": False,
            "infeasible_reason": "Setbacks cannot be negative.",
        }

    if raw_w <= 0.0 or raw_h <= 0.0:
        return {
            "feasible": False,
            "bounds": None,
            "raw_width_ft": raw_w,
            "raw_height_ft": raw_h,
            "inside_plot": False,
            "infeasible_reason": (
                f"Infeasible buildable envelope: setbacks consume the plot "
                f"(remaining {raw_w:.2f} x {raw_h:.2f} ft on {plot_width_ft:.2f} x {plot_length_ft:.2f} ft plot)."
            ),
        }

    bw = raw_w
    bh = raw_h
    # Guarantee the rounded buildable rectangle never extends past the plot boundary.
    if bx + bw > plot_width_ft:
        bw = _floor_4dp(max(0.0, plot_width_ft - bx))
    if by + bh > plot_length_ft:
        bh = _floor_4dp(max(0.0, plot_length_ft - by))

    if bw <= 0.0 or bh <= 0.0:
        return {
            "feasible": False,
            "bounds": None,
            "raw_width_ft": raw_w,
            "raw_height_ft": raw_h,
            "inside_plot": False,
            "infeasible_reason": (
                f"Infeasible buildable envelope after boundary rounding "
                f"(remaining {bw:.4f} x {bh:.4f} ft on {plot_width_ft:.2f} x {plot_length_ft:.2f} ft plot)."
            ),
        }

    inside_plot = (
        bx >= 0.0
        and by >= 0.0
        and round(bx + bw, 4) <= round(plot_width_ft, 4) + 1e-4
        and round(by + bh, 4) <= round(plot_length_ft, 4) + 1e-4
        and (bx + bw) <= plot_width_ft + 1e-9
        and (by + bh) <= plot_length_ft + 1e-9
    )
    if not inside_plot:
        return {
            "feasible": False,
            "bounds": None,
            "raw_width_ft": raw_w,
            "raw_height_ft": raw_h,
            "inside_plot": False,
            "infeasible_reason": (
                f"Buildable box [{bx}, {bx + bw}] x [{by}, {by + bh}] falls outside "
                f"plot [0, {plot_width_ft}] x [0, {plot_length_ft}]."
            ),
        }

    return {
        "feasible": True,
        "bounds": BuildableBounds(x=bx, y=by, width=bw, height=bh),
        "raw_width_ft": raw_w,
        "raw_height_ft": raw_h,
        "inside_plot": True,
        "infeasible_reason": "",
    }


def compute_buildable_bounds(
    plot_width_ft: float,
    plot_length_ft: float,
    setbacks: Setbacks,
) -> BuildableBounds:
    """Compute exact buildable rectangle inside plot (y=0 is front/road edge).

    Raises ValueError if setbacks consume the plot or place the buildable box outside the plot.
    Never clamps dimensions upward to fabricated minimums.
    """
    ev = evaluate_buildable_bounds(plot_width_ft, plot_length_ft, setbacks)
    if not ev["feasible"] or ev["bounds"] is None:
        raise ValueError(ev["infeasible_reason"] or "Infeasible buildable bounds.")
    return ev["bounds"]


def evaluate_setbacks(
    plot_width_ft: float,
    plot_length_ft: float,
    user_setbacks: Setbacks | None = None,
    use_conceptual_defaults: bool = True,
) -> SetbackEvaluation:
    """Evaluate setbacks with explicit provenance (user_supplied vs conceptual_default vs missing)."""
    if user_setbacks is not None:
        sb = user_setbacks
        source_mode = "user_supplied"
        provenance = "user_supplied"
        base_status = "ADVISORY"
        notes = "User-supplied setbacks applied; verify against applicable local municipal bye-laws."
    elif use_conceptual_defaults:
        sb = _conceptual_setback_tier(plot_width_ft, plot_length_ft)
        source_mode = "conceptual_default"
        provenance = "engineering_assumption"
        base_status = "UNVERIFIED"
        notes = (
            "Conceptual default setback tier applied (NOT mandatory statutory setbacks). "
            "Verify exact permissible setbacks with your local municipal bye-laws."
        )
    else:
        sb = Setbacks(front_ft=0.0, rear_ft=0.0, left_ft=0.0, right_ft=0.0)
        source_mode = "missing"
        provenance = "engineering_assumption"
        base_status = "UNVERIFIED"
        notes = (
            "No setbacks supplied and conceptual defaults disabled; zero setbacks shown for preview only. "
            "Statutory setbacks are UNVERIFIED."
        )

    ev = evaluate_buildable_bounds(plot_width_ft, plot_length_ft, sb)
    is_feasible = bool(ev["feasible"])
    status = base_status if is_feasible else "FAIL"
    return SetbackEvaluation(
        setbacks=sb,
        source_mode=source_mode,  # type: ignore[arg-type]
        provenance=provenance,  # type: ignore[arg-type]
        status=status,  # type: ignore[arg-type]
        is_feasible=is_feasible,
        raw_buildable_width_ft=float(ev["raw_width_ft"]),
        raw_buildable_height_ft=float(ev["raw_height_ft"]),
        infeasible_reason=str(ev["infeasible_reason"]),
        notes=notes,
    )


# DEPRECATED / REFERENCE ONLY (AUD-003): Unverified historical INR/sq.ft values.
# NEVER used as a silent fallback when local_rates.json is missing or invalid.
RATE_TABLE_INR_PER_SQFT: dict[FinishTier, tuple[float, float]] = {
    "basic": (1450.0, 1750.0),
    "standard": (1850.0, 2350.0),
    "luxury": (2600.0, 3600.0),
}


def _load_rate_file_with_meta(
    rates_path: Path | None = None,
) -> tuple[dict[FinishTier, tuple[float, float]] | None, str, bool, str]:
    """Load local INR/sq.ft rates without any silent fallback to hardcoded tables.

    Returns (rates_or_none, source_label, is_verified, error_reason).
    """
    override_path: Path = rates_path if rates_path is not None else (get_settings().kb_dir / "cost_sheets" / "local_rates.json")
    if not override_path.exists():
        return (
            None,
            "Unavailable (local_rates.json missing)",
            False,
            f"Rate file not found at {override_path.name}.",
        )
    try:
        raw = json.loads(override_path.read_text(encoding="utf-8"))
    except Exception as exc:
        return (
            None,
            "Unavailable (local_rates.json invalid JSON)",
            False,
            f"Failed to parse {override_path.name}: {exc}",
        )
    if not isinstance(raw, dict):
        return (
            None,
            "Unavailable (local_rates.json invalid schema)",
            False,
            f"{override_path.name} root must be a JSON object.",
        )

    rates = raw.get("rates_inr_per_sqft")
    if not isinstance(rates, dict):
        return (
            None,
            "Unavailable (local_rates.json missing rates_inr_per_sqft)",
            False,
            f"{override_path.name} is missing a valid 'rates_inr_per_sqft' mapping.",
        )

    loaded: dict[FinishTier, tuple[float, float]] = {}
    for tier in ("basic", "standard", "luxury"):
        pair = rates.get(tier)
        if isinstance(pair, list) and len(pair) == 2:
            try:
                lo, hi = float(pair[0]), float(pair[1])
            except (TypeError, ValueError):
                continue
            if 500.0 <= lo <= hi <= 20000.0:
                loaded[tier] = (lo, hi)  # type: ignore[index]

    if not loaded:
        return (
            None,
            "Unavailable (local_rates.json has no valid tier ranges)",
            False,
            f"{override_path.name} contained no valid [low, high] INR/sq.ft ranges.",
        )

    city_label = str(raw.get("city_label") or "").strip()
    source_label = f"{override_path.name} ({city_label})" if city_label else override_path.name
    is_verified = raw.get("verified") is True
    return loaded, source_label, is_verified, ""


def load_active_rate_table(
    rates_path: Path | None = None,
) -> dict[FinishTier, tuple[float, float]] | None:
    """Load editable local INR/sq.ft overrides from knowledge_base/cost_sheets/local_rates.json.

    Returns None when the file is missing, unreadable, or contains no valid tier ranges.
    Never silently falls back to hardcoded rates (AUD-003).
    """
    rates, _label, _verified, _err = _load_rate_file_with_meta(rates_path=rates_path)
    return rates


# Engineering estimation assumption — indicative category split only, NOT a BOQ or tender schedule.
COST_ALLOCATION_PCT: dict[str, float] = {
    "Foundation & RCC Structure (30%, eng. assumption)": 0.30,
    "Masonry, Plaster & Waterproofing (18%, eng. assumption)": 0.18,
    "Flooring, Doors, Windows & Painting (22%, eng. assumption)": 0.22,
    "Plumbing, Sanitary & Electrical (15%, eng. assumption)": 0.15,
    "Kitchen, Elevation & Site Misc (10%, eng. assumption)": 0.10,
    "Contingency Buffer (5%, eng. assumption)": 0.05,
}


def compute_cost_estimate(
    built_up_area_sqft: float,
    finish_tier: FinishTier,
    budget_inr: float | None = None,
    user_rate_range: tuple[float, float] | None = None,
    rates_path: Path | None = None,
) -> CostBreakdown:
    """Compute deterministic INR construction cost range without silent hardcoded rate fallback."""
    rate_low: float | None = None
    rate_high: float | None = None
    status = "INSUFFICIENT_COST_DATA"
    source_label = ""
    scope_notes = ""

    if user_rate_range is not None:
        u_lo, u_hi = float(user_rate_range[0]), float(user_rate_range[1])
        if 0.0 < u_lo <= u_hi:
            rate_low, rate_high = u_lo, u_hi
            status = "USER_SUPPLIED"
            source_label = "User-supplied INR/sq.ft rate"
            scope_notes = (
                "Computed from user-supplied unit rate. Category split uses engineering estimation "
                "assumptions (not a BOQ, contractor quote, or statutory Schedule of Rates)."
            )
        else:
            return CostBreakdown(
                finish_tier=finish_tier,
                built_up_area_sqft=round(built_up_area_sqft, 2),
                status="INSUFFICIENT_COST_DATA",
                rate_low=None,
                rate_high=None,
                rate_low_inr_per_sqft=0.0,
                rate_high_inr_per_sqft=0.0,
                total_low_inr=0.0,
                total_high_inr=0.0,
                midpoint_inr=0.0,
                categories_inr={},
                within_budget=None,
                area_basis="buildable_footprint_x_floors",
                source_label="Invalid user-supplied rate range",
                scope_notes=(
                    f"User-supplied rate range {user_rate_range} is invalid (require 0 < low <= high). "
                    "No fallback rate applied."
                ),
            )
    else:
        rates, file_label, is_verified, err_reason = _load_rate_file_with_meta(rates_path=rates_path)
        if rates is None or finish_tier not in rates:
            reason = err_reason or f"Tier '{finish_tier}' missing or invalid in {file_label}."
            return CostBreakdown(
                finish_tier=finish_tier,
                built_up_area_sqft=round(built_up_area_sqft, 2),
                status="INSUFFICIENT_COST_DATA",
                rate_low=None,
                rate_high=None,
                rate_low_inr_per_sqft=0.0,
                rate_high_inr_per_sqft=0.0,
                total_low_inr=0.0,
                total_high_inr=0.0,
                midpoint_inr=0.0,
                categories_inr={},
                within_budget=None,
                area_basis="buildable_footprint_x_floors",
                source_label=file_label,
                scope_notes=(
                    f"Insufficient cost data: {reason} No hardcoded fallback rate was substituted. "
                    "Provide a valid local_rates.json or a user-supplied INR/sq.ft rate range."
                ),
            )
        rate_low, rate_high = rates[finish_tier]
        status = "VERIFIED" if is_verified else "USER_SUPPLIED"
        source_label = file_label
        scope_notes = (
            "Loaded from local editable rate table. "
            if not is_verified
            else "Loaded from verified local rate table. "
        ) + (
            "Category split percentages are engineering estimation assumptions, "
            "not a detailed BOQ or tender estimate."
        )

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
        status=status,  # type: ignore[arg-type]
        rate_low=rate_low,
        rate_high=rate_high,
        area_basis="buildable_footprint_x_floors",
        source_label=source_label,
        scope_notes=scope_notes,
    )


def max_recommended_coverage_pct(plot_area_sqft: float) -> float:
    """Engineering heuristic coverage reference (verify locally)."""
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
    """Advisory baseline orientation tips aligned with Indian Vastu & sun-path heuristics."""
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


def evaluate_compliance_baseline(
    brief: ArchitecturalBrief,
    user_setbacks: Setbacks | None = None,
    use_conceptual_defaults: bool = True,
    user_rate_range: tuple[float, float] | None = None,
    rates_path: Path | None = None,
) -> dict:
    """Run all deterministic setback, coverage, area-scaling, and cost calculations."""
    setback_eval = evaluate_setbacks(
        brief.plot_width_ft,
        brief.plot_length_ft,
        user_setbacks=user_setbacks,
        use_conceptual_defaults=use_conceptual_defaults,
    )
    setbacks = setback_eval.setbacks
    plot_area = round(brief.plot_width_ft * brief.plot_length_ft, 2)
    req_area = round(sum(r.target_area_sqft for r in brief.rooms), 2)
    flags: list[str] = []

    if setback_eval.source_mode == "conceptual_default":
        flags.append(
            "Setbacks use conceptual default assumptions (NOT statutory bye-laws). "
            "Verify exact permissible setbacks locally."
        )
    elif setback_eval.source_mode == "missing":
        flags.append(
            "No setbacks provided and conceptual defaults disabled — setbacks are UNVERIFIED."
        )

    if not setback_eval.is_feasible:
        flags.append(setback_eval.infeasible_reason or "Setbacks leave zero or negative buildable area.")
        cost = compute_cost_estimate(
            built_up_area_sqft=0.0,
            finish_tier=brief.finish_tier,
            budget_inr=brief.budget_inr,
            user_rate_range=user_rate_range,
            rates_path=rates_path,
        )
        return {
            "setbacks": setbacks,
            "setback_evaluation": setback_eval,
            "buildable": None,
            "is_feasible": False,
            "plot_area_sqft": plot_area,
            "buildable_area_sqft": 0.0,
            "ground_coverage_pct": 0.0,
            "estimated_far": 0.0,
            "requested_program_area_sqft": req_area,
            "area_scale_factor": 0.0,
            "cost": cost,
            "compliance_flags": flags,
            "orientation_tips": orientation_guidelines_for_facing(brief.facing),
        }

    buildable = compute_buildable_bounds(brief.plot_width_ft, brief.plot_length_ft, setbacks)
    buildable_area = buildable.area_sqft
    coverage_pct = round((buildable_area / max(plot_area, 1.0)) * 100.0, 1)
    estimated_far = round((buildable_area * brief.floors) / max(plot_area, 1.0), 2)
    max_cov = max_recommended_coverage_pct(plot_area)

    area_scale = 1.0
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
        user_rate_range=user_rate_range,
        rates_path=rates_path,
    )
    if cost.status == "INSUFFICIENT_COST_DATA":
        flags.append(cost.scope_notes or "Insufficient cost data: supply local_rates.json or a user rate.")
    elif cost.within_budget is False and brief.budget_inr is not None:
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
        "setback_evaluation": setback_eval,
        "buildable": buildable,
        "is_feasible": True,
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
