"""Tests for deterministic setbacks, exact buildable bounds, provenance, and INR cost safety."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from archagent.agents.requirement_analyst import build_default_rooms
from archagent.rag.rules_engine import (
    COST_ALLOCATION_PCT,
    compute_buildable_bounds,
    compute_cost_estimate,
    compute_setbacks,
    evaluate_buildable_bounds,
    evaluate_compliance_baseline,
    evaluate_setbacks,
    load_active_rate_table,
)
from archagent.schemas import ArchitecturalBrief, Setbacks
from archagent.standards import CONSTANT_CLASSIFICATIONS


def test_setbacks_and_buildable_30x40():
    sb = compute_setbacks(30.0, 40.0)
    assert sb.front_ft == 5.0
    assert sb.rear_ft == 3.0
    assert sb.left_ft == 2.5
    assert sb.right_ft == 2.5
    b = compute_buildable_bounds(30.0, 40.0, sb)
    assert b.x == 2.5
    assert b.y == 5.0
    assert b.width == 25.0
    assert b.height == 32.0
    assert b.area_sqft == 800.0


def test_narrow_and_shallow_plot_no_silent_clamping():
    # Previously compute_buildable_bounds clamped width to >=10.0 and height to >=14.0!
    sb = Setbacks(front_ft=3.0, rear_ft=2.0, left_ft=1.5, right_ft=1.5)
    b = compute_buildable_bounds(8.0, 12.0, sb)
    assert b.width == 5.0
    assert b.height == 7.0
    assert b.x + b.width <= 8.0
    assert b.y + b.height <= 12.0


def test_setbacks_consuming_plot_report_infeasible():
    sb = Setbacks(front_ft=10.0, rear_ft=10.0, left_ft=6.0, right_ft=6.0)
    ev = evaluate_buildable_bounds(12.0, 18.0, sb)
    assert ev["feasible"] is False
    assert ev["bounds"] is None
    assert ev["raw_width_ft"] == 0.0
    assert ev["raw_height_ft"] == -2.0
    assert "Infeasible" in ev["infeasible_reason"]

    with pytest.raises(ValueError, match="Infeasible"):
        compute_buildable_bounds(12.0, 18.0, sb)


def test_buildable_box_stays_inside_plot_after_rounding():
    # Values chosen to exercise 4-decimal rounding edge cases.
    sb = Setbacks(front_ft=1.23456, rear_ft=1.23456, left_ft=2.34567, right_ft=2.34567)
    ev = evaluate_buildable_bounds(20.0, 30.0, sb)
    assert ev["feasible"] is True
    assert ev["inside_plot"] is True
    b = ev["bounds"]
    assert b.x + b.width <= 20.0
    assert b.y + b.height <= 30.0


def test_evaluate_setbacks_provenance_modes():
    user_sb = Setbacks(front_ft=4.0, rear_ft=3.0, left_ft=2.0, right_ft=2.0)
    ev_user = evaluate_setbacks(30.0, 40.0, user_setbacks=user_sb)
    assert ev_user.source_mode == "user_supplied"
    assert ev_user.provenance == "user_supplied"
    assert ev_user.status == "ADVISORY"
    assert ev_user.is_feasible is True

    ev_default = evaluate_setbacks(30.0, 40.0)
    assert ev_default.source_mode == "conceptual_default"
    assert ev_default.provenance == "engineering_assumption"
    assert ev_default.status == "UNVERIFIED"
    assert ev_default.is_feasible is True

    ev_missing = evaluate_setbacks(30.0, 40.0, use_conceptual_defaults=False)
    assert ev_missing.source_mode == "missing"
    assert ev_missing.status == "UNVERIFIED"
    assert ev_missing.setbacks.front_ft == 0.0

    # Setbacks that consume plot produce FAIL + is_feasible=False
    bad_sb = Setbacks(front_ft=25.0, rear_ft=20.0, left_ft=15.0, right_ft=16.0)
    ev_fail = evaluate_setbacks(30.0, 40.0, user_setbacks=bad_sb)
    assert ev_fail.is_feasible is False
    assert ev_fail.status == "FAIL"


def test_cost_estimate_breakdown_sums_near_midpoint():
    cost = compute_cost_estimate(1000.0, "standard", budget_inr=2_200_000.0)
    assert cost.status == "USER_SUPPLIED"
    assert cost.rate_low == 1850.0
    assert cost.rate_high == 2350.0
    assert cost.total_low_inr == 1_850_000.0
    assert cost.total_high_inr == 2_350_000.0
    assert cost.within_budget is True
    assert abs(sum(cost.categories_inr.values()) - cost.midpoint_inr) < 5.0
    assert all("eng. assumption" in label for label in COST_ALLOCATION_PCT)


def test_cost_estimate_no_silent_fallback_when_rates_missing(tmp_path: Path):
    missing_file = tmp_path / "does_not_exist.json"
    assert load_active_rate_table(rates_path=missing_file) is None

    cost = compute_cost_estimate(1000.0, "standard", budget_inr=2_500_000.0, rates_path=missing_file)
    assert cost.status == "INSUFFICIENT_COST_DATA"
    assert cost.rate_low is None
    assert cost.rate_high is None
    assert cost.total_low_inr == 0.0
    assert cost.total_high_inr == 0.0
    assert cost.midpoint_inr == 0.0
    assert cost.categories_inr == {}
    assert cost.within_budget is None
    assert "No hardcoded fallback" in cost.scope_notes


def test_cost_estimate_no_silent_fallback_when_rates_invalid(tmp_path: Path):
    bad_file = tmp_path / "bad_rates.json"
    bad_file.write_text("{not valid json", encoding="utf-8")
    assert load_active_rate_table(rates_path=bad_file) is None

    cost = compute_cost_estimate(1000.0, "luxury", rates_path=bad_file)
    assert cost.status == "INSUFFICIENT_COST_DATA"
    assert cost.rate_low is None

    partial_file = tmp_path / "partial_rates.json"
    partial_file.write_text(
        json.dumps({"rates_inr_per_sqft": {"basic": [1500, 1800]}}),
        encoding="utf-8",
    )
    loaded = load_active_rate_table(rates_path=partial_file)
    assert loaded == {"basic": (1500.0, 1800.0)}
    cost_lux = compute_cost_estimate(1000.0, "luxury", rates_path=partial_file)
    assert cost_lux.status == "INSUFFICIENT_COST_DATA"
    assert cost_lux.rate_low is None


def test_cost_estimate_user_supplied_rate_range():
    cost = compute_cost_estimate(
        1000.0,
        "standard",
        budget_inr=2_100_000.0,
        user_rate_range=(2000.0, 2200.0),
    )
    assert cost.status == "USER_SUPPLIED"
    assert cost.rate_low == 2000.0
    assert cost.rate_high == 2200.0
    assert cost.total_low_inr == 2_000_000.0
    assert cost.total_high_inr == 2_200_000.0
    assert cost.within_budget is True
    assert "User-supplied" in cost.source_label


def test_evaluate_compliance_flags_overbudget_and_oversized():
    rooms, adjs = build_default_rooms(3, ["courtyard", "pooja", "utility"])
    brief = ArchitecturalBrief(
        plot_width_ft=25.0,
        plot_length_ft=35.0,
        facing="N",
        finish_tier="luxury",
        budget_inr=1_000_000.0,
        bedrooms_count=3,
        rooms=rooms,
        adjacencies=adjs,
    )
    res = evaluate_compliance_baseline(brief)
    assert res["is_feasible"] is True
    assert res["buildable_area_sqft"] > 0
    assert res["cost"].within_budget is False
    assert res["setback_evaluation"].source_mode == "conceptual_default"
    assert len(res["compliance_flags"]) >= 2


def test_standards_constants_are_classified():
    assert "MIN_ROOM_NORMS" in CONSTANT_CLASSIFICATIONS
    assert CONSTANT_CLASSIFICATIONS["MIN_ROOM_NORMS"].startswith("D:")
    assert CONSTANT_CLASSIFICATIONS["ROOM_AREA_SPECS"].startswith("B:")
    assert CONSTANT_CLASSIFICATIONS["SNAP_FT"].startswith("A:")
    assert CONSTANT_CLASSIFICATIONS["NORTH_ANGLE_CW_DEG"].startswith("C:")
    assert CONSTANT_CLASSIFICATIONS["COMMON_TOILET_TOKENS"].startswith("E:")
