"""Tests for deterministic Indian residential setbacks, coverage, and INR cost engine."""

from __future__ import annotations

from archagent.agents.requirement_analyst import build_default_rooms
from archagent.rag.rules_engine import (
    compute_buildable_bounds,
    compute_cost_estimate,
    compute_setbacks,
    evaluate_compliance_baseline,
)
from archagent.schemas import ArchitecturalBrief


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


def test_cost_estimate_breakdown_sums_near_midpoint():
    cost = compute_cost_estimate(1000.0, "standard", budget_inr=2_200_000.0)
    assert cost.total_low_inr == 1_850_000.0
    assert cost.total_high_inr == 2_350_000.0
    assert cost.within_budget is True
    assert abs(sum(cost.categories_inr.values()) - cost.midpoint_inr) < 5.0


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
    assert res["buildable_area_sqft"] > 0
    assert res["cost"].within_budget is False
    assert len(res["compliance_flags"]) >= 2
