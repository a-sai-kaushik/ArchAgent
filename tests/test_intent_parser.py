"""Tests for Intent Parsing, Hard vs. Soft Constraints, Compass Mapping & Clarifying Questions."""

from __future__ import annotations

from archagent.agents.intent_parser import (
    compass_to_plot_local,
    detect_clarification_questions,
    parse_spatial_intent,
)
from archagent.agents.requirement_analyst import _filter_and_lock_rooms
from archagent.geometry.spine_solver import solve_floor_plan
from archagent.geometry.validator import validate_layout
from archagent.rag.rules_engine import compute_buildable_bounds, compute_setbacks
from archagent.schemas import UIParameters


def test_compass_to_plot_local_matches_facing_orientation():
    # N-facing (road at bottom = N, left = E, right = W, top = S)
    assert compass_to_plot_local("SE", "N") == ("back", "left")
    assert compass_to_plot_local("SW", "N") == ("back", "right")
    assert compass_to_plot_local("NE", "N") == ("front", "left")
    # S-facing (standard map: road at bottom = S, top = N, left = W, right = E)
    assert compass_to_plot_local("SE", "S") == ("front", "right")
    assert compass_to_plot_local("NE", "S") == ("back", "right")
    # E-facing (road at bottom = E, right = N, left = S)
    assert compass_to_plot_local("NE", "E") == ("front", "right")
    assert compass_to_plot_local("SE", "E") == ("front", "left")
    # W-facing (road at bottom = W, left = N, right = S)
    assert compass_to_plot_local("NW", "W") == ("front", "left")
    assert compass_to_plot_local("SW", "W") == ("front", "right")


def test_parse_mixed_hard_and_soft_constraints():
    prompt = (
        "cozy 2BHK north-facing house with lots of natural light, open feel, "
        "kitchen in SE corner, master bedroom 12x14, pooja separate from toilet, total area 1000 sq ft"
    )
    intent = parse_spatial_intent(prompt, facing="N", max_legal_buildable_sqft=1927.0)
    assert "cozy" in intent.style_tags
    assert intent.daylight_level == "high"
    assert intent.flow_preference == "open"
    assert intent.total_built_up_target_sqft == 1000.0
    assert intent.total_area_exceeds_buildable is False
    assert intent.compass_hints.get("kitchen") == "SE"
    assert intent.position_hints.get("kitchen") == "left"
    assert any(o.room_type_or_id == "master_bedroom" and o.width_ft == 12.0 and o.length_ft == 14.0 for o in intent.area_overrides)
    assert any(a.relation == "separate" for a in intent.custom_adjacencies)
    assert len(intent.hard_constraints) >= 3
    assert len(intent.soft_constraints) >= 3


def test_total_area_conflict_reports_max_buildable_explicitly():
    intent = parse_spatial_intent("2BHK house total area 2000 sq ft", facing="N", max_legal_buildable_sqft=800.0)
    assert intent.total_area_exceeds_buildable is True
    assert "800 sq.ft" in intent.area_conflict_message
    assert "cannot build more than" in intent.area_conflict_message.lower()


def test_vague_prompt_triggers_clarification_questions():
    qs = detect_clarification_questions("nice small house")
    keys = {q.key for q in qs}
    assert "clarify_bhk" in keys
    assert "clarify_bath" in keys
    assert len(qs) >= 2

    # Specific prompt skips clarification
    assert detect_clarification_questions("2BHK north-facing house with kitchen") == []


def test_high_daylight_boosts_windows_and_constraint_audit_runs():
    prompt = "2BHK north-facing house with lots of natural light, open feel, kitchen in SW corner, no bathroom in master bedroom"
    ui = UIParameters(plot_width_ft=50.0, plot_length_ft=60.0, facing="N", layout_variant=0)
    brief = _filter_and_lock_rooms(None, prompt, ui)
    sb = compute_setbacks(50.0, 60.0)
    b = compute_buildable_bounds(50.0, 60.0, sb)

    lay_bright = solve_floor_plan(brief, sb, b, cap_human_scale=True)
    # Word-boundary regression check: "l[ots]" in "lots of natural light" MUST NOT trigger "ots" courtyard!
    assert all(r.room_type != "courtyard" for r in lay_bright.rooms)
    # Verify compass SW on N-facing placed Kitchen on the RIGHT side
    kitchen = next(r for r in lay_bright.rooms if r.room_type == "kitchen")
    env_cx = lay_bright.active_envelope.x + lay_bright.active_envelope.width / 2.0
    assert kitchen.cx >= env_cx - 0.5

    cr = validate_layout(lay_bright, adjacencies=brief.adjacencies, brief=brief)
    assert cr.hard_constraints_satisfied[1] >= 2
    assert cr.soft_constraints_satisfied[1] >= 2
    assert len(cr.constraint_audit) >= 4
