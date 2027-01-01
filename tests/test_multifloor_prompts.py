"""End-to-end prompt regression tests for G+1 duplex & G+2 triplex multi-floor plans."""

from __future__ import annotations

from archagent.agents.requirement_analyst import run_requirement_analyst
from archagent.geometry.bsp_packer import pack_floor_plan
from archagent.geometry.multifloor import split_brief_by_floor
from archagent.geometry.validator import validate_layout
from archagent.rag.rules_engine import compute_buildable_bounds, compute_setbacks
from archagent.schemas import Setbacks, UIParameters
from archagent.viz.model_3d import render_threejs_html
from archagent.viz.png_exporter import render_blueprint_png
from archagent.viz.svg_renderer import render_blueprint_svg


class _OfflineLLM:
    def with_structured_output(self, _schema):
        return self

    def invoke(self, _messages):
        return None


USER_TRIPLEX_PROMPT = (
    "for ground floor build a living area, a small pantry, common bathroom, guest room, and a store room\n"
    "in first floor build the kitchen, pooja room, and a bed room with attached bathroom and balcony\n"
    "in the second floor build 2 bedrooms and with one bedroom having attached bathroom"
)

DUPLEX_LARGER_1F_PROMPT = (
    "for ground floor build a living area, small pantry, common bathroom, and a store room\n"
    "in first floor build kitchen, pooja room, 2 bedrooms with one bedroom having attached bathroom and balcony"
)


def test_user_g2_triplex_prompt_preserves_floors_rooms_balcony_and_plot_fill():
    ui = UIParameters(
        plot_width_ft=40.0,
        plot_length_ft=50.0,
        facing="E",
        floors=3,
        ceiling_height_ft=12.0,
        strict_room_lock=True,
        cap_human_scale=False,
        user_setbacks=Setbacks(front_ft=6.0, rear_ft=4.0, left_ft=3.0, right_ft=3.0),
    )
    sb = ui.user_setbacks
    assert sb is not None
    bb = compute_buildable_bounds(ui.plot_width_ft, ui.plot_length_ft, sb)

    brief = run_requirement_analyst({"raw_prompt": USER_TRIPLEX_PROMPT, "ui_params": ui}, llm_override=_OfflineLLM())["brief"]
    assert brief.floors == 3
    per_floor = split_brief_by_floor(brief)

    # Exact per-floor room types (plus ONLY locked staircase)
    g_types = {r.room_type for r in per_floor[0]}
    f1_types = {r.room_type for r in per_floor[1]}
    f2_types = {r.room_type for r in per_floor[2]}
    assert {"living", "pantry", "toilet", "bedroom", "store", "staircase"}.issubset(g_types)
    assert "pooja" not in g_types
    assert {"kitchen", "pooja", "bedroom", "bathroom", "balcony", "staircase"}.issubset(f1_types)
    assert {"bedroom", "bathroom", "staircase"}.issubset(f2_types)
    assert not any(r.id.startswith("lounge_f1") for r in per_floor[1])
    assert not any(r.id.startswith("common_toilet_f1") for r in per_floor[1])
    assert sum(1 for r in per_floor[2] if r.room_type == "bedroom") == 2
    assert sum(1 for r in per_floor[2] if r.room_type == "bathroom") == 1
    assert not any(r.id.startswith("lounge_f2") or r.id.startswith("study_f2") for r in per_floor[2])

    # Balcony on F1 must be attached to F1 bedroom!
    bal_f1 = next(r for r in per_floor[1] if r.room_type == "balcony")
    bed_f1 = next(r for r in per_floor[1] if r.room_type == "bedroom")
    assert bal_f1.is_attached_to == bed_f1.id

    layout = pack_floor_plan(
        brief=brief,
        setbacks=sb,
        buildable=bb,
        ceiling_height_ft=12.0,
        cap_human_scale=False,
        solver_engine="auto",
    )
    assert layout.floors == 3
    # Shared envelope MUST NOT collapse into a tiny 21x20 (420 sq.ft) corner when cap_human_scale=False!
    assert layout.active_envelope.area_sqft >= 480.0, f"Envelope too small: {layout.active_envelope}"

    critic = validate_layout(layout, brief=brief)
    hard_codes = [i.code for i in critic.issues if i.severity == "error"]
    assert "UNREQUESTED_ROOM" not in hard_codes, critic.issues
    assert "STAIRCASE_MISALIGNED" not in hard_codes, critic.issues
    assert "STAIR_LANDING_BLOCKED" not in hard_codes, critic.issues

    # 2D & 3D render smoke checks: top floor (2F) shows FROM 1F (DN) instead of climbing arrow!
    # Also MUST NOT auto-draw unrequested "OPEN TERRACE" labels when the prompt did not ask for one!
    svg_g = render_blueprint_svg(layout, critic=critic, floor=0)
    svg_1f = render_blueprint_svg(layout, critic=critic, floor=1)
    svg_2f = render_blueprint_svg(layout, critic=critic, floor=2)
    assert "UP" in svg_g or "staircase" in svg_g.lower()
    assert "FROM 1F (DN)" in svg_2f
    assert "FROM 1F (DN)" not in svg_1f
    assert "OPEN TERRACE" not in svg_g
    assert "OPEN TERRACE" not in svg_1f
    assert "OPEN TERRACE" not in svg_2f
    assert len(render_blueprint_png(layout, critic=critic, floor=0)) > 5000
    assert len(render_blueprint_png(layout, critic=critic, floor=1)) > 5000
    assert len(render_blueprint_png(layout, critic=critic, floor=2)) > 5000
    html_3d = render_threejs_html(layout, height_px=500)
    assert "useDogleg" in html_3d
    assert "Store Room" in html_3d


def test_g1_duplex_explicit_larger_first_floor_preserves_rooms_and_top_void():
    ui = UIParameters(
        plot_width_ft=40.0,
        plot_length_ft=50.0,
        facing="N",
        floors=2,
        strict_room_lock=True,
        cap_human_scale=False,
    )
    sb = compute_setbacks(ui.plot_width_ft, ui.plot_length_ft)
    bb = compute_buildable_bounds(ui.plot_width_ft, ui.plot_length_ft, sb)

    brief = run_requirement_analyst({"raw_prompt": DUPLEX_LARGER_1F_PROMPT, "ui_params": ui}, llm_override=_OfflineLLM())["brief"]
    assert brief.floors == 2
    per_floor = split_brief_by_floor(brief)

    assert {"living", "pantry", "toilet", "store", "staircase"}.issubset({r.room_type for r in per_floor[0]})
    assert {"kitchen", "pooja", "bedroom", "bathroom", "balcony", "staircase"}.issubset({r.room_type for r in per_floor[1]})
    assert not any(r.id.startswith("lounge_f1") or r.id.startswith("common_toilet_f1") for r in per_floor[1])

    layout = pack_floor_plan(brief=brief, setbacks=sb, buildable=bb, cap_human_scale=False, solver_engine="auto")
    assert layout.floors == 2
    assert layout.active_envelope.area_sqft >= 480.0

    critic = validate_layout(layout, brief=brief)
    hard_codes = [i.code for i in critic.issues if i.severity == "error"]
    assert "UNREQUESTED_ROOM" not in hard_codes, critic.issues
    assert "STAIRCASE_MISALIGNED" not in hard_codes, critic.issues
    assert "STAIR_LANDING_BLOCKED" not in hard_codes, critic.issues

    svg_1f = render_blueprint_svg(layout, critic=critic, floor=1)
    assert "FROM G (DN)" in svg_1f
    assert "OPEN TERRACE" not in svg_1f


def test_g1_duplex_shorthand_template_regression():
    ui = UIParameters(plot_width_ft=30.0, plot_length_ft=40.0, facing="N", floors=2, strict_room_lock=True)
    sb = compute_setbacks(ui.plot_width_ft, ui.plot_length_ft)
    bb = compute_buildable_bounds(ui.plot_width_ft, ui.plot_length_ft, sb)

    brief = run_requirement_analyst({"raw_prompt": "3BHK duplex 30x40 north facing", "ui_params": ui}, llm_override=_OfflineLLM())["brief"]
    assert brief.floors == 2
    per_floor = split_brief_by_floor(brief)
    # Shorthand prompt still gets classic Indian duplex Family Lounge on 1F!
    assert any(r.id == "lounge_f1" for r in per_floor[1])

    layout = pack_floor_plan(brief=brief, setbacks=sb, buildable=bb, solver_engine="auto")
    critic = validate_layout(layout, brief=brief)
    assert critic.passed, critic.issues
    assert critic.hard_errors == 0
    assert "FROM G (DN)" in render_blueprint_svg(layout, critic=critic, floor=1)


def test_explicit_open_terrace_triplex_builds_tiled_parapet_terrace():
    prompt = (
        "for ground floor build a living area, kitchen, dining, and common bathroom\n"
        "in first floor build 2 bedrooms with one bedroom having attached bathroom\n"
        "in second floor build 1 bedroom and an open terrace"
    )
    ui = UIParameters(
        plot_width_ft=40.0,
        plot_length_ft=50.0,
        facing="E",
        floors=3,
        ceiling_height_ft=12.0,
        strict_room_lock=True,
        cap_human_scale=False,
        user_setbacks=Setbacks(front_ft=6.0, rear_ft=4.0, left_ft=3.0, right_ft=3.0),
    )
    sb = ui.user_setbacks
    assert sb is not None
    bb = compute_buildable_bounds(ui.plot_width_ft, ui.plot_length_ft, sb)

    brief = run_requirement_analyst({"raw_prompt": prompt, "ui_params": ui}, llm_override=_OfflineLLM())["brief"]
    assert brief.floors == 3
    per_floor = split_brief_by_floor(brief)
    ter_spec = next((r for r in per_floor[2] if "terrace" in r.id.lower() or "terrace" in r.name.lower()), None)
    assert ter_spec is not None, f"Open Terrace missing on 2F: {per_floor[2]}"
    assert ter_spec.is_attached_to is None
    assert ter_spec.room_type == "balcony"

    layout = pack_floor_plan(brief=brief, setbacks=sb, buildable=bb, ceiling_height_ft=12.0, cap_human_scale=False, solver_engine="auto")
    critic = validate_layout(layout, brief=brief)
    assert critic.passed, critic.issues
    assert critic.hard_errors == 0

    ter_room = next((r for r in layout.rooms if r.floor == 2 and "terrace" in r.name.lower()), None)
    assert ter_room is not None
    assert ter_room.area_sqft >= 70.0
    assert any(d.floor == 2 and (d.room_a == ter_room.id or d.room_b == ter_room.id) for d in layout.doors)

    svg_1f = render_blueprint_svg(layout, critic=critic, floor=1)
    svg_2f = render_blueprint_svg(layout, critic=critic, floor=2)
    assert "OPEN TERRACE" not in svg_1f
    assert "OPEN TERRACE" in svg_2f
    assert 'stroke-dasharray="5,3"' in svg_2f
    assert len(render_blueprint_png(layout, critic=critic, floor=2)) > 5000

    html_3d = render_threejs_html(layout, height_px=500)
    assert "isTerraceRoom" in html_3d
    assert "PARAPET_H" in html_3d
    assert "Open Terrace" in html_3d


def test_explicit_open_terrace_single_floor_and_exclusion():
    ui = UIParameters(plot_width_ft=35.0, plot_length_ft=45.0, facing="N", floors=1, strict_room_lock=True)
    brief_with = run_requirement_analyst(
        {"raw_prompt": "2BHK house with open terrace", "ui_params": ui},
        llm_override=_OfflineLLM(),
    )["brief"]
    assert any("terrace" in r.name.lower() for r in brief_with.rooms)

    brief_without = run_requirement_analyst(
        {"raw_prompt": "2BHK house with no terrace", "ui_params": ui},
        llm_override=_OfflineLLM(),
    )["brief"]
    assert not any("terrace" in r.name.lower() for r in brief_without.rooms)
