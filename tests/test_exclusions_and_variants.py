"""Tests for negative exclusions ('no hallway', 'no bathroom in master bedroom') and distinct layout variants."""

from __future__ import annotations

from archagent.agents.requirement_analyst import _filter_and_lock_rooms
from archagent.geometry.spine_solver import solve_floor_plan
from archagent.geometry.validator import validate_layout
from archagent.rag.rules_engine import compute_buildable_bounds, compute_setbacks
from archagent.schemas import ArchitecturalBrief, RoomSpec, UIParameters


def test_user_prompt_excludes_hallway_and_master_bath():
    # Even if an 8B LLM hallucinates Master Toilet anyway, Requirement Analyst MUST strip it!
    llm_hallucinated = ArchitecturalBrief(
        plot_width_ft=50.0,
        plot_length_ft=60.0,
        facing="N",
        bedrooms_count=2,
        rooms=[
            RoomSpec(id="living", name="Living", room_type="living", target_area_sqft=220.0),
            RoomSpec(id="dining", name="Dining", room_type="dining", target_area_sqft=115.0),
            RoomSpec(id="kitchen", name="Kitchen", room_type="kitchen", target_area_sqft=95.0),
            RoomSpec(id="master_bedroom", name="Master Bedroom", room_type="master_bedroom", target_area_sqft=165.0),
            RoomSpec(
                id="master_toilet",
                name="Master Toilet",
                room_type="toilet",
                target_area_sqft=42.0,
                is_attached_to="master_bedroom",
            ),
            RoomSpec(id="bedroom_2", name="Bedroom 2", room_type="bedroom", target_area_sqft=130.0),
            RoomSpec(id="common_toilet", name="Common Toilet", room_type="toilet", target_area_sqft=38.0),
        ],
    )
    prompt = "2bhk house with no bathroom in the master bedroom and no hallway"
    ui = UIParameters(plot_width_ft=50.0, plot_length_ft=60.0, facing="N", strict_room_lock=True)
    brief = _filter_and_lock_rooms(llm_hallucinated, prompt, ui)

    assert brief.allow_hallway is False
    assert brief.allow_attached_bath is False
    assert "no_hallway" in brief.excluded_features
    assert "no_attached_bath" in brief.excluded_features
    assert all(r.id != "master_toilet" and r.is_attached_to is None for r in brief.rooms)

    sb = compute_setbacks(50.0, 60.0)
    b = compute_buildable_bounds(50.0, 60.0, sb)
    layout = solve_floor_plan(brief, sb, b, cap_human_scale=True)
    assert all(r.room_type != "corridor" for r in layout.rooms)
    assert all(r.id != "master_toilet" and r.is_attached_to is None for r in layout.rooms)

    critic = validate_layout(layout, adjacencies=brief.adjacencies, brief=brief)
    err_codes = {i.code for i in critic.issues if i.severity == "error"}
    assert "OVERLAP" not in err_codes
    assert "DOOR_LIMIT_EXCEEDED" not in err_codes
    assert "BEDROOM_PASS_THROUGH" not in err_codes
    assert "UNREACHABLE_ROOM" not in err_codes
    assert critic.single_entry_bedrooms_ok is True


def test_layout_variants_produce_distinct_plans():
    signatures = set()
    for v in (1, 2, 3):
        ui = UIParameters(plot_width_ft=40.0, plot_length_ft=50.0, facing="N", layout_variant=v)
        brief = _filter_and_lock_rooms(None, "2BHK north-facing house with kitchen", ui)
        sb = compute_setbacks(40.0, 50.0)
        b = compute_buildable_bounds(40.0, 50.0, sb)
        layout = solve_floor_plan(brief, sb, b, cap_human_scale=True)
        sig = (
            layout.solver_name,
            tuple(sorted((r.id, round(r.x, 1), round(r.y, 1)) for r in layout.rooms if not r.is_circulation)),
        )
        signatures.add(sig)
    assert len(signatures) == 3


def test_doors_swing_inward_into_bedrooms_and_bathrooms():
    ui = UIParameters(plot_width_ft=30.0, plot_length_ft=40.0, facing="N", layout_variant=0)
    brief = _filter_and_lock_rooms(None, "2BHK north-facing house with open kitchen and pooja room", ui)
    sb = compute_setbacks(30.0, 40.0)
    b = compute_buildable_bounds(30.0, 40.0, sb)
    layout = solve_floor_plan(brief, sb, b, cap_human_scale=True)
    by_id = {r.id: r for r in layout.rooms}

    checked = 0
    for d in layout.doors:
        if d.is_main_entrance or d.opening_type == "open_arch" or not d.room_b:
            continue
        ra, rb = by_id[d.room_a], by_id[d.room_b]
        # Whenever a door connects a hallway/dining/living to a bedroom or bath, it MUST swing into the bedroom/bath!
        if ra.room_type in {"corridor", "dining", "living"} and rb.room_type in {"bedroom", "master_bedroom", "toilet", "bathroom"}:
            target = rb
        elif rb.room_type in {"corridor", "dining", "living"} and ra.room_type in {"bedroom", "master_bedroom", "toilet", "bathroom"}:
            target = ra
        else:
            continue
        if d.orientation == "vertical":
            expected = 1 if target.cx >= d.x else -1
        else:
            expected = 1 if target.cy >= d.y else -1
        assert d.swing_sign == expected, f"Door {d.id} ({ra.name} <-> {rb.name}) swung out into {ra.name}/{rb.name}!"
        checked += 1
    assert checked >= 3


def test_common_toilet_never_attaches_to_bedroom():
    # Reproduce the exact bug from plan_20261227_151616 where LLM tagged common_toilet.is_attached_to="bedroom_3"
    llm_bad = ArchitecturalBrief(
        plot_width_ft=50.0,
        plot_length_ft=60.0,
        facing="N",
        bedrooms_count=3,
        rooms=[
            RoomSpec(id="living", name="Living Room", room_type="living", target_area_sqft=240.0),
            RoomSpec(id="dining", name="Dining Hall", room_type="dining", target_area_sqft=130.0),
            RoomSpec(id="kitchen", name="Kitchen", room_type="kitchen", target_area_sqft=110.0),
            RoomSpec(id="pooja", name="Pooja Room", room_type="pooja", target_area_sqft=30.0),
            RoomSpec(id="master_bedroom", name="Master Bedroom", room_type="master_bedroom", target_area_sqft=170.0),
            RoomSpec(id="master_toilet", name="Master Toilet", room_type="toilet", target_area_sqft=45.0, is_attached_to="master_bedroom"),
            RoomSpec(id="bedroom_2", name="Bedroom 2", room_type="bedroom", target_area_sqft=140.0),
            RoomSpec(id="bedroom_2_toilet", name="Bedroom 2 Toilet", room_type="toilet", target_area_sqft=42.0, is_attached_to="bedroom_2"),
            RoomSpec(id="bedroom_3", name="Bedroom 3", room_type="bedroom", target_area_sqft=130.0),
            RoomSpec(id="common_toilet", name="Common Toilet", room_type="toilet", target_area_sqft=42.0, is_attached_to="bedroom_3"),
        ],
    )
    prompt = "build a 3 bhk house with 2 of the bedrooms having attached bathroom and include a pooja room beside dining hall"
    ui = UIParameters(plot_width_ft=50.0, plot_length_ft=60.0, facing="N", strict_room_lock=True)
    brief = _filter_and_lock_rooms(llm_bad, prompt, ui)
    common = next(r for r in brief.rooms if r.id == "common_toilet")
    assert common.is_attached_to is None

    sb = compute_setbacks(50.0, 60.0)
    b = compute_buildable_bounds(50.0, 60.0, sb)
    layout = solve_floor_plan(brief, sb, b, cap_human_scale=True)
    by_id = {r.id: r for r in layout.rooms}

    # Verify Common Toilet door connects to Hallway/hub — NEVER to Bedroom 3!
    ct_doors = [d for d in layout.doors if "common_toilet" in (d.room_a, d.room_b)]
    assert len(ct_doors) == 1
    other_id = ct_doors[0].room_b if ct_doors[0].room_a == "common_toilet" else ct_doors[0].room_a
    assert other_id is not None and by_id[other_id].room_type == "corridor"

    critic = validate_layout(layout, adjacencies=brief.adjacencies, brief=brief)
    err_codes = {i.code for i in critic.issues if i.severity == "error"}
    assert "COMMON_TOILET_PRIVATE_ACCESS" not in err_codes
    assert "DOOR_LIMIT_EXCEEDED" not in err_codes
    assert "BEDROOM_PASS_THROUGH" not in err_codes
