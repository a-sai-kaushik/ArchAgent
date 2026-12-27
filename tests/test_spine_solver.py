"""Tests for the Staggered Spine-BSP solver, single-entry door rules & human-scale envelopes."""

from __future__ import annotations

import pytest
from shapely.geometry import Polygon

from archagent.agents.requirement_analyst import build_default_rooms
from archagent.geometry.connectivity import room_to_polygon
from archagent.geometry.spine_solver import solve_floor_plan
from archagent.geometry.validator import validate_layout
from archagent.rag.rules_engine import compute_buildable_bounds, compute_setbacks
from archagent.schemas import ArchitecturalBrief


@pytest.mark.parametrize(
    "width,length,bhk,features,include_dining,toilets",
    [
        (20.0, 30.0, 1, [], True, 1),
        (25.0, 35.0, 2, ["pooja"], True, 2),
        (30.0, 40.0, 2, ["open_kitchen", "pooja"], True, 2),
        (40.0, 50.0, 3, ["parking", "utility"], True, 2),
        (50.0, 60.0, 2, [], False, 1),  # Strict oversized plot!
        (50.0, 60.0, 3, ["courtyard", "utility"], True, 2),
    ],
)
def test_spine_solver_invariants_and_door_limits(width, length, bhk, features, include_dining, toilets):
    rooms, adjs = build_default_rooms(bhk, features, include_dining=include_dining, toilet_count=toilets)
    brief = ArchitecturalBrief(
        plot_width_ft=width,
        plot_length_ft=length,
        facing="N",
        bedrooms_count=bhk,
        special_features=features,
        rooms=rooms,
        adjacencies=adjs,
    )
    sb = compute_setbacks(width, length)
    buildable = compute_buildable_bounds(width, length, sb)
    layout = solve_floor_plan(brief, sb, buildable, cap_human_scale=True)

    # Zero pairwise overlaps
    polys = [room_to_polygon(r) for r in layout.rooms]
    for i in range(len(polys)):
        for j in range(i + 1, len(polys)):
            assert polys[i].intersection(polys[j]).area <= 1e-2

    # Strictly inside buildable bounds
    b_poly = Polygon(
        [
            (buildable.x, buildable.y),
            (buildable.x + buildable.width, buildable.y),
            (buildable.x + buildable.width, buildable.y + buildable.height),
            (buildable.x, buildable.y + buildable.height),
        ]
    )
    for p in polys:
        assert b_poly.buffer(1e-2).covers(p)

    # Exact fill of active envelope (no gaps inside enclosed house)
    env = layout.active_envelope
    assert abs(sum(r.area_sqft for r in layout.rooms) - env.area_sqft) < 2.0

    # Strict architectural rule engine validation
    critic = validate_layout(layout, adjacencies=adjs, brief=brief)
    codes = {i.code for i in critic.issues if i.severity == "error"}
    assert "OVERLAP" not in codes
    assert "OUT_OF_BOUNDS" not in codes
    assert "UNREQUESTED_ROOM" not in codes
    assert "DOOR_LIMIT_EXCEEDED" not in codes
    assert "BEDROOM_PASS_THROUGH" not in codes
    assert "UNREACHABLE_ROOM" not in codes
    assert critic.single_entry_bedrooms_ok is True

    # On 50x60 2BHK strict plot, human-scale capping MUST reserve open garden and prevent 100+ sq.ft toilets!
    if width == 50.0 and length == 60.0 and bhk == 2:
        assert layout.footprint is not None
        assert layout.footprint.area_sqft < buildable.area_sqft - 200.0
        for r in layout.rooms:
            if r.room_type == "toilet":
                assert r.area_sqft <= 60.0
