"""Geometry invariants across multiple Indian residential plot sizes."""

from __future__ import annotations

import pytest
from shapely.geometry import Polygon

from archagent.agents.requirement_analyst import build_default_rooms
from archagent.geometry.bsp_packer import compass_north_angle_deg, pack_floor_plan
from archagent.geometry.connectivity import room_to_polygon
from archagent.geometry.validator import validate_layout
from archagent.rag.rules_engine import compute_buildable_bounds, compute_setbacks
from archagent.schemas import ArchitecturalBrief


@pytest.mark.parametrize(
    "width,length,bhk,facing,features",
    [
        (20.0, 30.0, 1, "E", []),
        (25.0, 35.0, 2, "N", ["pooja"]),
        (30.0, 40.0, 2, "N", ["courtyard", "pooja", "utility"]),
        (30.0, 40.0, 3, "W", ["open_kitchen", "pooja"]),
        (40.0, 60.0, 3, "S", ["parking", "courtyard", "study", "utility"]),
    ],
)
def test_bsp_packer_zero_overlap_and_in_bounds(width, length, bhk, facing, features):
    rooms, adjs = build_default_rooms(bhk, features)
    brief = ArchitecturalBrief(
        plot_width_ft=width,
        plot_length_ft=length,
        facing=facing,
        floors=1,
        bedrooms_count=bhk,
        special_features=features,
        rooms=rooms,
        adjacencies=adjs,
    )
    sb = compute_setbacks(width, length)
    buildable = compute_buildable_bounds(width, length, sb)
    layout = pack_floor_plan(brief, sb, buildable)

    assert len(layout.rooms) >= len(rooms)
    assert len(layout.walls) >= 4
    assert len(layout.doors) >= 1

    # Strict zero pairwise overlaps
    polys = [room_to_polygon(r) for r in layout.rooms]
    for i in range(len(polys)):
        for j in range(i + 1, len(polys)):
            assert polys[i].intersection(polys[j]).area <= 1e-2

    # Strict containment within buildable box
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

    # All rooms must sum to active enclosed envelope with zero gaps
    assert abs(sum(r.area_sqft for r in layout.rooms) - layout.active_envelope.area_sqft) < 2.0

    # Critic must find zero overlaps, out-of-bounds, door-limit violations, or pass-throughs
    critic = validate_layout(layout, adjacencies=adjs, brief=brief)
    codes = {i.code for i in critic.issues if i.severity == "error"}
    assert "OVERLAP" not in codes
    assert "OUT_OF_BOUNDS" not in codes
    assert "UNREACHABLE_ROOM" not in codes
    assert "DOOR_LIMIT_EXCEEDED" not in codes
    assert "BEDROOM_PASS_THROUGH" not in codes


def test_compass_rotation():
    assert compass_north_angle_deg("S") == 0.0
    assert compass_north_angle_deg("E") == 90.0
    assert compass_north_angle_deg("N") == 180.0
    assert compass_north_angle_deg("W") == 270.0
