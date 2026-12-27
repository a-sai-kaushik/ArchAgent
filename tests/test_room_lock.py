"""Tests for Strict Room Lock blocking unrequested/hallucinated LLM rooms."""

from __future__ import annotations

from archagent.agents.requirement_analyst import _filter_and_lock_rooms
from archagent.schemas import ArchitecturalBrief, RoomSpec, UIParameters


def test_strict_room_lock_strips_hallucinated_optional_rooms():
    hallucinated = ArchitecturalBrief(
        plot_width_ft=50.0,
        plot_length_ft=60.0,
        facing="N",
        bedrooms_count=2,
        special_features=["balcony", "foyer", "study", "parking", "courtyard", "pooja", "utility"],
        rooms=[
            RoomSpec(id="living", name="Living", room_type="living", target_area_sqft=200.0),
            RoomSpec(id="dining", name="Dining", room_type="dining", target_area_sqft=110.0),
            RoomSpec(id="kitchen", name="Kitchen", room_type="kitchen", target_area_sqft=90.0),
            RoomSpec(id="open_kitchen", name="Open Kitchen", room_type="kitchen", target_area_sqft=90.0),
            RoomSpec(id="balcony", name="Balcony", room_type="balcony", target_area_sqft=60.0),
            RoomSpec(id="foyer", name="Foyer", room_type="foyer", target_area_sqft=50.0),
            RoomSpec(id="study", name="Study", room_type="study", target_area_sqft=90.0),
            RoomSpec(id="parking", name="Parking", room_type="parking", target_area_sqft=150.0),
            RoomSpec(id="courtyard", name="Courtyard", room_type="courtyard", target_area_sqft=80.0),
            RoomSpec(id="pooja", name="Pooja", room_type="pooja", target_area_sqft=25.0),
            RoomSpec(id="utility", name="Utility", room_type="utility", target_area_sqft=30.0),
            RoomSpec(id="master_bedroom", name="Master Bedroom", room_type="master_bedroom", target_area_sqft=165.0),
            RoomSpec(id="bedroom_2", name="Bedroom 2", room_type="bedroom", target_area_sqft=130.0),
            RoomSpec(id="master_toilet", name="Master Toilet", room_type="toilet", target_area_sqft=108.0, is_attached_to="master_bedroom"),
            RoomSpec(id="common_toilet", name="Common Toilet", room_type="toilet", target_area_sqft=95.0),
        ],
    )
    ui = UIParameters(plot_width_ft=50.0, plot_length_ft=60.0, strict_room_lock=True)
    locked = _filter_and_lock_rooms(hallucinated, "2BHK north-facing house with open kitchen and pooja room", ui)
    types = {r.room_type for r in locked.rooms}

    assert "pooja" in types
    assert "kitchen" in types
    # ZERO hallucinated optional rooms allowed!
    for forbidden in ("balcony", "foyer", "study", "parking", "courtyard", "utility"):
        assert forbidden not in types
    # Deduplicated kitchen
    assert sum(1 for r in locked.rooms if r.room_type == "kitchen") == 1
    # Toilets capped at realistic human scale (no 108 sq.ft monsters!)
    for t in (r for r in locked.rooms if r.room_type == "toilet"):
        assert t.target_area_sqft <= 56.0
    # Living >= largest Bedroom
    living = next(r for r in locked.rooms if r.room_type == "living")
    max_bed = max(r.target_area_sqft for r in locked.rooms if r.room_type in {"bedroom", "master_bedroom"})
    assert living.target_area_sqft >= max_bed


def test_explicit_room_list_omits_unrequested_dining_and_extra_toilet():
    ui = UIParameters(plot_width_ft=40.0, plot_length_ft=50.0, strict_room_lock=True)
    locked = _filter_and_lock_rooms(None, "only living, kitchen, 2 bedrooms, and 1 bathroom", ui)
    types = [r.room_type for r in locked.rooms]
    assert "dining" not in types
    assert types.count("toilet") + types.count("bathroom") == 1
    assert types.count("master_bedroom") + types.count("bedroom") == 2
    assert "living" in types and "kitchen" in types
