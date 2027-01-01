"""Indicative Indian residential planning standards & modeling constants (single source of truth).

Constant Classification (AUD-009):
- A — engineering_assumption: geometric/modeling assumptions (grid snap, wall thickness, clearances)
- B — design_heuristic: planning/human-scale heuristics (area caps, aspect ratios, privacy/circulation)
- C — rendering_constant: display/sheet compass mapping
- D — unverified_regulatory_reference: unsourced numbers historically referencing NBC/residential norms;
      NOT verified statutory/legal requirements. Always verify against applicable local bye-laws.
- E — taxonomy_token: string tokens used for room classification

Free homeowner preferences (style text, finish tier, budget, topology variant seed, retry count)
remain intentionally unconstrained.
"""

from __future__ import annotations

from archagent.schemas import Direction, RoomType

# Explicit A-E classification registry for every module constant (AUD-009)
CONSTANT_CLASSIFICATIONS: dict[str, str] = {
    "SNAP_FT": "A:engineering_assumption",
    "EXTERIOR_WALL_THICKNESS_FT": "A:engineering_assumption",
    "INTERIOR_WALL_THICKNESS_FT": "A:engineering_assumption",
    "MIN_DOOR_SHARED_EDGE_FT": "A:engineering_assumption",
    "MAIN_DOOR_MIN_FT": "B:design_heuristic",
    "MAIN_DOOR_MAX_FT": "B:design_heuristic",
    "STANDARD_DOOR_FT": "B:design_heuristic",
    "WET_DOOR_FT": "B:design_heuristic",
    "WINDOW_SILL_STANDARD_FT": "A:engineering_assumption",
    "WINDOW_SILL_DAYLIGHT_FT": "A:engineering_assumption",
    "WINDOW_SILL_VENT_FT": "A:engineering_assumption",
    "WINDOW_HEIGHT_STANDARD_FT": "A:engineering_assumption",
    "WINDOW_HEIGHT_DAYLIGHT_FT": "A:engineering_assumption",
    "WINDOW_HEIGHT_VENT_FT": "A:engineering_assumption",
    "CEILING_HEIGHT_MIN_BYELAW_FT": "D:unverified_regulatory_reference",
    "CEILING_HEIGHT_MAX_STANDARD_FT": "B:design_heuristic",
    "MIN_ROOM_NORMS": "D:unverified_regulatory_reference",
    "ROOM_AREA_SPECS": "B:design_heuristic",
    "MAX_SERVICE_AREA_SQFT": "B:design_heuristic",
    "ASPECT_RATIO_RELAXED": "B:design_heuristic",
    "MAX_ASPECT_RATIO_HABITABLE": "B:design_heuristic",
    "MAX_ASPECT_RATIO_RELAXED": "B:design_heuristic",
    "COMMON_TOILET_TOKENS": "E:taxonomy_token",
    "PASS_THROUGH_BLOCKED_TYPES": "B:design_heuristic",
    "CIRCULATION_HUB_TYPES": "B:design_heuristic",
    "SINGLE_DOOR_TYPES": "B:design_heuristic",
    "NORTH_ANGLE_CW_DEG": "C:rendering_constant",
    "ZONING_TEMPLATE_TIERS": "B:design_heuristic",
}

# [A: engineering_assumption] Wall thickness & door-edge modeling assumptions (feet)
SNAP_FT: float = 0.25
EXTERIOR_WALL_THICKNESS_FT: float = 0.75  # 9 in nominal masonry assumption
INTERIOR_WALL_THICKNESS_FT: float = 0.375  # 4.5 in nominal partition assumption
MIN_DOOR_SHARED_EDGE_FT: float = 2.25

# [B: design_heuristic] Indicative opening widths (feet; not statutory requirements)
MAIN_DOOR_MIN_FT: float = 3.0
MAIN_DOOR_MAX_FT: float = 3.75
STANDARD_DOOR_FT: float = 3.0
WET_DOOR_FT: float = 2.5

# [A: engineering_assumption] Window sill/head modeling geometry (feet)
WINDOW_SILL_STANDARD_FT: float = 3.0
WINDOW_SILL_DAYLIGHT_FT: float = 2.5
WINDOW_SILL_VENT_FT: float = 5.0
WINDOW_HEIGHT_STANDARD_FT: float = 4.0
WINDOW_HEIGHT_DAYLIGHT_FT: float = 4.5
WINDOW_HEIGHT_VENT_FT: float = 2.0

# [D: unverified_regulatory_reference] / [B: design_heuristic] Ceiling height reference range (feet)
# Unverified against a specific municipal notification — confirm locally before construction.
CEILING_HEIGHT_MIN_BYELAW_FT: float = 9.0  # ~2.75 m indicative habitable height reference
CEILING_HEIGHT_MAX_STANDARD_FT: float = 12.0  # [B: design_heuristic] typical single-floor max

# [D: unverified_regulatory_reference] Indicative room minimums: (min_width_ft, min_area_sqft)
# NOT verified mandatory legal requirements; confirm against applicable local building bye-laws.
MIN_ROOM_NORMS: dict[RoomType, tuple[float, float]] = {
    "living": (9.5, 110.0),
    "dining": (7.5, 65.0),
    "kitchen": (6.0, 50.0),
    "bedroom": (9.0, 95.0),
    "master_bedroom": (9.5, 110.0),
    "toilet": (3.75, 16.0),
    "bathroom": (4.0, 20.0),
    "pooja": (3.5, 14.0),
    "courtyard": (5.0, 30.0),
    "utility": (3.5, 16.0),
    "pantry": (4.0, 20.0),
    "store": (4.0, 18.0),
    "parking": (9.5, 140.0),
    "foyer": (4.0, 20.0),
    "balcony": (3.25, 18.0),
    "corridor": (3.0, 12.0),
    "study": (7.0, 60.0),
    "staircase": (6.0, 48.0),
}

# [B: design_heuristic] Human-scale residential planning targets: (target_area_sqft, max_cap_sqft, min_width_ft)
ROOM_AREA_SPECS: dict[RoomType, tuple[float, float, float]] = {
    "living": (210.0, 340.0, 11.0),
    "dining": (115.0, 175.0, 8.5),
    "kitchen": (92.0, 140.0, 7.0),
    "master_bedroom": (165.0, 225.0, 10.5),
    "bedroom": (132.0, 180.0, 9.5),
    "toilet": (38.0, 56.0, 4.25),
    "bathroom": (42.0, 58.0, 4.5),
    "pooja": (24.0, 36.0, 3.75),
    "courtyard": (72.0, 130.0, 6.0),
    "utility": (32.0, 52.0, 4.0),
    "pantry": (48.0, 90.0, 4.5),
    "store": (42.0, 80.0, 4.5),
    "parking": (200.0, 280.0, 10.5),
    "foyer": (42.0, 68.0, 4.5),
    "balcony": (52.0, 90.0, 4.5),
    "corridor": (48.0, 180.0, 3.5),
    "study": (90.0, 140.0, 8.0),
    "staircase": (70.0, 120.0, 6.5),
}

# [B: design_heuristic] Human-scale maximum service caps (prevents oversized toilets/pooja/utility on big plots)
MAX_SERVICE_AREA_SQFT: dict[RoomType, float] = {
    "toilet": 68.0,
    "bathroom": 72.0,
    "pooja": 45.0,
    "utility": 65.0,
    "pantry": 95.0,
    "store": 90.0,
}

# [B: design_heuristic] Aspect ratio limits
ASPECT_RATIO_RELAXED: set[RoomType] = {
    "corridor",
    "balcony",
    "utility",
    "parking",
    "foyer",
    "toilet",
    "pooja",
    "pantry",
    "store",
}
MAX_ASPECT_RATIO_HABITABLE: float = 2.8
MAX_ASPECT_RATIO_RELAXED: float = 6.0

# [E: taxonomy_token] Shared/common toilet keywords & [B: design_heuristic] privacy/circulation heuristics
COMMON_TOILET_TOKENS: tuple[str, ...] = ("common", "shared", "guest", "public", "powder")
PASS_THROUGH_BLOCKED_TYPES: set[RoomType] = {
    "toilet",
    "bathroom",
    "bedroom",
    "master_bedroom",
    "pooja",
    "utility",
    "pantry",
    "store",
    "study",
    "kitchen",
}
CIRCULATION_HUB_TYPES: set[RoomType] = {
    "foyer",
    "living",
    "dining",
    "corridor",
    "courtyard",
    "parking",
}
SINGLE_DOOR_TYPES: set[RoomType] = {"toilet", "bathroom", "pooja", "pantry", "store", "study", "balcony"}

# [C: rendering_constant] Compass mapping (road is always at bottom y=0)
NORTH_ANGLE_CW_DEG: dict[Direction, float] = {
    "S": 0.0,
    "SE": 45.0,
    "E": 90.0,
    "NE": 135.0,
    "N": 180.0,
    "NW": 225.0,
    "W": 270.0,
    "SW": 315.0,
}

# [B: design_heuristic] Zoning template tiers matching knowledge_base/zoning_templates/indian_residential_templates.md
ZONING_TEMPLATE_TIERS: tuple[tuple[float, str], ...] = (
    (950.0, "Compact Spine Template"),
    (1600.0, "Standard L-Hub & Spine Template"),
    (2600.0, "Medium Asymmetric Wing Template"),
    (float("inf"), "Large Villa Garden-Buffer Template"),
)


def select_zoning_template_key(plot_area_sqft: float) -> str:
    """Return the exact zoning template title matching a plot area tier."""
    for max_area, name in ZONING_TEMPLATE_TIERS:
        if plot_area_sqft <= max_area:
            return name
    return ZONING_TEMPLATE_TIERS[-1][1]


def check_ceiling_height_standard(ceiling_height_ft: float) -> str | None:
    """Return an indicative planning warning if ceiling height is outside the unverified reference range."""
    if ceiling_height_ft < CEILING_HEIGHT_MIN_BYELAW_FT:
        return (
            f"Ceiling height ({ceiling_height_ft:.1f} ft) is not according to standards; "
            f"indicative residential planning reference (verify local bye-laws) is "
            f"{CEILING_HEIGHT_MIN_BYELAW_FT:.1f}–{CEILING_HEIGHT_MAX_STANDARD_FT:.1f} ft."
        )
    if ceiling_height_ft > CEILING_HEIGHT_MAX_STANDARD_FT:
        return (
            f"Ceiling height ({ceiling_height_ft:.1f} ft) exceeds standard single-floor residential range; "
            f"indicative residential planning heuristic is "
            f"{CEILING_HEIGHT_MIN_BYELAW_FT:.1f}–{CEILING_HEIGHT_MAX_STANDARD_FT:.1f} ft."
        )
    return None


def _normalize_room_type_key(room_type_or_id: str) -> RoomType | None:
    key = room_type_or_id.strip().lower()
    if key in MIN_ROOM_NORMS:
        return key  # type: ignore[return-value]
    if key.startswith("bedroom_"):
        return "bedroom"
    if key.startswith("master_bedroom"):
        return "master_bedroom"
    if key.startswith(("master_toilet", "common_toilet")):
        return "toilet"
    return None


def check_room_request_standard(
    room_type_or_id: str,
    target_area_sqft: float | None = None,
    width_ft: float | None = None,
    length_ft: float | None = None,
) -> str | None:
    """Check user-requested room dimensions/area against bye-law minimums and service caps."""
    rtype = _normalize_room_type_key(room_type_or_id)
    if rtype is None:
        return None

    min_dim, min_area = MIN_ROOM_NORMS[rtype]
    max_svc = MAX_SERVICE_AREA_SQFT.get(rtype)
    label = room_type_or_id.replace("_", " ").title()

    eff_area = target_area_sqft
    if eff_area is None and width_ft is not None and length_ft is not None:
        eff_area = round(width_ft * length_ft, 1)

    if width_ft is not None and length_ft is not None:
        short_side = min(width_ft, length_ft)
        if short_side < min_dim:
            range_str = (
                f"at least {min_dim:.1f} ft wide and {min_area:.0f}–{max_svc:.0f} sq.ft"
                if max_svc
                else f"at least {min_dim:.1f} ft wide and >= {min_area:.0f} sq.ft"
            )
            return (
                f"{label} ({width_ft:.1f}x{length_ft:.1f} ft) is not according to standards; "
                f"indicative residential planning reference (verify local bye-laws): {range_str}."
            )

    if eff_area is not None:
        if eff_area < min_area:
            range_str = f"{min_area:.0f}–{max_svc:.0f} sq.ft" if max_svc else f">= {min_area:.0f} sq.ft"
            return (
                f"{label} ({eff_area:.0f} sq.ft) is not according to standards; "
                f"indicative residential planning reference (verify local bye-laws): {range_str} (min side {min_dim:.1f} ft)."
            )
        if max_svc is not None and eff_area > max_svc:
            return (
                f"{label} ({eff_area:.0f} sq.ft) exceeds standard service room norms; "
                f"indicative planning heuristic is between {min_area:.0f} and {max_svc:.0f} sq.ft "
                f"(min side {min_dim:.1f} ft)."
            )

    return None
