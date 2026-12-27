"""Intent Parsing & Spatial Constraint Extraction (Semantic Parsing: Hard vs. Soft Constraints)."""

from __future__ import annotations

import re

from archagent.schemas import (
    AdjacencyRule,
    AreaRequirement,
    ClarificationQuestion,
    Direction,
    ExtractedConstraint,
    SpatialIntent,
)
from archagent.standards import check_room_request_standard

# Canonical room noun normalization for deterministic regex constraint extraction
_ROOM_ALIASES: dict[str, str] = {
    "master bedroom": "master_bedroom",
    "master bed": "master_bedroom",
    "master suite": "master_bedroom",
    "bedroom 2": "bedroom_2",
    "bedroom 3": "bedroom_3",
    "second bedroom": "bedroom_2",
    "guest bedroom": "bedroom_2",
    "kids bedroom": "bedroom_2",
    "bedroom": "bedroom",
    "living room": "living",
    "living hall": "living",
    "living": "living",
    "hall": "living",
    "dining room": "dining",
    "dining area": "dining",
    "dining": "dining",
    "open kitchen": "kitchen",
    "kitchen": "kitchen",
    "attached bath": "toilet",
    "attached bathroom": "toilet",
    "attached toilet": "toilet",
    "master toilet": "toilet",
    "master bathroom": "toilet",
    "common toilet": "toilet",
    "common bathroom": "toilet",
    "bathroom": "toilet",
    "bath": "toilet",
    "toilet": "toilet",
    "washroom": "toilet",
    "pooja room": "pooja",
    "puja room": "pooja",
    "prayer room": "pooja",
    "pooja": "pooja",
    "puja": "pooja",
    "courtyard": "courtyard",
    "utility area": "utility",
    "utility": "utility",
    "laundry": "utility",
    "study room": "study",
    "home office": "study",
    "study": "study",
    "office": "study",
    "parking": "parking",
    "car parking": "parking",
    "garage": "parking",
    "foyer": "foyer",
    "balcony": "balcony",
    "verandah": "balcony",
    "sit-out": "balcony",
    "sitout": "balcony",
}

_ROOM_PATTERN = "|".join(sorted((re.escape(k) for k in _ROOM_ALIASES), key=len, reverse=True))

# Verified plot-local axes mapping (front = road edge at bottom y=0, rear = top y=L, left = x=0, right = x=W)
# Matches compass_north_angle_deg in spine_solver.py:
#   N-facing: front=N, rear=S, left=E, right=W  (north arrow 180 deg)
#   S-facing: front=S, rear=N, left=W, right=E  (north arrow 0 deg)
#   E-facing: front=E, rear=W, left=S, right=N  (north arrow 90 deg)
#   W-facing: front=W, rear=E, left=N, right=S  (north arrow 270 deg)
_FACING_AXIS_MAP: dict[str, dict[str, tuple[str, ...]]] = {
    "N": {
        "N": ("front",),
        "S": ("back",),
        "E": ("left",),
        "W": ("right",),
        "NE": ("front", "left"),
        "NW": ("front", "right"),
        "SE": ("back", "left"),
        "SW": ("back", "right"),
    },
    "S": {
        "S": ("front",),
        "N": ("back",),
        "W": ("left",),
        "E": ("right",),
        "SE": ("front", "right"),
        "SW": ("front", "left"),
        "NE": ("back", "right"),
        "NW": ("back", "left"),
    },
    "E": {
        "E": ("front",),
        "W": ("back",),
        "S": ("left",),
        "N": ("right",),
        "NE": ("front", "right"),
        "SE": ("front", "left"),
        "NW": ("back", "right"),
        "SW": ("back", "left"),
    },
    "W": {
        "W": ("front",),
        "E": ("back",),
        "N": ("left",),
        "S": ("right",),
        "NW": ("front", "left"),
        "SW": ("front", "right"),
        "NE": ("back", "left"),
        "SE": ("back", "right"),
    },
}

_COMPASS_WORDS: dict[str, str] = {
    "north-east": "NE",
    "north east": "NE",
    "northeast": "NE",
    "north-west": "NW",
    "north west": "NW",
    "northwest": "NW",
    "south-east": "SE",
    "south east": "SE",
    "southeast": "SE",
    "south-west": "SW",
    "south west": "SW",
    "southwest": "SW",
    "ne": "NE",
    "nw": "NW",
    "se": "SE",
    "sw": "SW",
    "north": "N",
    "south": "S",
    "east": "E",
    "west": "W",
}


def compass_to_plot_local(quadrant: str, facing: Direction) -> tuple[str, ...]:
    """Map a real-world compass quadrant (e.g. 'SE', 'SW', 'NE') to plot-local edges."""
    q = quadrant.upper()
    primary_facing = facing[0] if facing else "N"
    return _FACING_AXIS_MAP.get(primary_facing, _FACING_AXIS_MAP["N"]).get(q, ())


def detect_floors_from_prompt(prompt: str, fallback: int = 1) -> int:
    """Detect requested floor count (duplex/G+1/2-floors -> 2, triplex/G+2/3-floors -> 3) from prompt text."""
    low = prompt.strip().lower()
    if re.search(
        r"\b(triplex|g\s*\+\s*2|three[- ]floors?|3[- ]floors?|second floor|3rd floor|3[- ]stor(?:e)?(?:y|ies)|triple[- ]stor(?:e)?(?:y|ies))\b",
        low,
    ):
        return 3
    if re.search(
        r"\b(duplex|g\s*\+\s*1|two[- ]floors?|2[- ]floors?|first floor|2nd floor|2[- ]stor(?:e)?(?:y|ies)|double[- ]stor(?:e)?(?:y|ies))\b",
        low,
    ):
        return 2
    return max(1, min(3, int(fallback)))


def detect_clarification_questions(prompt: str) -> list[ClarificationQuestion]:
    """Detect genuinely vague/under-specified prompts and return quick inline questions."""
    low = prompt.strip().lower()
    if not low:
        return []

    questions: list[ClarificationQuestion] = []
    has_bhk = bool(re.search(r"\d\s*bhk|\d\s*bed(?:room)?s?|one bedroom|two bedroom|three bedroom|four bedroom", low))
    has_explicit_rooms = sum(
        1 for kw in ("living", "kitchen", "dining", "bedroom", "bath", "toilet") if re.search(rf"\b{kw}", low)
    ) >= 2

    if not has_bhk and not has_explicit_rooms:
        questions.append(
            ClarificationQuestion(
                key="clarify_bhk",
                question="How many bedrooms do you need?",
                options=["1BHK", "2BHK", "3BHK", "4BHK"],
                default="2BHK",
            )
        )

    mentions_bath_pref = bool(
        re.search(r"bath|toilet|washroom|ensuite|attached|wc", low)
    )
    if not has_bhk and not mentions_bath_pref and not has_explicit_rooms:
        questions.append(
            ClarificationQuestion(
                key="clarify_bath",
                question="Bathroom arrangement?",
                options=[
                    "1 attached to Master + 1 common",
                    "1 common bathroom only (no attached bath)",
                    "2 common bathrooms",
                ],
                default="1 attached to Master + 1 common",
            )
        )

    mentions_hall_or_flow = bool(re.search(r"hallway|corridor|passage|open feel|open plan|no hallway|privacy", low))
    if not has_bhk and not has_explicit_rooms and not mentions_hall_or_flow:
        questions.append(
            ClarificationQuestion(
                key="clarify_flow",
                question="Preferred layout flow?",
                options=[
                    "With hallway spine (maximum bedroom privacy)",
                    "No hallway (open central living/dining hub)",
                ],
                default="With hallway spine (maximum bedroom privacy)",
            )
        )

    mentions_dining = bool(re.search(r"dining|no dining|without dining", low))
    if not has_bhk and not has_explicit_rooms and not mentions_dining:
        questions.append(
            ClarificationQuestion(
                key="clarify_dining",
                question="Include a dedicated dining area?",
                options=["Yes, include Dining", "No dining (open living + kitchen)"],
                default="Yes, include Dining",
            )
        )

    return questions


def parse_spatial_intent(
    prompt: str,
    facing: Direction = "N",
    max_legal_buildable_sqft: float | None = None,
) -> SpatialIntent:
    """Extract Hard Constraints and Soft Preferences from plain-language text."""
    low = prompt.strip().lower()
    hard: list[ExtractedConstraint] = []
    soft: list[ExtractedConstraint] = []
    area_overrides: list[AreaRequirement] = []
    custom_adjs: list[AdjacencyRule] = []
    pos_hints: dict[str, str] = {}
    compass_hints: dict[str, str] = {}
    attached_overrides: dict[str, str] = {}
    assumptions: list[str] = []
    hid = 1
    sid = 1

    def add_hard(cat: str, rooms: list[str], val: str, phrase: str, num: float | None = None) -> None:
        nonlocal hid
        hard.append(
            ExtractedConstraint(
                id=f"H{hid}",
                kind="hard",
                category=cat,  # type: ignore[arg-type]
                target_rooms=rooms,
                value=val,
                numeric_value=num,
                source_phrase=phrase.strip(),
            )
        )
        hid += 1

    def add_soft(cat: str, rooms: list[str], val: str, phrase: str) -> None:
        nonlocal sid
        soft.append(
            ExtractedConstraint(
                id=f"S{sid}",
                kind="soft",
                category=cat,  # type: ignore[arg-type]
                target_rooms=rooms,
                value=val,
                source_phrase=phrase.strip(),
            )
        )
        sid += 1

    # 1. Total built-up area constraint (e.g. "total area 1200 sq ft", "1000 sqft built-up")
    total_target: float | None = None
    total_m = re.search(
        r"(?:total\s+(?:built[- ]?up\s+)?area|built[- ]?up(?:\s+area)?|house\s+size|carpet\s+area)"
        r"\s*(?:of|:|is|=|around|about)?\s*(\d{3,4})\s*(?:sq\.?\s*ft|sqft|sft|square\s*feet)",
        low,
    )
    if not total_m:
        total_m = re.search(r"\b(\d{3,4})\s*(?:sq\.?\s*ft|sqft|sft)\s+(?:house|home|floor\s*plan|built[- ]?up)\b", low)
    if total_m:
        total_target = float(total_m.group(1))
        add_hard("total_area", ["HOUSE"], f"{total_target:.0f} sq.ft", total_m.group(0), num=total_target)

    # Check legal buildable area conflict immediately!
    exceeds = False
    conflict_msg = ""
    if total_target is not None and max_legal_buildable_sqft is not None and total_target > max_legal_buildable_sqft + 1.0:
        exceeds = True
        conflict_msg = (
            f"Requested total area ({total_target:.0f} sq.ft) exceeds the estimated buildable area "
            f"({max_legal_buildable_sqft:.0f} sq.ft after setbacks — unverified unless source-backed). "
            f"Cannot build more than {max_legal_buildable_sqft:.0f} sq.ft on this single-floor plot under the active setback inputs."
        )

    # 2. Explicit room WxL dimensions (e.g. "master bedroom 12x14", "living room 16 x 12 ft")
    for m in re.finditer(rf"({_ROOM_PATTERN})\s*(?:of|is|=|:|-)?\s*(\d{{1,2}}(?:\.\d)?)\s*[x×]\s*(\d{{1,2}}(?:\.\d)?)\s*(?:ft|feet|')?", low):
        r_alias = _ROOM_ALIASES[m.group(1)]
        w_val, l_val = float(m.group(2)), float(m.group(3))
        if 3.0 <= w_val <= 45.0 and 3.0 <= l_val <= 45.0:
            area_val = round(w_val * l_val, 1)
            area_overrides.append(AreaRequirement(room_type_or_id=r_alias, target_area_sqft=area_val, width_ft=w_val, length_ft=l_val))
            add_hard("dimensions", [r_alias], f"{w_val:.1f}x{l_val:.1f} ft ({area_val:.0f} sq.ft)", m.group(0), num=area_val)
            std_warn = check_room_request_standard(r_alias, target_area_sqft=area_val, width_ft=w_val, length_ft=l_val)
            if std_warn:
                assumptions.append(std_warn)

    # 3. Explicit room area in sq.ft (e.g. "living room 220 sq ft", "kitchen 100 sqft")
    for m in re.finditer(rf"({_ROOM_PATTERN})\s*(?:of|is|=|:|-|around|at least)?\s*(\d{{2,3}})\s*(?:sq\.?\s*ft|sqft|sft|square\s*feet)", low):
        r_alias = _ROOM_ALIASES[m.group(1)]
        area_val = float(m.group(2))
        if 15.0 <= area_val <= 600.0 and not any(o.room_type_or_id == r_alias for o in area_overrides):
            area_overrides.append(AreaRequirement(room_type_or_id=r_alias, target_area_sqft=area_val))
            add_hard("area", [r_alias], f"{area_val:.0f} sq.ft", m.group(0), num=area_val)
            std_warn = check_room_request_standard(r_alias, target_area_sqft=area_val)
            if std_warn:
                assumptions.append(std_warn)

    # 4. Attached / ensuite overrides (e.g., "attached bath to bedroom 2", "master bedroom must have an ensuite")
    ensuite_m = re.search(rf"({_ROOM_PATTERN})\s+(?:must\s+have|with|has)\s+(?:an?\s+)?(?:attached\s+)?(?:ensuite|en-suite)", low)
    if ensuite_m:
        parent = _ROOM_ALIASES[ensuite_m.group(1)]
        if parent in {"master_bedroom", "bedroom", "bedroom_2", "bedroom_3"}:
            attached_overrides["toilet"] = parent
            add_hard("attached", [parent, "toilet"], f"ensuite attached to {parent}", ensuite_m.group(0))
    att_to_m = re.search(rf"(?:attached\s+)?(?:bath(?:room)?|toilet|wc)\s+(?:attached\s+to|for|in|inside)\s+(?:the\s+)?({_ROOM_PATTERN})", low)
    if att_to_m and not re.search(rf"\b(?:no|without|exclude)\s+(?:\w+\s+){{0,2}}{re.escape(att_to_m.group(0)[:8])}", low):
        parent = _ROOM_ALIASES[att_to_m.group(1)]
        if parent in {"master_bedroom", "bedroom", "bedroom_2", "bedroom_3"}:
            attached_overrides["toilet"] = parent
            add_hard("attached", [parent, "toilet"], f"attached to {parent}", att_to_m.group(0))

    # 5. Explicit adjacencies ("kitchen next to living", "dining adjacent to courtyard")
    adj_pat = rf"({_ROOM_PATTERN})\s+(?:next to|adjacent to|beside|attached to|connected to|opening into|near)\s+(?:the\s+)?({_ROOM_PATTERN})"
    for m in re.finditer(adj_pat, low):
        ra = _ROOM_ALIASES[m.group(1)]
        rb = _ROOM_ALIASES[m.group(2)]
        if ra != rb:
            rel = "near" if "near" in m.group(0) else "adjacent"
            custom_adjs.append(AdjacencyRule(room_a=ra, room_b=rb, relation=rel))  # type: ignore[arg-type]
            add_hard("adjacency", [ra, rb], f"{ra} {rel} {rb}", m.group(0))

    # 6. Explicit separations ("pooja separate from toilet", "toilet away from kitchen")
    sep_pat = rf"({_ROOM_PATTERN})\s+(?:separate from|away from|far from|not next to|not adjacent to)\s+(?:the\s+)?({_ROOM_PATTERN})"
    for m in re.finditer(sep_pat, low):
        ra = _ROOM_ALIASES[m.group(1)]
        rb = _ROOM_ALIASES[m.group(2)]
        if ra != rb:
            custom_adjs.append(AdjacencyRule(room_a=ra, room_b=rb, relation="separate"))
            add_hard("separation", [ra, rb], f"{ra} separate from {rb}", m.group(0))

    # 7. Compass quadrant positioning (e.g., "kitchen in SE corner", "pooja in north-east", "master bedroom in SW")
    compass_alt = "|".join(sorted((re.escape(k) for k in _COMPASS_WORDS), key=len, reverse=True))
    for m in re.finditer(rf"({_ROOM_PATTERN})\s+(?:in|at|on|towards?)\s+(?:the\s+)?({compass_alt})(?:\s+(?:corner|side|zone|quadrant|end|edge))?\b", low):
        r_alias = _ROOM_ALIASES[m.group(1)]
        quad = _COMPASS_WORDS[m.group(2)]
        local_axes = compass_to_plot_local(quad, facing)
        compass_hints[r_alias] = quad
        # Choose horizontal left/right axis for wing placement if present, else front/back
        chosen_axis = next((a for a in local_axes if a in {"left", "right"}), local_axes[0] if local_axes else "center")
        pos_hints[r_alias] = chosen_axis  # type: ignore[assignment]
        add_hard(
            "position",
            [r_alias],
            f"{quad} corner -> plot-local {'/'.join(local_axes)} ({facing}-facing)",
            m.group(0),
        )

    # 8. Direct plot-local positional hints ("kitchen on the left", "master bedroom at the back")
    for m in re.finditer(rf"({_ROOM_PATTERN})\s+(?:on|at|in|to)\s+(?:the\s+)?(left|right|front|back|rear|center)\b", low):
        r_alias = _ROOM_ALIASES[m.group(1)]
        if r_alias in pos_hints:
            continue
        side = "back" if m.group(2) == "rear" else m.group(2)
        pos_hints[r_alias] = side  # type: ignore[assignment]
        add_hard("position", [r_alias], f"plot-local {side}", m.group(0))

    # 9. Soft Constraints / Preferences
    style_tags: list[str] = []
    style_map = {
        "cozy": ("cozy", "cosy"),
        "compact": ("compact", "small footprint", "minimal"),
        "spacious": ("spacious", "generous", "large rooms", "grand", "airy"),
        "modern": ("modern", "contemporary"),
        "traditional": ("traditional", "classic", "indian style"),
    }
    for tag, terms in style_map.items():
        for t in terms:
            if re.search(rf"\b{re.escape(t)}\b", low):
                style_tags.append(tag)
                add_soft("style", ["HOUSE"], f"style={tag}", t)
                break

    daylight_level: str = "normal"
    for phrase in ("lots of natural light", "natural light", "cross ventilation", "well ventilated", "good ventilation", "bright", "sunny", "airy"):
        if phrase in low:
            daylight_level = "high"
            add_soft("daylight", ["ALL_HABITABLE"], "enlarge & maximize exterior windows", phrase)
            break

    flow_pref: str = "balanced"
    for phrase in ("open feel", "open concept", "open plan", "good flow", "seamless flow", "spacious flow"):
        if phrase in low:
            flow_pref = "open"
            add_soft("flow", ["living", "dining", "kitchen"], "widen open archways between public hubs", phrase)
            break
    for phrase in ("high privacy", "more privacy", "private bedrooms", "quiet bedrooms", "maximum privacy"):
        if phrase in low:
            flow_pref = "private"
            add_soft("privacy", ["master_bedroom", "bedroom"], "buffer bedrooms via Spine Hallway / lateral wings", phrase)
            break

    vastu_priority = False
    for phrase in ("vastu compliant", "vaastu", "vastu", "morning sun"):
        if phrase in low:
            vastu_priority = True
            add_soft("vastu", ["kitchen", "master_bedroom", "pooja"], f"apply Vastu quadrant zoning ({facing}-facing)", phrase)
            break

    # Apply classic Vastu quadrant preferences automatically when requested & not overridden
    if vastu_priority:
        for r_key, quad in (("kitchen", "SE"), ("master_bedroom", "SW"), ("pooja", "NE")):
            if r_key not in compass_hints:
                axes = compass_to_plot_local(quad, facing)
                compass_hints[r_key] = quad
                chosen = next((a for a in axes if a in {"left", "right"}), axes[0] if axes else "center")
                pos_hints.setdefault(r_key, chosen)  # type: ignore[arg-type]

    clarifications = detect_clarification_questions(prompt)

    return SpatialIntent(
        style_tags=style_tags,
        daylight_level=daylight_level,  # type: ignore[arg-type]
        flow_preference=flow_pref,  # type: ignore[arg-type]
        vastu_priority=vastu_priority,
        total_built_up_target_sqft=total_target,
        total_area_exceeds_buildable=exceeds,
        max_legal_buildable_sqft=max_legal_buildable_sqft,
        area_conflict_message=conflict_msg,
        area_overrides=area_overrides,
        position_hints=pos_hints,  # type: ignore[arg-type]
        compass_hints=compass_hints,
        custom_adjacencies=custom_adjs,
        attached_overrides=attached_overrides,
        hard_constraints=hard,
        soft_constraints=soft,
        assumptions=assumptions,
        needs_clarification=len(clarifications) > 0,
        clarification_questions=clarifications,
    )
