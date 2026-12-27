"""Agent 1: Requirement Analyst — strict room-list lock + realistic areas + connection graph."""

from __future__ import annotations

import re

from archagent.agents.intent_parser import detect_floors_from_prompt, parse_spatial_intent
from archagent.llm import create_chat_llm, invoke_structured_with_retry
from archagent.rag.rules_engine import compute_buildable_bounds, compute_setbacks
from archagent.schemas import (
    AdjacencyRule,
    ArchAgentState,
    ArchitecturalBrief,
    ConnectionEdge,
    ExtractedConstraint,
    RoomSpec,
    RoomType,
    SpatialIntent,
    UIParameters,
    ZoneBand,
)
from archagent.standards import COMMON_TOILET_TOKENS, ROOM_AREA_SPECS

_SYSTEM_PROMPT = """You are Agent 1 (Requirement Analyst) for ArchAgent, a professional Indian residential architect.
Extract a strict single-floor ArchitecturalBrief JSON from the homeowner's prompt.
CRITICAL RULES:
1. STRICT ROOM LOCK: Include ONLY the rooms requested by the homeowner. Do NOT invent bonus rooms (do NOT add foyer, balcony, study, pooja, courtyard, parking, or utility unless explicitly written in the prompt).
2. Keep floor=0 for every room (single-floor MVP).
3. If the user only says "2BHK" or "3BHK" without listing individual rooms, include Living, Dining, Kitchen, the requested Bedrooms (master_bedroom + bedroom_2..N), Master Toilet (attached to master_bedroom), and Common Toilet.
4. If the user gives an explicit list (e.g., "only living, kitchen, 2 bedrooms, 1 bath"), include ONLY those exact rooms.
5. Keep realistic human-scale Indian target areas in sq.ft (Living ALWAYS >= largest Bedroom!). Example targets: Living 200-260, Master Bedroom 155-185, Bedroom 120-145, Dining 100-130, Kitchen 80-110, Toilet 35-48 (never >55).
6. Output a clean `connections` list planning circulation BEFORE drawing walls:
   - Main entry into Living (or Foyer if requested)
   - Living -> Dining (open_arch), Dining -> Kitchen (open_arch)
   - Bedrooms and Common Toilet connect to a circulation hallway/lobby (1 entry door each — NEVER connect bedroom to bedroom or kitchen to bedroom).
7. Use short snake_case room IDs (living, dining, kitchen, master_bedroom, master_toilet, bedroom_2, common_toilet)."""

# Canonical human-scale Indian residential area specs imported from archagent.standards

_OPTIONAL_FEATURE_KEYWORDS: dict[str, tuple[str, ...]] = {
    "courtyard": ("courtyard", "open to sky", "ots", "lightwell", "central court"),
    "open_kitchen": ("open kitchen", "open-plan kitchen", "open plan kitchen"),
    "pooja": ("pooja", "puja", "prayer", "temple", "mandir"),
    "parking": ("parking", "car port", "carport", "portico", "garage", "car park"),
    "utility": ("utility", "wash area", "laundry", "washing area"),
    "study": ("study", "home office", "office", "workspace"),
    "balcony": ("sit-out", "sitout", "verandah", "veranda", "balcony", "porch"),
    "foyer": ("foyer", "entrance lobby", "vestibule"),
}

_OPTIONAL_ROOM_TYPES: set[RoomType] = {
    "courtyard",
    "pooja",
    "parking",
    "utility",
    "study",
    "balcony",
    "foyer",
}


def _detect_bhk(prompt: str, fallback: int | None = None) -> int | None:
    low = prompt.lower()
    m = re.search(r"(\d)\s*bhk", low)
    if m:
        return max(1, min(5, int(m.group(1))))
    m2 = re.search(r"(\d)\s*(?:bed\s*rooms?|bedrooms?|beds?)", low)
    if m2:
        return max(1, min(5, int(m2.group(1))))
    if "one bedroom" in low or "1 bedroom" in low:
        return 1
    if "two bedroom" in low:
        return 2
    if "three bedroom" in low:
        return 3
    if "four bedroom" in low:
        return 4
    return fallback


def _detect_explicit_toilet_count(prompt: str) -> int | None:
    low = prompt.lower()
    m = re.search(r"(\d)\s*(?:bath\s*rooms?|bathrooms?|baths?|toilets?|wash\s*rooms?|wc)", low)
    if m:
        return max(0, min(5, int(m.group(1))))
    return None


def _parse_exclusions(prompt: str) -> dict[str, bool]:
    """Detect explicit negative exclusions like 'no hallway' or 'no bathroom in master bedroom'."""
    low = prompt.lower()
    neg = r"(?:no|without|exclude|remove|skip|don'?t\s+(?:want|add|include)|do\s+not\s+(?:want|add|include))"
    return {
        "no_hallway": bool(re.search(rf"\b{neg}\s+(?:\w+\s+){{0,2}}(?:hallway|corridor|passage|lobby)\b", low)),
        "no_attached_bath": bool(
            re.search(rf"\b{neg}\s+(?:\w+\s+){{0,2}}(?:attached\s+)?(?:bath(?:room)?|toilet|washroom|wc)\s+(?:in|for|inside|attached\s+to)\s+(?:the\s+)?master", low)
            or re.search(rf"\b{neg}\s+(?:attached\s+)(?:bath(?:room)?|toilet|washroom|wc)\b", low)
            or re.search(rf"\b{neg}\s+master\s+(?:bath(?:room)?|toilet|wc)\b", low)
        ),
        "no_dining": bool(re.search(rf"\b{neg}\s+(?:a\s+|any\s+)?dining\b", low)),
        "no_kitchen": bool(re.search(rf"\b{neg}\s+(?:a\s+|any\s+)?kitchen\b", low)),
        "no_pooja": bool(re.search(rf"\b{neg}\s+(?:a\s+|any\s+)?(?:pooja|puja|prayer)\b", low)),
        "no_courtyard": bool(re.search(rf"\b{neg}\s+(?:a\s+|any\s+)?(?:courtyard|ots)\b", low)),
        "no_utility": bool(re.search(rf"\b{neg}\s+(?:a\s+|any\s+)?(?:utility|laundry|wash\s+area)\b", low)),
        "no_parking": bool(re.search(rf"\b{neg}\s+(?:a\s+|any\s+)?(?:parking|garage|carport|portico)\b", low)),
        "no_study": bool(re.search(rf"\b{neg}\s+(?:a\s+|any\s+)?(?:study|office)\b", low)),
        "no_balcony": bool(re.search(rf"\b{neg}\s+(?:a\s+|any\s+)?(?:balcony|verandah|veranda|sit-?out)\b", low)),
        "no_foyer": bool(re.search(rf"\b{neg}\s+(?:a\s+|any\s+)?(?:foyer|vestibule)\b", low)),
    }


def _detect_features(prompt: str) -> list[str]:
    low = prompt.lower()
    exclusions = _parse_exclusions(prompt)
    found: list[str] = []
    for feat, terms in _OPTIONAL_FEATURE_KEYWORDS.items():
        if exclusions.get(f"no_{feat}", False):
            continue
        if any(re.search(rf"\b{re.escape(t)}\b", low) for t in terms):
            found.append(feat)
    return found


def _is_explicit_room_list(prompt: str) -> bool:
    """Detect when the user explicitly lists exact rooms rather than only saying '2BHK'."""
    low = prompt.lower()
    if re.search(r"\b(only|just|strictly|exact(?:ly)?)\b", low):
        return True
    # Also treat prompts mentioning "no dining" / "without dining" or listing >=3 explicit room nouns without NBHK
    has_bhk = bool(re.search(r"\d\s*bhk", low))
    mentions = sum(
        1
        for kw in ("living", "hall", "dining", "kitchen", "bedroom", "bath", "toilet")
        if re.search(rf"\b{kw}", low)
    )
    return (not has_bhk) and mentions >= 3


def _mentions_dining(prompt: str) -> bool:
    low = prompt.lower()
    if re.search(r"\b(no|without)\s+dining\b", low):
        return False
    return bool(re.search(r"\bdining\b", low))


def _mentions_kitchen(prompt: str) -> bool:
    low = prompt.lower()
    if re.search(r"\b(no|without)\s+kitchen\b", low):
        return False
    return bool(re.search(r"\bkitchen\b", low))


def _apply_human_scale_caps(room: RoomSpec) -> RoomSpec:
    """Clamp target area & assign max_area_sqft matching realistic residential proportions."""
    default_target, max_cap, min_w = ROOM_AREA_SPECS.get(room.room_type, (100.0, 180.0, 6.0))
    target = room.target_area_sqft
    # Fix wildly distorted LLM guesses
    if target < default_target * 0.65 or target > max_cap * 1.15:
        target = default_target
    if room.room_type in {"toilet", "bathroom", "pooja", "utility", "foyer"}:
        target = min(target, max_cap * 0.9)
    return room.model_copy(
        update={
            "target_area_sqft": round(target, 1),
            "max_area_sqft": room.max_area_sqft or max_cap,
            "min_width_ft": max(room.min_width_ft, min_w * 0.9),
        }
    )


def build_canonical_connections(rooms: list[RoomSpec]) -> list[ConnectionEdge]:
    """Build a clean, architect-grade single-entry circulation graph for the rooms."""
    by_type: dict[RoomType, list[RoomSpec]] = {}
    for r in rooms:
        by_type.setdefault(r.room_type, []).append(r)

    edges: list[ConnectionEdge] = []
    seen: set[tuple[str, str]] = set()

    def add(a: str, b: str, ctype: str = "door") -> None:
        if a == b:
            return
        pair = (min(a, b), max(a, b))
        if pair in seen:
            return
        seen.add(pair)
        edges.append(ConnectionEdge(from_room=a, to_room=b, connection_type=ctype))  # type: ignore[arg-type]

    foyer = by_type.get("foyer", [None])[0]
    living = by_type.get("living", [None])[0]
    dining = by_type.get("dining", [None])[0]
    kitchen = by_type.get("kitchen", [None])[0]
    utility = by_type.get("utility", [None])[0]
    pooja = by_type.get("pooja", [None])[0]
    study = by_type.get("study", [None])[0]
    courtyard = by_type.get("courtyard", [None])[0]
    parking = by_type.get("parking", [None])[0]
    balcony = by_type.get("balcony", [None])[0]
    hall = by_type.get("corridor", [None])[0]

    # Entry node
    entry = foyer or living or dining or (rooms[0] if rooms else None)
    if entry:
        edges.append(ConnectionEdge(from_room="EXTERIOR", to_room=entry.id, connection_type="main_entry"))
    if foyer and living:
        add(foyer.id, living.id, "open_arch")

    # Public & semi-private hub (open arches, never clunky swing doors!)
    if living and dining:
        add(living.id, dining.id, "open_arch")
    if dining and kitchen:
        add(dining.id, kitchen.id, "open_arch")
    elif living and kitchen:
        add(living.id, kitchen.id, "open_arch")

    # Optional service/feature links (strictly single-entry)
    if kitchen and utility:
        add(kitchen.id, utility.id, "door")
    if pooja and (living or dining):
        add((living or dining).id, pooja.id, "door")  # type: ignore[union-attr]
    if courtyard and (dining or living):
        add((dining or living).id, courtyard.id, "open_arch")  # type: ignore[union-attr]
    if balcony and living:
        add(living.id, balcony.id, "door")
    if parking and (foyer or living):
        add(parking.id, (foyer or living).id, "door")  # type: ignore[union-attr]

    # Private circulation hub — prefer dedicated hallway spine when present
    private_hub = hall or dining or living
    if hall and (dining or living):
        add((dining or living).id, hall.id, "open_arch")  # type: ignore[union-attr]

    if study and private_hub:
        add(private_hub.id, study.id, "door")

    # Every bedroom gets EXACTLY 1 entry door from private_hub (+ max 1 attached toilet)
    all_beds = by_type.get("master_bedroom", []) + by_type.get("bedroom", [])
    attached_ids: set[str] = set()
    for t in by_type.get("toilet", []) + by_type.get("bathroom", []):
        if t.is_attached_to and any(b.id == t.is_attached_to for b in all_beds):
            add(t.is_attached_to, t.id, "attached_door")
            attached_ids.add(t.id)

    for b in all_beds:
        if private_hub:
            add(private_hub.id, b.id, "door")

    # Common (unattached) toilets connect ONLY to private_hub (1 door total!)
    for t in by_type.get("toilet", []) + by_type.get("bathroom", []):
        if t.id not in attached_ids and private_hub:
            add(private_hub.id, t.id, "door")

    return edges


def build_default_rooms(
    bhk: int,
    features: list[str],
    include_dining: bool = True,
    include_kitchen: bool = True,
    toilet_count: int | None = None,
    allow_attached_bath: bool = True,
) -> tuple[list[RoomSpec], list[AdjacencyRule]]:
    """Build a balanced, human-scale Indian single-floor room program ONLY with requested features."""
    rooms: list[RoomSpec] = []
    adjacencies: list[AdjacencyRule] = []

    if "parking" in features:
        rooms.append(
            RoomSpec(
                id="parking",
                name="Car Parking",
                room_type="parking",
                preferred_zone="front_right",
                target_area_sqft=140.0,
                max_area_sqft=185.0,
                min_width_ft=9.0,
                priority=2,
            )
        )
    if "foyer" in features:
        rooms.append(
            RoomSpec(
                id="foyer",
                name="Foyer",
                room_type="foyer",
                preferred_zone="front_center",
                target_area_sqft=42.0,
                max_area_sqft=68.0,
                min_width_ft=4.5,
                priority=3,
            )
        )

    # Living room is intentionally sized larger than the master bedroom!
    rooms.append(
        RoomSpec(
            id="living",
            name="Living Room",
            room_type="living",
            preferred_zone="front_center",
            target_area_sqft=215.0,
            max_area_sqft=340.0,
            min_width_ft=11.0,
            priority=1,
        )
    )
    if "pooja" in features:
        rooms.append(
            RoomSpec(
                id="pooja",
                name="Pooja Room",
                room_type="pooja",
                preferred_zone="front_right",
                target_area_sqft=24.0,
                max_area_sqft=36.0,
                min_width_ft=3.75,
                priority=3,
            )
        )
    if "balcony" in features:
        rooms.append(
            RoomSpec(
                id="balcony",
                name="Sit-Out / Balcony",
                room_type="balcony",
                preferred_zone="front_left",
                target_area_sqft=52.0,
                max_area_sqft=90.0,
                min_width_ft=4.5,
                priority=3,
            )
        )

    if "study" in features:
        rooms.append(
            RoomSpec(
                id="study",
                name="Study",
                room_type="study",
                preferred_zone="mid_left",
                target_area_sqft=90.0,
                max_area_sqft=140.0,
                min_width_ft=8.0,
                priority=3,
            )
        )
    if "courtyard" in features:
        rooms.append(
            RoomSpec(
                id="courtyard",
                name="Open Courtyard",
                room_type="courtyard",
                preferred_zone="mid_center",
                target_area_sqft=72.0,
                max_area_sqft=130.0,
                min_width_ft=6.0,
                priority=2,
            )
        )

    if include_dining:
        rooms.append(
            RoomSpec(
                id="dining",
                name="Dining Area",
                room_type="dining",
                preferred_zone="mid_center",
                target_area_sqft=115.0,
                max_area_sqft=175.0,
                min_width_ft=8.5,
                priority=1,
            )
        )
    if include_kitchen:
        rooms.append(
            RoomSpec(
                id="kitchen",
                name="Open Kitchen" if "open_kitchen" in features else "Kitchen",
                room_type="kitchen",
                preferred_zone="mid_left",
                target_area_sqft=92.0,
                max_area_sqft=140.0,
                min_width_ft=7.0,
                priority=1,
            )
        )
    if "utility" in features and include_kitchen:
        rooms.append(
            RoomSpec(
                id="utility",
                name="Utility",
                room_type="utility",
                preferred_zone="mid_left",
                target_area_sqft=32.0,
                max_area_sqft=52.0,
                min_width_ft=4.0,
                priority=3,
            )
        )

    if bhk >= 1:
        rooms.append(
            RoomSpec(
                id="master_bedroom",
                name="Master Bedroom",
                room_type="master_bedroom",
                preferred_zone="back_right",
                target_area_sqft=165.0,
                max_area_sqft=225.0,
                min_width_ft=10.5,
                priority=1,
            )
        )
    bed_zones: list[ZoneBand] = ["back_left", "back_center", "back_right", "back_left"]
    for idx in range(2, bhk + 1):
        rooms.append(
            RoomSpec(
                id=f"bedroom_{idx}",
                name=f"Bedroom {idx}",
                room_type="bedroom",
                preferred_zone=bed_zones[(idx - 2) % len(bed_zones)],
                target_area_sqft=132.0,
                max_area_sqft=180.0,
                min_width_ft=9.5,
                priority=1,
            )
        )

    # Toilets: smart default is 1 attached + 1 common for 2BHK+ (unless attached bath excluded!)
    if not allow_attached_bath:
        desired_toilets = toilet_count if toilet_count is not None else 1
    else:
        desired_toilets = toilet_count if toilet_count is not None else (2 if bhk >= 2 else 1)
    if desired_toilets >= 2 and bhk >= 1 and allow_attached_bath:
        rooms.append(
            RoomSpec(
                id="master_toilet",
                name="Master Toilet",
                room_type="toilet",
                preferred_zone="back_right",
                target_area_sqft=38.0,
                max_area_sqft=56.0,
                min_width_ft=4.25,
                priority=1,
                is_attached_to="master_bedroom",
            )
        )
        rooms.append(
            RoomSpec(
                id="common_toilet",
                name="Common Toilet",
                room_type="toilet",
                preferred_zone="back_left",
                target_area_sqft=36.0,
                max_area_sqft=54.0,
                min_width_ft=4.25,
                priority=1,
            )
        )
        for extra in range(3, desired_toilets + 1):
            attach_id = f"bedroom_{extra - 1}" if extra - 1 <= bhk and extra - 1 >= 2 else None
            rooms.append(
                RoomSpec(
                    id=f"toilet_{extra}",
                    name=f"Attached Bath {extra}" if attach_id else f"Toilet {extra}",
                    room_type="toilet",
                    preferred_zone="back_center",
                    target_area_sqft=36.0,
                    max_area_sqft=54.0,
                    min_width_ft=4.25,
                    priority=2,
                    is_attached_to=attach_id,
                )
            )
    elif desired_toilets >= 1:
        for t_idx in range(desired_toilets):
            rooms.append(
                RoomSpec(
                    id="common_toilet" if t_idx == 0 else f"common_toilet_{t_idx + 1}",
                    name="Common Toilet" if desired_toilets == 1 else f"Common Toilet {t_idx + 1}",
                    room_type="toilet",
                    preferred_zone="back_left",
                    target_area_sqft=38.0,
                    max_area_sqft=56.0,
                    min_width_ft=4.25,
                    priority=1,
                )
            )

    # Core adjacencies matching only present rooms
    ids = {r.id for r in rooms}
    if "living" in ids and "dining" in ids:
        adjacencies.append(AdjacencyRule(room_a="living", room_b="dining", relation="adjacent"))
    if "dining" in ids and "kitchen" in ids:
        adjacencies.append(AdjacencyRule(room_a="dining", room_b="kitchen", relation="adjacent"))
    elif "living" in ids and "kitchen" in ids:
        adjacencies.append(AdjacencyRule(room_a="living", room_b="kitchen", relation="adjacent"))
    if "master_bedroom" in ids and "master_toilet" in ids:
        adjacencies.append(AdjacencyRule(room_a="master_bedroom", room_b="master_toilet", relation="attached"))
    if "kitchen" in ids and "utility" in ids:
        adjacencies.append(AdjacencyRule(room_a="kitchen", room_b="utility", relation="adjacent"))
    if "courtyard" in ids and "dining" in ids:
        adjacencies.append(AdjacencyRule(room_a="dining", room_b="courtyard", relation="near"))
    if "pooja" in ids and "living" in ids:
        adjacencies.append(AdjacencyRule(room_a="living", room_b="pooja", relation="near"))

    return rooms, adjacencies


def _compute_prompt_variant(raw_prompt: str, ui_variant: int) -> int:
    """Pick a deterministic varied layout topology from prompt text + user's chosen variant offset."""
    if ui_variant != 0:
        return ui_variant % 4
    seed = sum(ord(ch) * (i + 1) for i, ch in enumerate(raw_prompt.strip().lower()))
    return seed % 4


def _filter_and_lock_rooms(
    brief: ArchitecturalBrief | None,
    raw_prompt: str,
    ui: UIParameters,
) -> ArchitecturalBrief:
    """Enforce strict room-list lock + explicit negative exclusions so unwanted rooms never appear."""
    exclusions = _parse_exclusions(raw_prompt)
    allow_hallway = not exclusions["no_hallway"]
    allow_attached_bath = not exclusions["no_attached_bath"]
    excluded_labels = [k for k, v in exclusions.items() if v]
    variant = _compute_prompt_variant(raw_prompt, ui.layout_variant)

    max_legal_sqft = compute_buildable_bounds(
        ui.plot_width_ft,
        ui.plot_length_ft,
        compute_setbacks(ui.plot_width_ft, ui.plot_length_ft),
    ).area_sqft
    intent = parse_spatial_intent(raw_prompt, facing=ui.facing, max_legal_buildable_sqft=max_legal_sqft)

    prompt_bhk = _detect_bhk(raw_prompt, fallback=None)
    prompt_toilets = _detect_explicit_toilet_count(raw_prompt)
    prompt_feats = _detect_features(raw_prompt)
    explicit_mode = _is_explicit_room_list(raw_prompt)
    strict = ui.strict_room_lock

    # Append explicit exclusion & room-count hard constraints to SpatialIntent audit list
    next_hid = len(intent.hard_constraints) + 1
    for excl in excluded_labels:
        intent.hard_constraints.append(
            ExtractedConstraint(
                id=f"H{next_hid}",
                kind="hard",
                category="exclusion",
                target_rooms=[excl.replace("no_", "")],
                value=excl,
                source_phrase=excl.replace("_", " "),
            )
        )
        next_hid += 1
    if prompt_bhk is not None:
        intent.hard_constraints.append(
            ExtractedConstraint(
                id=f"H{next_hid}",
                kind="hard",
                category="room_count",
                target_rooms=["bedroom"],
                value=f"{prompt_bhk} bedroom(s)",
                numeric_value=float(prompt_bhk),
                source_phrase=f"{prompt_bhk}BHK",
            )
        )
        next_hid += 1
    if prompt_toilets is not None:
        intent.hard_constraints.append(
            ExtractedConstraint(
                id=f"H{next_hid}",
                kind="hard",
                category="room_count",
                target_rooms=["toilet"],
                value=f"{prompt_toilets} bathroom(s)",
                numeric_value=float(prompt_toilets),
                source_phrase=f"{prompt_toilets} bathroom(s)",
            )
        )

    effective_bhk = prompt_bhk if prompt_bhk is not None else (brief.bedrooms_count if brief else 2)
    raw_allowed = set(prompt_feats) if strict else set(prompt_feats) | set(brief.special_features if brief else [])
    allowed_feats = {f for f in raw_allowed if not exclusions.get(f"no_{f}", False)}

    # Decide whether dining/kitchen belong
    include_dining = not exclusions["no_dining"]
    if explicit_mode and not _mentions_dining(raw_prompt):
        include_dining = False
        intent.assumptions.append("Explicit room list without 'dining' — omitted Dining Area.")

    include_kitchen = not exclusions["no_kitchen"]
    if explicit_mode and not _mentions_kitchen(raw_prompt):
        include_kitchen = False
    if prompt_toilets is None and allow_attached_bath and effective_bhk >= 2:
        intent.assumptions.append(f"Assumed 1 attached bath + 1 common bath for {effective_bhk}BHK.")
    elif prompt_toilets is None and not allow_attached_bath:
        intent.assumptions.append("Attached bath excluded — included 1 shared Common Toilet.")

    def _apply_intent_overrides(room_list: list[RoomSpec], adj_list: list[AdjacencyRule], sp_intent: SpatialIntent) -> tuple[list[RoomSpec], list[AdjacencyRule]]:
        updated = list(room_list)
        # Area/dimension hard constraints
        for ov in sp_intent.area_overrides:
            for i, rm in enumerate(updated):
                if rm.id == ov.room_type_or_id or rm.room_type == ov.room_type_or_id:
                    target_a = ov.target_area_sqft or rm.target_area_sqft
                    new_min_w = min(ov.width_ft, ov.length_ft) if (ov.width_ft and ov.length_ft) else rm.min_width_ft
                    updated[i] = rm.model_copy(
                        update={
                            "target_area_sqft": target_a,
                            "max_area_sqft": max(rm.max_area_sqft or target_a, target_a * 1.25),
                            "min_width_ft": max(3.5, min(new_min_w, rm.min_width_ft + 2.0)),
                        }
                    )
                    break
        # Attached/ensuite overrides
        if allow_attached_bath and sp_intent.attached_overrides:
            parent_ref = sp_intent.attached_overrides.get("toilet")
            if parent_ref:
                parent_room = next((r for r in updated if r.id == parent_ref or r.room_type == parent_ref), None)
                if parent_room:
                    for i, rm in enumerate(updated):
                        if rm.room_type in {"toilet", "bathroom"}:
                            updated[i] = rm.model_copy(update={"is_attached_to": parent_room.id})
                            break
        # Custom adjacencies & separations mapped to concrete room IDs
        merged_adj = list(adj_list)
        existing_pairs = {(min(a.room_a, a.room_b), max(a.room_a, a.room_b)) for a in merged_adj}
        for ca in sp_intent.custom_adjacencies:
            ra = next((r.id for r in updated if r.id == ca.room_a or r.room_type == ca.room_a), None)
            rb = next((r.id for r in updated if r.id == ca.room_b or r.room_type == ca.room_b), None)
            if ra and rb and ra != rb:
                pair = (min(ra, rb), max(ra, rb))
                if pair in existing_pairs:
                    merged_adj = [
                        AdjacencyRule(room_a=ra, room_b=rb, relation=ca.relation)
                        if (min(x.room_a, x.room_b), max(x.room_a, x.room_b)) == pair
                        else x
                        for x in merged_adj
                    ]
                else:
                    merged_adj.append(AdjacencyRule(room_a=ra, room_b=rb, relation=ca.relation))
                    existing_pairs.add(pair)
        return updated, merged_adj

    if brief is None or not brief.rooms:
        rooms, adjacencies = build_default_rooms(
            bhk=effective_bhk,
            features=sorted(allowed_feats),
            include_dining=include_dining,
            include_kitchen=include_kitchen,
            toilet_count=prompt_toilets,
            allow_attached_bath=allow_attached_bath,
        )
        rooms, adjacencies = _apply_intent_overrides(rooms, adjacencies, intent)
        return ArchitecturalBrief(
            summary=f"{effective_bhk}BHK single-floor {ui.facing}-facing residence on {ui.plot_width_ft:.0f}x{ui.plot_length_ft:.0f} ft plot",
            plot_width_ft=ui.plot_width_ft,
            plot_length_ft=ui.plot_length_ft,
            facing=ui.facing,
            floors=detect_floors_from_prompt(raw_prompt, fallback=ui.floors),
            finish_tier=ui.finish_tier,
            budget_inr=ui.budget_inr,
            bedrooms_count=effective_bhk,
            special_features=sorted(allowed_feats),
            strict_room_lock=strict,
            explicit_room_list_mode=explicit_mode,
            allow_hallway=allow_hallway,
            allow_attached_bath=allow_attached_bath,
            excluded_features=excluded_labels,
            layout_variant=variant,
            intent=intent,
            rooms=rooms,
            adjacencies=adjacencies,
            connections=build_canonical_connections(rooms),
        )

    # Filter LLM rooms strictly against the homeowner's request & explicit exclusions
    singleton_types = {"living", "dining", "kitchen", "master_bedroom", "pooja", "utility", "courtyard", "parking", "foyer", "study", "balcony"}
    seen_ids: set[str] = set()
    seen_singletons: set[str] = set()
    clean_rooms: list[RoomSpec] = []

    for idx, r in enumerate(brief.rooms):
        if r.room_type == "corridor":
            continue
        # Explicit negative exclusions ALWAYS win (even if strict lock is off)
        if exclusions.get(f"no_{r.room_type}", False):
            continue
        # Drop attached/master toilet when user says "no bathroom in master bedroom"
        if not allow_attached_bath and r.room_type in {"toilet", "bathroom"}:
            if r.is_attached_to or "master" in r.id.lower() or "master" in r.name.lower() or "attached" in r.name.lower():
                continue
        if strict and r.room_type in _OPTIONAL_ROOM_TYPES and r.room_type not in allowed_feats:
            continue
        if r.room_type == "dining" and not include_dining:
            continue
        if r.room_type == "kitchen" and not include_kitchen:
            continue
        if r.room_type in singleton_types:
            if r.room_type in seen_singletons:
                continue
            seen_singletons.add(r.room_type)

        rid = re.sub(r"[^a-z0-9_]", "_", r.id.strip().lower()).strip("_") or f"{r.room_type}_{idx + 1}"
        base_rid = rid
        n = 2
        while rid in seen_ids:
            rid = f"{base_rid}_{n}"
            n += 1
        seen_ids.add(rid)

        if r.room_type == "kitchen" and "open_kitchen" in allowed_feats and "open" not in r.name.lower():
            r = r.model_copy(update={"name": "Open Kitchen"})

        r = _apply_human_scale_caps(
            r.model_copy(
                update={
                    "id": rid,
                    "floor": 0,
                    "is_circulation": False,
                    "is_requested": True,
                    "is_attached_to": None if not allow_attached_bath else r.is_attached_to,
                }
            )
        )
        clean_rooms.append(r)

    # Cap bedrooms & toilets when prompt specifies exact counts
    if strict and prompt_bhk is not None:
        beds = [r for r in clean_rooms if r.room_type in {"master_bedroom", "bedroom"}]
        if len(beds) > prompt_bhk:
            keep_ids = {b.id for b in sorted(beds, key=lambda x: 0 if x.room_type == "master_bedroom" else 1)[:prompt_bhk]}
            clean_rooms = [r for r in clean_rooms if r.room_type not in {"master_bedroom", "bedroom"} or r.id in keep_ids]

    if strict and prompt_toilets is not None:
        toilets = [r for r in clean_rooms if r.room_type in {"toilet", "bathroom"}]
        if len(toilets) > prompt_toilets:
            keep_t = {t.id for t in toilets[:prompt_toilets]}
            clean_rooms = [r for r in clean_rooms if r.room_type not in {"toilet", "bathroom"} or r.id in keep_t]

    # Ensure missing requested essentials exist
    seen_ids = {r.id for r in clean_rooms}
    types_present = {r.room_type for r in clean_rooms}
    default_rooms, default_adjs = build_default_rooms(
        bhk=effective_bhk,
        features=sorted(allowed_feats),
        include_dining=include_dining,
        include_kitchen=include_kitchen,
        toilet_count=prompt_toilets,
        allow_attached_bath=allow_attached_bath,
    )
    default_by_type = {r.room_type: r for r in default_rooms}

    for essential in ("living", "dining", "kitchen"):
        if essential == "dining" and not include_dining:
            continue
        if essential == "kitchen" and not include_kitchen:
            continue
        if essential not in types_present and essential in default_by_type:
            cand = default_by_type[essential]
            if cand.id not in seen_ids:
                clean_rooms.append(cand)
                seen_ids.add(cand.id)
                types_present.add(essential)

    bed_count = sum(1 for r in clean_rooms if r.room_type in {"master_bedroom", "bedroom"})
    if bed_count < effective_bhk:
        for d_room in default_rooms:
            if d_room.room_type in {"master_bedroom", "bedroom"} and bed_count < effective_bhk:
                if d_room.id not in seen_ids:
                    clean_rooms.append(d_room)
                    seen_ids.add(d_room.id)
                    bed_count += 1

    # Ensure requested features exist
    for feat in sorted(allowed_feats):
        ftype = "kitchen" if feat == "open_kitchen" else feat
        if ftype in _OPTIONAL_ROOM_TYPES and ftype not in types_present and ftype in default_by_type:
            cand = default_by_type[ftype]
            if cand.id not in seen_ids:
                clean_rooms.append(cand)
                seen_ids.add(cand.id)
                types_present.add(ftype)

    # Toilets: add defaults respecting allow_attached_bath
    t_count = sum(1 for r in clean_rooms if r.room_type in {"toilet", "bathroom"})
    default_t = 1 if not allow_attached_bath else (2 if bed_count >= 2 else 1)
    target_t = prompt_toilets if prompt_toilets is not None else default_t
    if t_count < target_t:
        for d_room in default_rooms:
            if d_room.room_type in {"toilet", "bathroom"} and t_count < target_t:
                if d_room.id not in seen_ids:
                    attach_to = d_room.is_attached_to if (allow_attached_bath and d_room.is_attached_to in seen_ids) else None
                    clean_rooms.append(d_room.model_copy(update={"is_attached_to": attach_to}))
                    seen_ids.add(d_room.id)
                    t_count += 1

    # Ensure Living Room target area >= largest Bedroom area
    max_bed_target = max(
        (r.target_area_sqft for r in clean_rooms if r.room_type in {"master_bedroom", "bedroom"}),
        default=165.0,
    )
    clean_rooms = [
        r.model_copy(update={"target_area_sqft": max(r.target_area_sqft, round(min(320.0, max_bed_target * 1.18), 1))})
        if r.room_type == "living"
        else r
        for r in clean_rooms
    ]

    # Validate attached toilet references — common/shared/guest/powder toilets MUST NEVER attach to a bedroom!
    bed_ids = {r.id for r in clean_rooms if r.room_type in {"master_bedroom", "bedroom"}}
    sanitized_attached: list[RoomSpec] = []
    for r in clean_rooms:
        is_common_wc = r.room_type in {"toilet", "bathroom"} and any(
            tok in r.id.lower() or tok in r.name.lower() for tok in COMMON_TOILET_TOKENS
        )
        if is_common_wc:
            sanitized_attached.append(r.model_copy(update={"is_attached_to": None}))
        elif not allow_attached_bath or (r.is_attached_to and r.is_attached_to not in bed_ids):
            sanitized_attached.append(r.model_copy(update={"is_attached_to": None}))
        else:
            sanitized_attached.append(r)
    clean_rooms = sanitized_attached

    valid_adjs = [a for a in brief.adjacencies if a.room_a in seen_ids and a.room_b in seen_ids]
    existing_pairs = {(min(a.room_a, a.room_b), max(a.room_a, a.room_b)) for a in valid_adjs}
    for da in default_adjs:
        if da.room_a in seen_ids and da.room_b in seen_ids:
            pair = (min(da.room_a, da.room_b), max(da.room_a, da.room_b))
            if pair not in existing_pairs:
                valid_adjs.append(da)
                existing_pairs.add(pair)

    clean_rooms, valid_adjs = _apply_intent_overrides(clean_rooms, valid_adjs, intent)
    connections = build_canonical_connections(clean_rooms)

    detected_floors = detect_floors_from_prompt(raw_prompt, fallback=ui.floors)
    floor_desc = "single-floor" if detected_floors == 1 else ("G+1 duplex" if detected_floors == 2 else "G+2 triplex")
    return ArchitecturalBrief(
        summary=f"{bed_count}BHK {floor_desc} {ui.facing}-facing residence on {ui.plot_width_ft:.0f}x{ui.plot_length_ft:.0f} ft plot",
        plot_width_ft=ui.plot_width_ft,
        plot_length_ft=ui.plot_length_ft,
        facing=ui.facing,
        floors=detected_floors,
        finish_tier=ui.finish_tier,
        budget_inr=ui.budget_inr,
        bedrooms_count=bed_count,
        special_features=sorted(allowed_feats),
        strict_room_lock=strict,
        explicit_room_list_mode=explicit_mode,
        allow_hallway=allow_hallway,
        allow_attached_bath=allow_attached_bath,
        excluded_features=excluded_labels,
        layout_variant=variant,
        intent=intent,
        rooms=clean_rooms,
        adjacencies=valid_adjs,
        connections=connections,
    )


def run_requirement_analyst(state: ArchAgentState, llm_override=None) -> dict:
    """LangGraph node for Agent 1: Requirement Analyst."""
    ui = state.get("ui_params") or UIParameters()
    raw_prompt = (state.get("raw_prompt") or "").strip()
    errors = list(state.get("errors") or [])
    logs = list(state.get("agent_logs") or [])

    user_msg = (
        f"Homeowner request: {raw_prompt}\n\n"
        f"Authoritative sidebar parameters:\n"
        f"- Plot: {ui.plot_width_ft} x {ui.plot_length_ft} ft | Facing: {ui.facing}\n"
        f"- Single-floor MVP (floors=1) | Tier: {ui.finish_tier}\n"
        f"- Strict Room Lock: {'ON — include ONLY explicitly requested rooms' if ui.strict_room_lock else 'OFF'}\n"
    )

    extracted: ArchitecturalBrief | None = None
    try:
        llm = llm_override or create_chat_llm(model_override=ui.llm_model)
        extracted, err = invoke_structured_with_retry(llm, ArchitecturalBrief, _SYSTEM_PROMPT, user_msg)
        if err:
            errors.append(f"Agent 1 fallback used (Ollama parse issue): {err[:180]}")
    except Exception as exc:
        errors.append(f"Agent 1 fallback used (Ollama unavailable): {str(exc)[:180]}")

    brief = _filter_and_lock_rooms(extracted, raw_prompt, ui)
    lock_note = "LOCKED" if brief.strict_room_lock else "OPEN"
    n_hard = len(brief.intent.hard_constraints) if brief.intent else 0
    n_soft = len(brief.intent.soft_constraints) if brief.intent else 0
    logs.append(
        f"Agent 1 (Intent Parser [{lock_note}]): {brief.bedrooms_count}BHK, {len(brief.rooms)} room(s), "
        f"{n_hard} hard constraint(s), {n_soft} soft preference(s)."
    )
    return {
        "brief": brief,
        "errors": errors,
        "agent_logs": logs,
    }
