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
Extract a strict ArchitecturalBrief JSON (single-floor, G+1 duplex, or G+2 triplex) from the homeowner's prompt.
CRITICAL RULES:
1. STRICT ROOM LOCK: Include ONLY the rooms requested by the homeowner. Do NOT invent bonus rooms (do NOT add foyer, balcony, study, pooja, courtyard, parking, utility, pantry, store, lounge, or extra toilets unless explicitly written in the prompt).
2. Respect explicit per-floor instructions: floor=0 (Ground), floor=1 (First), floor=2 (Second). Use unique floor-suffixed IDs when multi-floor (e.g., bedroom_1_f1, bedroom_1_f2).
3. Use room_type="pantry" for pantry and room_type="store" for store room (do NOT merge pantry into kitchen).
4. Set `is_attached_to` to the parent bedroom ID for BOTH attached bathrooms AND bedroom-attached balconies. Common/shared/guest toilets MUST keep is_attached_to=null.
5. If the user only says "2BHK" or "3BHK" without listing individual rooms, include Living, Dining, Kitchen, requested Bedrooms, Master Toilet (attached), and Common Toilet.
6. Keep realistic human-scale Indian target areas in sq.ft (Living >= largest Bedroom on its floor; Toilets 35-48, Pantry 45-75, Store 40-70)."""

# Canonical human-scale Indian residential area specs imported from archagent.standards

_OPTIONAL_FEATURE_KEYWORDS: dict[str, tuple[str, ...]] = {
    "courtyard": ("courtyard", "open to sky", "ots", "lightwell", "central court"),
    "open_kitchen": ("open kitchen", "open-plan kitchen", "open plan kitchen"),
    "pooja": ("pooja", "puja", "prayer", "temple", "mandir"),
    "parking": ("parking", "car port", "carport", "portico", "garage", "car park"),
    "utility": ("utility", "wash area", "laundry", "washing area"),
    "pantry": ("pantry",),
    "store": ("store room", "storeroom", "storage room", "storage", "store"),
    "study": ("study", "home office", "office", "workspace"),
    "balcony": ("sit-out", "sitout", "verandah", "veranda", "balcony", "porch"),
    "terrace": ("open terrace", "roof terrace", "terrace", "deck"),
    "foyer": ("foyer", "entrance lobby", "vestibule"),
}

_OPTIONAL_ROOM_TYPES: set[RoomType] = {
    "courtyard",
    "pooja",
    "parking",
    "utility",
    "pantry",
    "store",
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
        "no_pantry": bool(re.search(rf"\b{neg}\s+(?:a\s+|any\s+)?pantry\b", low)),
        "no_store": bool(re.search(rf"\b{neg}\s+(?:a\s+|any\s+)?(?:store\s+room|storeroom|storage|store)\b", low)),
        "no_parking": bool(re.search(rf"\b{neg}\s+(?:a\s+|any\s+)?(?:parking|garage|carport|portico)\b", low)),
        "no_study": bool(re.search(rf"\b{neg}\s+(?:a\s+|any\s+)?(?:study|office)\b", low)),
        "no_balcony": bool(re.search(rf"\b{neg}\s+(?:a\s+|any\s+)?(?:balcony|verandah|veranda|sit-?out)\b", low)),
        "no_terrace": bool(re.search(rf"\b{neg}\s+(?:a\s+|any\s+)?(?:open\s+terrace|roof\s+terrace|terrace|deck)\b", low)),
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
    if room.room_type == "parking":
        # Real single-car Indian parking bay needs ~10-12' x 16-18' (never shrink to 110 sq.ft!)
        target = max(target, 185.0)
        new_max = max(room.max_area_sqft or max_cap, 260.0)
        new_min_w = max(min(room.min_width_ft, 11.5), min_w * 0.9)
    elif room.room_type in {"toilet", "bathroom", "pooja", "utility", "pantry", "store"}:
        new_max = room.max_area_sqft or max_cap
        # Prevent LLM hallucinations like min_width_ft=8.0 on a tiny toilet/utility
        new_min_w = max(min(room.min_width_ft, 6.0), min_w * 0.9)
    else:
        new_max = room.max_area_sqft or max_cap
        new_min_w = max(room.min_width_ft, min_w * 0.9)
    return room.model_copy(
        update={
            "target_area_sqft": round(target, 1),
            "max_area_sqft": new_max,
            "min_width_ft": round(new_min_w, 2),
        }
    )


_FLOOR_HEADER_RE = re.compile(
    r"(?:^|[\n;.])\s*(?:for|in|on)?\s*(?:the\s+)?(ground\s+floor|ground\s+level|g\s+floor|floor\s*0|first\s+floor|1st\s+floor|floor\s*1|\b1f\b|second\s+floor|2nd\s+floor|floor\s*2|\b2f\b)\b[\s:,-]*",
    re.IGNORECASE,
)


def _floor_token_to_idx(token: str) -> int:
    t = token.strip().lower()
    if any(k in t for k in ("second", "2nd", "2f", "floor 2", "floor2")):
        return 2
    if any(k in t for k in ("first", "1st", "1f", "floor 1", "floor1")):
        return 1
    return 0


def _make_spec(
    rid: str,
    name: str,
    rtype: RoomType,
    floor_idx: int,
    zone: ZoneBand = "mid_center",
    *,
    is_attached_to: str | None = None,
    target_scale: float = 1.0,
) -> RoomSpec:
    tgt, max_c, min_w = ROOM_AREA_SPECS.get(rtype, (100.0, 180.0, 6.0))
    return RoomSpec(
        id=rid,
        name=name,
        room_type=rtype,
        floor=floor_idx,
        preferred_zone=zone,
        target_area_sqft=round(tgt * target_scale, 1),
        max_area_sqft=max_c,
        min_width_ft=round(min_w * 0.9, 2),
        priority=1 if rtype in {"living", "master_bedroom", "kitchen"} else 2,
        is_attached_to=is_attached_to,
        is_circulation=False,
        is_requested=True,
    )


def _parse_per_floor_clauses(prompt: str) -> dict[int, list[RoomSpec]] | None:
    """Parse explicit multi-floor prompt clauses into exact floor-scoped RoomSpec lists.

    Handles both G+1 duplex (floors 0, 1) and G+2 triplex (floors 0, 1, 2) reliably,
    preserving store/pantry, guest rooms, attached bathrooms, and attached balconies.
    """
    matches = list(_FLOOR_HEADER_RE.finditer(prompt))
    if not matches:
        return None

    sections: list[tuple[int, str]] = []
    for i, m in enumerate(matches):
        f_idx = _floor_token_to_idx(m.group(1))
        start = m.end()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(prompt)
        clause = prompt[start:end].strip(" ,.;:\n\t")
        if clause:
            sections.append((f_idx, clause))

    distinct_floors = {f for f, _ in sections}
    if len(distinct_floors) < 2:
        return None

    word_nums = {"one": 1, "two": 2, "three": 3, "four": 4, "a": 1, "an": 1}
    by_floor: dict[int, list[RoomSpec]] = {}

    for f_idx, raw_clause in sections:
        low = raw_clause.lower()
        rooms_f: list[RoomSpec] = by_floor.setdefault(f_idx, [])
        existing_ids = {r.id for r in rooms_f}
        last_bed_id: str | None = None
        bed_seq = sum(1 for r in rooms_f if r.room_type in {"bedroom", "master_bedroom"})
        bath_seq = sum(1 for r in rooms_f if r.room_type in {"toilet", "bathroom"})

        def _uniq(base: str, _ids: set[str] = existing_ids) -> str:
            cand = base
            n = 2
            while cand in _ids:
                cand = f"{base}_{n}"
                n += 1
            _ids.add(cand)
            return cand

        # Track whether a bedroom phrase includes attached bathroom / balcony modifiers
        def _add_bed(
            label: str,
            rtype: RoomType = "bedroom",
            zone: ZoneBand = "back_left",
            _f_idx: int = f_idx,
            _rooms: list[RoomSpec] = rooms_f,
        ) -> str:
            nonlocal bed_seq, last_bed_id
            bed_seq += 1
            base_id = "master_bedroom" if rtype == "master_bedroom" else ("guest_room" if "guest" in label.lower() else f"bedroom_{bed_seq}")
            rid = _uniq(f"{base_id}_f{_f_idx}")
            _rooms.append(_make_spec(rid, label, rtype, _f_idx, zone))
            last_bed_id = rid
            return rid

        # Scan in-order room tokens to preserve attachment ("bedroom with attached bathroom and balcony")
        if re.search(r"\b(?:living(?:\s+(?:area|room))?|hall)\b", low):
            rooms_f.append(_make_spec(_uniq(f"living_f{f_idx}"), "Living Area" if f_idx == 0 else "Family Lounge", "living", f_idx, "front_center"))
        if re.search(r"\bdining(?:\s+(?:area|room|hall))?\b", low) and not re.search(r"\b(?:no|without)\s+dining\b", low):
            rooms_f.append(_make_spec(_uniq(f"dining_f{f_idx}"), "Dining", "dining", f_idx, "mid_center"))
        if re.search(r"\bopen[\s-]+kitchen\b", low):
            rooms_f.append(_make_spec(_uniq(f"kitchen_f{f_idx}"), "Open Kitchen", "kitchen", f_idx, "mid_left"))
        elif re.search(r"\bkitchen\b", low) and not re.search(r"\b(?:no|without)\s+kitchen\b", low):
            rooms_f.append(_make_spec(_uniq(f"kitchen_f{f_idx}"), "Kitchen", "kitchen", f_idx, "mid_left"))
        if re.search(r"\bpantry\b", low):
            scale = 0.85 if "small pantry" in low else 1.0
            rooms_f.append(_make_spec(_uniq(f"pantry_f{f_idx}"), "Pantry", "pantry", f_idx, "mid_left", target_scale=scale))
        if re.search(r"\b(?:store\s+room|storeroom|storage\s+room|storage|store)\b", low):
            rooms_f.append(_make_spec(_uniq(f"store_f{f_idx}"), "Store Room", "store", f_idx, "back_left"))
        if re.search(r"\b(?:pooja|puja|prayer|mandir)(?:\s+room)?\b", low):
            rooms_f.append(_make_spec(_uniq(f"pooja_f{f_idx}"), "Pooja Room", "pooja", f_idx, "mid_right"))
        if re.search(r"\b(?:utility|wash\s+area|laundry)\b", low):
            rooms_f.append(_make_spec(_uniq(f"utility_f{f_idx}"), "Utility", "utility", f_idx, "back_right"))
        if re.search(r"\b(?:parking|car\s*port|portico|garage)\b", low):
            rooms_f.append(_make_spec(_uniq(f"parking_f{f_idx}"), "Parking", "parking", f_idx, "front_right"))
        if re.search(r"\b(?:study|home\s+office|office|workspace)\b", low):
            rooms_f.append(_make_spec(_uniq(f"study_f{f_idx}"), "Study", "study", f_idx, "back_left"))
        if re.search(r"\b(?:foyer|vestibule)\b", low):
            rooms_f.append(_make_spec(_uniq(f"foyer_f{f_idx}"), "Foyer", "foyer", f_idx, "front_center"))
        if re.search(r"\b(?:courtyard|ots)\b", low):
            rooms_f.append(_make_spec(_uniq(f"courtyard_f{f_idx}"), "Courtyard", "courtyard", f_idx, "mid_center"))

        # Common / shared / guest / powder bathrooms (ALWAYS unattached!)
        if re.search(r"\b(?:common|shared|guest|public|powder)\s+(?:bath(?:room)?|toilet|wash\s*room|wc)\b", low):
            bath_seq += 1
            rooms_f.append(_make_spec(_uniq(f"common_bathroom_f{f_idx}"), "Common Bathroom", "toilet", f_idx, "mid_right", is_attached_to=None))

        # Guest bedroom on this floor
        if re.search(r"\bguest\s+(?:bed\s*room|bedroom|room)\b", low):
            _add_bed("Guest Room", "bedroom", "back_right")

        # Master bedroom
        if re.search(r"\bmaster\s+bed\s*room\b", low):
            _add_bed("Master Bedroom", "master_bedroom", "back_left")

        # General bedrooms ("2 bedrooms", "a bed room", etc. — exclude already-counted "guest/master bedroom")
        cleaned_for_beds = re.sub(r"\b(?:guest|master)\s+bed\s*rooms?\b", " ", low)
        if re.search(r"\b(?:\d+|two|three|four)\s+bed\s*rooms?\b", cleaned_for_beds):
            cleaned_for_beds = re.sub(
                r"\b(?:one|a|an)\s+bed\s*rooms?\s+(?:having|with)\s+(?:an?\s+)?attached\b",
                " ",
                cleaned_for_beds,
            )
        m_bed = re.search(r"\b(\d+|one|two|three|four|a|an)\s+bed\s*rooms?\b", cleaned_for_beds)
        if m_bed:
            tok = m_bed.group(1)
            cnt = int(tok) if tok.isdigit() else word_nums.get(tok, 1)
            for bi in range(cnt):
                _add_bed(f"Bedroom {bed_seq + 1}", "bedroom", "back_left" if bi % 2 == 0 else "back_right")
        elif re.search(r"\bbed\s*rooms?\b", cleaned_for_beds):
            _add_bed(f"Bedroom {bed_seq + 1}", "bedroom", "back_left")

        # Attached bathroom(s) on this floor (e.g., "with attached bathroom", "one bedroom having attached bathroom")
        m_att = re.search(r"\b(\d+|one|two|three|a|an)?\s*bed\s*rooms?\s+(?:having|with)\s+(?:an?\s+)?attached\s+(?:bath(?:room)?|toilet|wc)\b", low)
        has_att_generic = bool(re.search(r"\battached\s+(?:bath(?:room)?|toilet|wc)\b", low))
        if has_att_generic or m_att:
            floor_beds = [r for r in rooms_f if r.room_type in {"master_bedroom", "bedroom"}]
            att_count = 1
            if re.search(r"\b(?:both|2|two)\s+bed\s*rooms?\s+(?:having|with)\s+(?:an?\s+)?attached\b", low):
                att_count = min(2, len(floor_beds))
            elif re.search(r"\battached\s+(?:bath(?:room)?s|toilets)\b", low) and re.search(r"\b2|two|both\b", low):
                att_count = min(2, len(floor_beds))
            for ai in range(min(att_count, len(floor_beds))):
                parent = floor_beds[ai]
                bath_seq += 1
                rooms_f.append(
                    _make_spec(
                        _uniq(f"{parent.id}_bath"),
                        f"{parent.name} Bath",
                        "bathroom",
                        f_idx,
                        parent.preferred_zone,
                        is_attached_to=parent.id,
                    )
                )

        # Balcony (attached to bedroom when mentioned in the same bedroom clause!)
        if re.search(r"\b(?:balcony|verandah|veranda|sit-?out)\b", low) and not re.search(r"\b(?:no|without)\s+balcony\b", low):
            floor_beds = [r for r in rooms_f if r.room_type in {"master_bedroom", "bedroom"}]
            attach_target: str | None = None
            if floor_beds and (
                re.search(r"bed\s*room.*balcony", low)
                or re.search(r"attached.*and\s+(?:a\s+)?balcony", low)
                or not any(r.room_type == "living" for r in rooms_f)
            ):
                attach_target = floor_beds[-1].id if last_bed_id is None else last_bed_id
            rooms_f.append(
                _make_spec(
                    _uniq(f"balcony_f{f_idx}"),
                    f"{next((b.name for b in floor_beds if b.id == attach_target), 'Balcony')} Balcony" if attach_target else "Balcony",
                    "balcony",
                    f_idx,
                    "front_center" if attach_target is None else "back_left",
                    is_attached_to=attach_target,
                )
            )

        # Open Terrace / Roof Terrace / Deck (always unattached outdoor space connected to landing/hub!)
        if re.search(r"\b(?:open\s+terrace|roof\s+terrace|terrace|deck)\b", low) and not re.search(r"\b(?:no|without)\s+(?:open\s+|roof\s+)?(?:terrace|deck)\b", low):
            rooms_f.append(
                RoomSpec(
                    id=_uniq(f"open_terrace_f{f_idx}"),
                    name="Open Terrace",
                    room_type="balcony",
                    floor=f_idx,
                    preferred_zone="front_center",
                    target_area_sqft=120.0,
                    max_area_sqft=240.0,
                    min_width_ft=6.0,
                    priority=2,
                    is_attached_to=None,
                    is_circulation=False,
                    is_requested=True,
                )
            )

    if sum(len(v) for v in by_floor.values()) == 0:
        return None
    return by_floor


def build_canonical_connections(rooms: list[RoomSpec]) -> list[ConnectionEdge]:
    """Build a clean, architect-grade single-entry circulation graph per floor."""
    floors_present = sorted({r.floor for r in rooms})
    if len(floors_present) > 1:
        all_edges: list[ConnectionEdge] = []
        for f_idx in floors_present:
            f_rooms = [r for r in rooms if r.floor == f_idx]
            f_edges = build_canonical_connections(f_rooms)
            if f_idx > 0:
                f_edges = [e for e in f_edges if e.from_room != "EXTERIOR"]
            all_edges.extend(f_edges)
        return all_edges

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
    pantry = by_type.get("pantry", [None])[0]
    store = by_type.get("store", [None])[0]
    if pantry and (kitchen or dining or living):
        add((kitchen or dining or living).id, pantry.id, "door")  # type: ignore[union-attr]
    if pooja and (living or dining or kitchen):
        add((living or dining or kitchen).id, pooja.id, "door")  # type: ignore[union-attr]
    if courtyard and (dining or living):
        add((dining or living).id, courtyard.id, "open_arch")  # type: ignore[union-attr]
    if parking and (foyer or living):
        add(parking.id, (foyer or living).id, "door")  # type: ignore[union-attr]

    # Private circulation hub — prefer dedicated hallway spine when present
    private_hub = hall or dining or living or (rooms[0] if rooms else None)
    if hall and (dining or living):
        add((dining or living).id, hall.id, "open_arch")  # type: ignore[union-attr]

    if store and private_hub:
        add(private_hub.id, store.id, "door")
    if study and private_hub:
        add(private_hub.id, study.id, "door")

    # Every bedroom gets EXACTLY 1 entry door from private_hub (+ max 1 attached toilet, optional attached balcony)
    all_beds = by_type.get("master_bedroom", []) + by_type.get("bedroom", [])
    attached_ids: set[str] = set()
    for t in by_type.get("toilet", []) + by_type.get("bathroom", []):
        if t.is_attached_to and any(b.id == t.is_attached_to for b in all_beds):
            add(t.is_attached_to, t.id, "attached_door")
            attached_ids.add(t.id)

    for bal in by_type.get("balcony", []):
        if bal.is_attached_to and any(b.id == bal.is_attached_to for b in all_beds):
            add(bal.is_attached_to, bal.id, "attached_door")
        elif living:
            add(living.id, bal.id, "door")
        elif private_hub:
            add(private_hub.id, bal.id, "door")

    for b in all_beds:
        if private_hub and b.id != private_hub.id:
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
                target_area_sqft=200.0,
                max_area_sqft=280.0,
                min_width_ft=10.5,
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
    if "terrace" in features:
        rooms.append(
            RoomSpec(
                id="open_terrace",
                name="Open Terrace",
                room_type="balcony",
                preferred_zone="front_center",
                target_area_sqft=120.0,
                max_area_sqft=240.0,
                min_width_ft=6.0,
                priority=2,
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

    # Fast, deterministic path when user explicitly specifies rooms per floor (G+1 duplex / G+2 triplex)!
    per_floor_explicit = _parse_per_floor_clauses(raw_prompt)
    if per_floor_explicit:
        all_floor_rooms: list[RoomSpec] = []
        for f_idx in sorted(per_floor_explicit):
            for rm in per_floor_explicit[f_idx]:
                if exclusions.get(f"no_{rm.room_type}", False):
                    continue
                if exclusions.get("no_terrace", False) and ("terrace" in rm.id.lower() or "terrace" in rm.name.lower()):
                    continue
                if not allow_attached_bath and rm.room_type in {"toilet", "bathroom"} and rm.is_attached_to:
                    continue
                all_floor_rooms.append(rm)
        total_beds = sum(1 for r in all_floor_rooms if r.room_type in {"master_bedroom", "bedroom"})
        floors_needed = max(ui.floors, detect_floors_from_prompt(raw_prompt, fallback=ui.floors), max(per_floor_explicit) + 1)
        floors_final = max(2, min(3, floors_needed))
        # Ensure room floors stay within 0..floors_final-1
        all_floor_rooms = [r for r in all_floor_rooms if r.floor < floors_final]
        floor_desc = "G+1 duplex" if floors_final == 2 else "G+2 triplex"
        next_hid = len(intent.hard_constraints) + 1
        intent.hard_constraints.append(
            ExtractedConstraint(
                id=f"H{next_hid}",
                kind="hard",
                category="room_count",
                target_rooms=["bedroom"],
                value=f"{total_beds} bedroom(s) across {floors_final} floors",
                numeric_value=float(total_beds),
                source_phrase="explicit per-floor prompt",
            )
        )
        return ArchitecturalBrief(
            summary=f"{total_beds}BHK {floor_desc} {ui.facing}-facing residence on {ui.plot_width_ft:.0f}x{ui.plot_length_ft:.0f} ft plot (per-floor locked)",
            plot_width_ft=ui.plot_width_ft,
            plot_length_ft=ui.plot_length_ft,
            facing=ui.facing,
            floors=floors_final,
            finish_tier=ui.finish_tier,
            budget_inr=ui.budget_inr,
            bedrooms_count=max(1, total_beds),
            special_features=sorted(f for f in prompt_feats if not exclusions.get(f"no_{f}", False)),
            strict_room_lock=strict,
            explicit_room_list_mode=True,
            allow_hallway=allow_hallway,
            allow_attached_bath=allow_attached_bath,
            excluded_features=excluded_labels,
            layout_variant=variant,
            intent=intent,
            rooms=all_floor_rooms,
            adjacencies=[],
            connections=build_canonical_connections(all_floor_rooms),
        )

    # Append explicit exclusion & room-count hard constraints to SpatialIntent audit list
    next_hid = len(intent.hard_constraints) + 1
    for excl in excluded_labels:
        next_hid = len(intent.hard_constraints) + 1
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
        next_hid = len(intent.hard_constraints) + 1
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
        next_hid = len(intent.hard_constraints) + 1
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
        is_terrace_room = "terrace" in r.id.lower() or "terrace" in r.name.lower()
        if exclusions.get(f"no_{r.room_type}", False) and not (is_terrace_room and not exclusions.get("no_terrace", False)):
            continue
        if exclusions.get("no_terrace", False) and is_terrace_room:
            continue
        # Drop attached/master toilet when user says "no bathroom in master bedroom"
        if not allow_attached_bath and r.room_type in {"toilet", "bathroom"}:
            if r.is_attached_to or "master" in r.id.lower() or "master" in r.name.lower() or "attached" in r.name.lower():
                continue
        if strict and r.room_type in _OPTIONAL_ROOM_TYPES:
            if is_terrace_room:
                if "terrace" not in allowed_feats:
                    continue
            elif r.room_type not in allowed_feats:
                continue
        if r.room_type == "dining" and not include_dining:
            continue
        if r.room_type == "kitchen" and not include_kitchen:
            continue
        if r.room_type in singleton_types:
            skey = "terrace" if is_terrace_room else r.room_type
            if skey in seen_singletons:
                continue
            seen_singletons.add(skey)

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
        if feat == "terrace":
            if not any("terrace" in r.id.lower() or "terrace" in r.name.lower() for r in clean_rooms):
                cand = next((r for r in default_rooms if r.id == "open_terrace"), None)
                if cand and cand.id not in seen_ids:
                    clean_rooms.append(cand)
                    seen_ids.add(cand.id)
            continue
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

    detected_floors_hint = detect_floors_from_prompt(raw_prompt, fallback=ui.floors)
    user_msg = (
        f"Homeowner request: {raw_prompt}\n\n"
        f"Authoritative sidebar parameters:\n"
        f"- Plot: {ui.plot_width_ft} x {ui.plot_length_ft} ft | Facing: {ui.facing}\n"
        f"- Floors: {detected_floors_hint} (0=Ground, 1=First, 2=Second) | Tier: {ui.finish_tier}\n"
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
