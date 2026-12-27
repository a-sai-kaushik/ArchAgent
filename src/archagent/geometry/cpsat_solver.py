"""Exact 2D floor-plan constraint solver powered by Google OR-Tools CP-SAT (100% offline).

Uses a 0.25 ft integer grid (matching `standards.SNAP_FT`) to guarantee:
- Zero overlaps mathematically (`AddNoOverlap2D`)
- Exact NBC/bye-law min widths & areas (`standards.MIN_ROOM_NORMS`)
- Exact human-scale service caps (`standards.MAX_SERVICE_AREA_SQFT`, prevents oversized toilets!)
- Strict habitable aspect ratios (`long <= 2.8 * short`, prevents elongated living rooms!)
- Guaranteed circulation connectivity via explicit Hallway Spine or Open-Hub adjacency
- Compass left/right/front/back quadrant placement
"""

from __future__ import annotations

import math

from archagent.geometry.spine_solver import (
    _build_walls,
    _compute_human_scale_footprint,
    _place_connections_and_prune,
    compass_north_angle_deg,
)
from archagent.logging_utils import get_logger
from archagent.schemas import (
    ArchitecturalBrief,
    BuildableBounds,
    ConnectionEdge,
    FloorPlanLayout,
    PlacedRoom,
    RoomSpec,
    Setbacks,
    ZoningPlan,
)
from archagent.standards import (
    ASPECT_RATIO_RELAXED,
    COMMON_TOILET_TOKENS,
    EXTERIOR_WALL_THICKNESS_FT,
    INTERIOR_WALL_THICKNESS_FT,
    MAX_ASPECT_RATIO_HABITABLE,
    MAX_ASPECT_RATIO_RELAXED,
    MAX_SERVICE_AREA_SQFT,
    MIN_ROOM_NORMS,
)

logger = get_logger(__name__)

# Grid resolution: 1 CP-SAT integer unit = 0.25 ft (3 inches)
_UNITS_PER_FT = 4


def _to_u(ft: float) -> int:
    return max(1, int(round(ft * _UNITS_PER_FT)))


def _from_u(u: int) -> float:
    return round(u / _UNITS_PER_FT, 4)


def _area_to_u2(sqft: float) -> int:
    return max(1, int(round(sqft * _UNITS_PER_FT * _UNITS_PER_FT)))


def _add_rect_touch_bool(
    model,
    name: str,
    ra: dict,
    rb: dict,
    min_overlap_u: int,
):
    """Create BoolVar that is True iff two axis-aligned room boxes share >= min_overlap_u of wall."""
    b_left = model.NewBoolVar(f"{name}_l")
    b_right = model.NewBoolVar(f"{name}_r")
    b_up = model.NewBoolVar(f"{name}_u")
    b_down = model.NewBoolVar(f"{name}_d")

    # Left/right vertical contact: ra.x2 == rb.x and y intervals overlap >= min_overlap_u
    model.Add(ra["x2"] == rb["x"]).OnlyEnforceIf(b_left)
    model.Add(ra["y2"] >= rb["y"] + min_overlap_u).OnlyEnforceIf(b_left)
    model.Add(rb["y2"] >= ra["y"] + min_overlap_u).OnlyEnforceIf(b_left)

    model.Add(rb["x2"] == ra["x"]).OnlyEnforceIf(b_right)
    model.Add(ra["y2"] >= rb["y"] + min_overlap_u).OnlyEnforceIf(b_right)
    model.Add(rb["y2"] >= ra["y"] + min_overlap_u).OnlyEnforceIf(b_right)

    # Top/bottom horizontal contact: ra.y2 == rb.y and x intervals overlap >= min_overlap_u
    model.Add(ra["y2"] == rb["y"]).OnlyEnforceIf(b_up)
    model.Add(ra["x2"] >= rb["x"] + min_overlap_u).OnlyEnforceIf(b_up)
    model.Add(rb["x2"] >= ra["x"] + min_overlap_u).OnlyEnforceIf(b_up)

    model.Add(rb["y2"] == ra["y"]).OnlyEnforceIf(b_down)
    model.Add(ra["x2"] >= rb["x"] + min_overlap_u).OnlyEnforceIf(b_down)
    model.Add(rb["x2"] >= ra["x"] + min_overlap_u).OnlyEnforceIf(b_down)

    touch = model.NewBoolVar(f"{name}_touch")
    model.Add(b_left + b_right + b_up + b_down >= 1).OnlyEnforceIf(touch)
    model.Add(b_left + b_right + b_up + b_down == 0).OnlyEnforceIf(touch.Not())
    return touch


def solve_floor_plan_cpsat(
    brief: ArchitecturalBrief,
    setbacks: Setbacks,
    buildable: BuildableBounds,
    zoning: ZoningPlan | None = None,
    ceiling_height_ft: float = 10.0,
    ext_thickness_ft: float = EXTERIOR_WALL_THICKNESS_FT,
    int_thickness_ft: float = INTERIOR_WALL_THICKNESS_FT,
    cap_human_scale: bool = True,
    time_limit_s: float = 5.0,
    pinned_rooms: dict[str, BuildableBounds] | None = None,
    wet_stack_targets: list[tuple[float, float]] | None = None,
    is_upper_floor: bool = False,
    floor_idx: int = 0,
) -> FloorPlanLayout | None:
    """Solve a single-floor layout with OR-Tools CP-SAT. Returns None if unavailable or infeasible."""
    try:
        from ortools.sat.python import cp_model
    except ImportError:
        logger.warning("ortools not installed — cannot run CP-SAT solver.")
        return None

    rooms = [r for r in brief.rooms if r.room_type != "corridor"]
    if not rooms:
        return None

    variant = int(brief.layout_variant) % 4
    allow_hallway = brief.allow_hallway
    intent = brief.intent
    high_daylight = bool(intent and intent.daylight_level == "high")
    open_flow = bool(intent and intent.flow_preference == "open")
    pos_hints = intent.position_hints if intent else {}
    style_tags = set(intent.style_tags) if intent else set()
    style_scale = 0.90 if ("cozy" in style_tags or "compact" in style_tags) else (1.10 if "spacious" in style_tags else 1.0)

    # Map weights from zoning agent
    weight_map: dict[str, float] = {r.id: min(r.target_area_sqft, r.max_area_sqft or 999.0) for r in rooms}
    if zoning:
        for a in zoning.assignments:
            if a.room_id in weight_map:
                weight_map[a.room_id] *= min(1.35, max(0.75, a.area_weight))

    # When upper-floor pinning is active, solve directly inside the passed envelope box so coordinates match Ground Floor!
    if pinned_rooms:
        envelope = buildable
    else:
        envelope, notes = _compute_human_scale_footprint(
            rooms,
            buildable,
            cap_human_scale=cap_human_scale,
            allow_hallway=allow_hallway,
            variant=variant,
            target_total_sqft=intent.total_built_up_target_sqft if intent else None,
            style_scale=style_scale,
        )
        # Use the full buildable box if human-scale envelope is slightly tight for strict aspect ratios
        has_beds_env = any(r.room_type in {"bedroom", "master_bedroom"} for r in rooms)
        env_w_ft = min(buildable.width, max(envelope.width, 28.0 if has_beds_env else envelope.width))
        env_h_ft = min(buildable.height, max(envelope.height, 26.0 if has_beds_env else envelope.height))
        if buildable.height > env_h_ft and env_w_ft > 28.0 and len(rooms) >= 6:
            env_h_ft = min(buildable.height, max(env_h_ft, round(env_w_ft * 0.92, 2)))
        env_x = round(buildable.x + round(((buildable.width - env_w_ft) / 2.0) * 4.0) / 4.0, 4)
        env_y = round(min(envelope.y, buildable.y + buildable.height - env_h_ft), 4)
        env_y = max(buildable.y, env_y)
        envelope = BuildableBounds(x=env_x, y=env_y, width=round(env_w_ft, 4), height=round(env_h_ft, 4))
    if pinned_rooms:
        notes = []

    by_id = {r.id: r for r in rooms}
    beds = [r for r in rooms if r.room_type in {"master_bedroom", "bedroom"}]
    attached_map: dict[str, RoomSpec] = {}
    unattached_toilets: list[RoomSpec] = []
    for r in rooms:
        if r.room_type in {"toilet", "bathroom"}:
            is_common_wc = any(tok in r.id.lower() or tok in r.name.lower() for tok in COMMON_TOILET_TOKENS)
            if not is_common_wc and brief.allow_attached_bath and r.is_attached_to and r.is_attached_to in by_id:
                attached_map[r.is_attached_to] = r
            else:
                unattached_toilets.append(r)

    work_specs = list(rooms)
    hall_spec: RoomSpec | None = None
    if beds and allow_hallway and not is_upper_floor:
        hall_w_ft = 4.0 if envelope.width >= 29.0 else 3.5
        hall_spec = RoomSpec(
            id=f"hallway_spine_f{floor_idx}" if floor_idx > 0 else "hallway_spine",
            name="Hallway / Passage",
            room_type="corridor",
            floor=floor_idx,
            preferred_zone="back_center",
            target_area_sqft=round(hall_w_ft * 14.0, 1),
            min_width_ft=hall_w_ft,
            is_circulation=True,
            is_requested=False,
        )
        work_specs.append(hall_spec)

    bw = _to_u(envelope.width)
    bh = _to_u(envelope.height)

    model = cp_model.CpModel()
    rv: dict[str, dict] = {}
    x_ivs = []
    y_ivs = []
    obj_terms = []

    for r in work_specs:
        min_dim_ft, min_area_ft = MIN_ROOM_NORMS.get(r.room_type, (4.0, 20.0))
        max_svc_ft2 = MAX_SERVICE_AREA_SQFT.get(r.room_type)

        if r.id in (pinned_rooms or {}):
            pin = pinned_rooms[r.id]  # type: ignore[index]
            # Use raw round() (not _to_u which clamps >= 1) so pinned staircase at x==envelope.x stays 0.00 ft exact!
            px = max(0, min(bw - 1, int(round((pin.x - envelope.x) * _UNITS_PER_FT))))
            py = max(0, min(bh - 1, int(round((pin.y - envelope.y) * _UNITS_PER_FT))))
            pw = max(1, min(bw - px, int(round(pin.width * _UNITS_PER_FT))))
            ph = max(1, min(bh - py, int(round(pin.height * _UNITS_PER_FT))))
            x = model.NewIntVar(px, px, f"{r.id}_x")
            y = model.NewIntVar(py, py, f"{r.id}_y")
            w = model.NewIntVar(pw, pw, f"{r.id}_w")
            h = model.NewIntVar(ph, ph, f"{r.id}_h")
            x2 = model.NewIntVar(px + pw, px + pw, f"{r.id}_x2")
            y2 = model.NewIntVar(py + ph, py + ph, f"{r.id}_y2")
            area = model.NewIntVar(pw * ph, pw * ph, f"{r.id}_area")
            x_ivs.append(model.NewIntervalVar(x, w, x2, f"{r.id}_xiv"))
            y_ivs.append(model.NewIntervalVar(y, h, y2, f"{r.id}_yiv"))
            rv[r.id] = {"spec": r, "x": x, "y": y, "w": w, "h": h, "x2": x2, "y2": y2, "area": area}
            continue

        if r.room_type == "corridor":
            w_lo = _to_u(3.5)
            w_hi = _to_u(4.5)
            h_lo = _to_u(max(8.0, 4.5 * len(beds)))
            h_hi = bh
            # Keep hallway strictly vertical or compact spine
            min_area_u2 = _area_to_u2(28.0)
            max_area_u2 = _area_to_u2(115.0)
        else:
            w_lo = _to_u(min_dim_ft)
            h_lo = _to_u(min_dim_ft)
            if r.room_type in {"toilet", "bathroom"}:
                # Enforce compact residential wet room dimensions directly in CP-SAT!
                w_hi = min(bw, _to_u(10.5))
                h_hi = min(bh, _to_u(7.5))
                cap_ft2 = min(max_svc_ft2 or 68.0, r.max_area_sqft or 68.0, 62.0)
                min_area_u2 = _area_to_u2(max(min_area_ft, 24.0))
                max_area_u2 = _area_to_u2(max(cap_ft2, min_area_ft + 8.0))
            elif max_svc_ft2 is not None:
                w_hi = min(bw, _to_u(10.0))
                h_hi = min(bh, _to_u(10.0))
                min_area_u2 = _area_to_u2(min_area_ft)
                max_area_u2 = _area_to_u2(min(max_svc_ft2, r.max_area_sqft or max_svc_ft2))
            else:
                target_a = weight_map.get(r.id, r.target_area_sqft)
                max_cap = r.max_area_sqft or max(target_a * 1.45, 220.0)
                if r.room_type == "living":
                    # Prevent super-wide skinny living rooms while allowing full front-band flush fit!
                    w_hi = min(bw, _to_u(27.0))
                    h_hi = min(bh, _to_u(18.0))
                    max_cap = min(max(max_cap, 360.0), 400.0)
                elif r.room_type in {"master_bedroom", "bedroom", "dining", "kitchen"}:
                    w_hi = min(bw, _to_u(math.sqrt(max_cap * 2.2) + 3.0))
                    h_hi = min(bh, _to_u(math.sqrt(max_cap * 2.2) + 3.0))
                    max_cap = max(max_cap * 1.15, min_area_ft + 25.0)
                else:
                    w_hi = min(bw, _to_u(math.sqrt(max_cap * 2.2) + 2.0))
                    h_hi = min(bh, _to_u(math.sqrt(max_cap * 2.2) + 2.0))
                min_area_u2 = _area_to_u2(min_area_ft)
                max_area_u2 = _area_to_u2(max(max_cap * 1.05, min_area_ft + 20.0))

        w_lo = min(w_lo, w_hi)
        h_lo = min(h_lo, h_hi)

        x = model.NewIntVar(0, bw - w_lo, f"{r.id}_x")
        y = model.NewIntVar(0, bh - h_lo, f"{r.id}_y")
        w = model.NewIntVar(w_lo, w_hi, f"{r.id}_w")
        h = model.NewIntVar(h_lo, h_hi, f"{r.id}_h")
        x2 = model.NewIntVar(w_lo, bw, f"{r.id}_x2")
        y2 = model.NewIntVar(h_lo, bh, f"{r.id}_y2")
        model.Add(x2 == x + w)
        model.Add(y2 == y + h)

        area = model.NewIntVar(min_area_u2, max(min_area_u2, max_area_u2), f"{r.id}_area")
        model.AddMultiplicationEquality(area, [w, h])

        # Exact aspect ratio bound (eliminates 3.4:1 living rooms & sliver toilets!)
        max_ratio_x10 = int(round((MAX_ASPECT_RATIO_RELAXED if r.room_type in ASPECT_RATIO_RELAXED else MAX_ASPECT_RATIO_HABITABLE) * 10))
        if r.id in (pinned_rooms or {}):
            pin = pinned_rooms[r.id]  # type: ignore[index]
            # Use raw round() (not _to_u which clamps >= 1) so pinned staircase at x==envelope.x stays 0.00 ft exact!
            px = max(0, min(bw - 1, int(round((pin.x - envelope.x) * _UNITS_PER_FT))))
            py = max(0, min(bh - 1, int(round((pin.y - envelope.y) * _UNITS_PER_FT))))
            pw = max(1, min(bw - px, int(round(pin.width * _UNITS_PER_FT))))
            ph = max(1, min(bh - py, int(round(pin.height * _UNITS_PER_FT))))
            x = model.NewIntVar(px, px, f"{r.id}_x")
            y = model.NewIntVar(py, py, f"{r.id}_y")
            w = model.NewIntVar(pw, pw, f"{r.id}_w")
            h = model.NewIntVar(ph, ph, f"{r.id}_h")
            x2 = model.NewIntVar(px + pw, px + pw, f"{r.id}_x2")
            y2 = model.NewIntVar(py + ph, py + ph, f"{r.id}_y2")
            area = model.NewIntVar(pw * ph, pw * ph, f"{r.id}_area")
            x_ivs.append(model.NewIntervalVar(x, w, x2, f"{r.id}_xiv"))
            y_ivs.append(model.NewIntervalVar(y, h, y2, f"{r.id}_yiv"))
            rv[r.id] = {"spec": r, "x": x, "y": y, "w": w, "h": h, "x2": x2, "y2": y2, "area": area}
            continue

        if r.room_type == "corridor":
            max_ratio_x10 = 60
        elif r.room_type in {"toilet", "bathroom"}:
            max_ratio_x10 = 24
        model.Add(w * 10 <= h * max_ratio_x10)
        model.Add(h * 10 <= w * max_ratio_x10)

        x_ivs.append(model.NewIntervalVar(x, w, x2, f"{r.id}_xiv"))
        y_ivs.append(model.NewIntervalVar(y, h, y2, f"{r.id}_yiv"))

        # Target area fidelity objective (gentle weight so zero-gap flush packing wins!)
        tgt_u2 = _area_to_u2(weight_map.get(r.id, r.target_area_sqft)) if r.room_type != "corridor" else _area_to_u2(48.0)
        dev = model.NewIntVar(0, max(1, max_area_u2 + tgt_u2), f"{r.id}_adev")
        model.AddAbsEquality(dev, area - tgt_u2)
        obj_terms.append(dev)

        rv[r.id] = {"spec": r, "x": x, "y": y, "w": w, "h": h, "x2": x2, "y2": y2, "area": area}

    model.AddNoOverlap2D(x_ivs, y_ivs)

    # Identify core public/semi-private rooms
    living = next((r for r in rooms if r.room_type == "living"), None)
    dining = next((r for r in rooms if r.room_type == "dining"), None)
    kitchen = next((r for r in rooms if r.room_type == "kitchen"), None)
    foyer = next((r for r in rooms if r.room_type == "foyer"), None)
    utility = next((r for r in rooms if r.room_type == "utility"), None)
    pooja = next((r for r in rooms if r.room_type == "pooja"), None)
    parking = next((r for r in rooms if r.room_type == "parking"), None)
    balcony = next((r for r in rooms if r.room_type == "balcony"), None)
    courtyard = next((r for r in rooms if r.room_type == "courtyard"), None)
    study = next((r for r in rooms if r.room_type == "study"), None)

    min_door_u = _to_u(3.0)

    # Front road-edge anchoring (y == 0) only applies on Ground Floor (floor 0)
    if not is_upper_floor:
        entry_spec = foyer or living or rooms[0]
        model.Add(rv[entry_spec.id]["y"] == 0)
        if living:
            model.Add(rv[living.id]["y"] == 0)
        if parking:
            model.Add(rv[parking.id]["y"] == 0)
        if balcony:
            model.Add(rv[balcony.id]["y"] == 0)

    # Real-world hierarchy: Living >= largest Bedroom
    if living and beds:
        for b in beds:
            model.Add(rv[living.id]["area"] >= rv[b.id]["area"])

    # Zone band ordering (Public front < Semi-private center < Private rear)
    planned_edges: list[ConnectionEdge] = []

    def add_e(a: str, b: str, ctype: str = "door") -> None:
        planned_edges.append(ConnectionEdge(from_room=a, to_room=b, connection_type=ctype))  # type: ignore[arg-type]

    hub_spec = dining or living
    if living and dining:
        model.Add(rv[dining.id]["y"] >= rv[living.id]["y2"] - _to_u(0.5))
        t = _add_rect_touch_bool(model, "liv_din", rv[living.id], rv[dining.id], _to_u(4.0))
        model.Add(t == 1)
        add_e(living.id, dining.id, "open_arch")

    if kitchen and dining:
        t = _add_rect_touch_bool(model, "din_kit", rv[dining.id], rv[kitchen.id], _to_u(3.5))
        model.Add(t == 1)
        add_e(dining.id, kitchen.id, "open_arch")
    elif kitchen and living:
        t = _add_rect_touch_bool(model, "liv_kit", rv[living.id], rv[kitchen.id], _to_u(3.5))
        model.Add(t == 1)
        add_e(living.id, kitchen.id, "open_arch")

    if foyer and living:
        t = _add_rect_touch_bool(model, "foy_liv", rv[foyer.id], rv[living.id], min_door_u)
        model.Add(t == 1)
        add_e(foyer.id, living.id, "open_arch")
    if parking and (foyer or living):
        target = foyer or living
        t = _add_rect_touch_bool(model, "prk_ent", rv[parking.id], rv[target.id], min_door_u)
        model.Add(t == 1)
        add_e(parking.id, target.id, "door")
    if balcony and living:
        t = _add_rect_touch_bool(model, "bal_liv", rv[balcony.id], rv[living.id], min_door_u)
        model.Add(t == 1)
        add_e(living.id, balcony.id, "door")
    if pooja and hub_spec:
        t = _add_rect_touch_bool(model, "pja_hub", rv[pooja.id], rv[living.id if living else hub_spec.id], _to_u(2.75))
        model.Add(t == 1)
        add_e((living or hub_spec).id, pooja.id, "door")
    if utility and kitchen:
        t = _add_rect_touch_bool(model, "utl_kit", rv[utility.id], rv[kitchen.id], _to_u(2.75))
        model.Add(t == 1)
        add_e(kitchen.id, utility.id, "door")
    if courtyard and hub_spec:
        t = _add_rect_touch_bool(model, "crt_hub", rv[courtyard.id], rv[hub_spec.id], min_door_u)
        model.Add(t == 1)
        add_e(hub_spec.id, courtyard.id, "open_arch")
    if study and hub_spec:
        t = _add_rect_touch_bool(model, "std_hub", rv[study.id], rv[hub_spec.id], min_door_u)
        model.Add(t == 1)
        add_e(hub_spec.id, study.id, "door")

    # Circulation hub feeding private rooms (hallway_spine when allowed, else open hub!)
    private_hub = hall_spec if hall_spec is not None else hub_spec
    if hall_spec is not None and hub_spec is not None:
        model.Add(rv[hall_spec.id]["y"] >= rv[hub_spec.id]["y2"] - _to_u(0.5))
        t = _add_rect_touch_bool(model, "hub_hall", rv[hub_spec.id], rv[hall_spec.id], min_door_u)
        model.Add(t == 1)
        add_e(hub_spec.id, hall_spec.id, "open_arch")

    if private_hub is not None:
        for b in beds:
            t = _add_rect_touch_bool(model, f"hub_{b.id}", rv[private_hub.id], rv[b.id], min_door_u)
            model.Add(t == 1)
            add_e(private_hub.id, b.id, "door")
            if hall_spec is not None:
                # Keep bedrooms cleanly behind the day hub
                model.Add(rv[b.id]["y"] >= rv[hub_spec.id]["y2"] - _to_u(0.5))
        for wc in unattached_toilets:
            t = _add_rect_touch_bool(model, f"hub_{wc.id}", rv[private_hub.id], rv[wc.id], _to_u(2.75))
            model.Add(t == 1)
            add_e(private_hub.id, wc.id, "door")

    # Attached toilets strictly touch their parent bedroom
    for parent_id, bath_spec in attached_map.items():
        if parent_id in rv and bath_spec.id in rv:
            t = _add_rect_touch_bool(model, f"att_{parent_id}", rv[parent_id], rv[bath_spec.id], _to_u(2.75))
            model.Add(t == 1)
            add_e(parent_id, bath_spec.id, "attached_door")

    # Staircase shaft MUST touch the floor's circulation hub (Hallway Spine or Family Lounge) on EVERY floor!
    for st in [r for r in rooms if r.room_type == "staircase"]:
        st_hub = hall_spec if hall_spec is not None else hub_spec
        if st_hub is not None and st_hub.id in rv:
            t_st = _add_rect_touch_bool(model, f"st_hub_{st.id}", rv[st.id], rv[st_hub.id], min_door_u)
            model.Add(t_st == 1)
            add_e(st.id, st_hub.id, "open_arch")

    # Compass / positional preferences as high-weight objective terms (always feasible!)
    cx_mid = bw // 2
    cy_mid = bh // 2
    for key, side in pos_hints.items():
        matched = [r for r in rooms if r.id == key or r.room_type == key]
        for rm in matched:
            v = rv[rm.id]
            pen = model.NewBoolVar(f"pos_{rm.id}_{side}")
            if side == "left":
                model.Add(v["x"] + v["x2"] <= bw).OnlyEnforceIf(pen.Not())
            elif side == "right":
                model.Add(v["x"] + v["x2"] >= bw).OnlyEnforceIf(pen.Not())
            elif side == "front":
                model.Add(v["y"] + v["y2"] <= bh).OnlyEnforceIf(pen.Not())
            elif side == "back":
                model.Add(v["y"] + v["y2"] >= bh).OnlyEnforceIf(pen.Not())
            obj_terms.append(pen * 2500)

    # Soft wet-wall stacking preference for upper floors (reduces plumbing shaft costs!)
    if wet_stack_targets:
        for r in rooms:
            if r.room_type in {"toilet", "bathroom", "kitchen", "utility"}:
                v = rv[r.id]
                tx, ty = wet_stack_targets[0]
                tx_u = max(0, min(bw, _to_u(tx - envelope.x)))
                ty_u = max(0, min(bh, _to_u(ty - envelope.y)))
                dx = model.NewIntVar(0, bw, f"{r.id}_wdx")
                dy = model.NewIntVar(0, bh, f"{r.id}_wdy")
                model.AddAbsEquality(dx, v["x"] - tx_u)
                model.AddAbsEquality(dy, v["y"] - ty_u)
                obj_terms.append((dx + dy) * 5)

    # Compact bounding-box + STRONG zero-dead-space packing objective!
    max_x2 = model.NewIntVar(1, bw, "bbox_x2")
    max_y2 = model.NewIntVar(1, bh, "bbox_y2")
    for v in rv.values():
        model.Add(max_x2 >= v["x2"])
        model.Add(max_y2 >= v["y2"])
    bbox_area = model.NewIntVar(1, bw * bh, "bbox_area")
    model.AddMultiplicationEquality(bbox_area, [max_x2, max_y2])
    sum_room_area = sum(v["area"] for v in rv.values())
    dead_gap = model.NewIntVar(0, bw * bh, "dead_gap")
    model.Add(dead_gap == bbox_area - sum_room_area)
    obj_terms.append(dead_gap * 25)
    obj_terms.append((max_x2 + max_y2) * 3)

    # Break symmetry slightly across variants so variants 0..3 produce distinct valid plans
    if kitchen and variant in {1, 2}:
        obj_terms.append((bw - rv[kitchen.id]["x2"]) * 2 if variant == 1 else rv[kitchen.id]["x"] * 2)
    if beds and variant == 3:
        obj_terms.append((bw - rv[beds[0].id]["x2"]) * 2)

    # Keep toilets slightly tucked toward exterior edge
    for r in rooms:
        if r.room_type in {"toilet", "bathroom"}:
            v = rv[r.id]
            is_ext_x = model.NewBoolVar(f"{r.id}_ext_x")
            is_ext_x2 = model.NewBoolVar(f"{r.id}_ext_x2")
            is_ext_y2 = model.NewBoolVar(f"{r.id}_ext_y2")
            model.Add(v["x"] == 0).OnlyEnforceIf(is_ext_x)
            model.Add(v["x2"] == max_x2).OnlyEnforceIf(is_ext_x2)
            model.Add(v["y2"] == max_y2).OnlyEnforceIf(is_ext_y2)
            obj_terms.append((3 - (is_ext_x + is_ext_x2 + is_ext_y2)) * 80)

    model.Minimize(sum(obj_terms))

    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = time_limit_s
    solver.parameters.num_search_workers = 4
    solver.parameters.random_seed = 17 + variant * 13

    status = solver.Solve(model)
    if status not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        logger.warning("CP-SAT solver returned status %s for plot %.1fx%.1f.", solver.StatusName(status), envelope.width, envelope.height)
        return None

    placed: list[PlacedRoom] = []
    for r in work_specs:
        v = rv[r.id]
        rx = round(envelope.x + _from_u(solver.Value(v["x"])), 4)
        ry = round(envelope.y + _from_u(solver.Value(v["y"])), 4)
        rw = round(_from_u(solver.Value(v["w"])), 4)
        rh = round(_from_u(solver.Value(v["h"])), 4)
        placed.append(
            PlacedRoom(
                id=r.id,
                name=r.name,
                room_type=r.room_type,
                floor=floor_idx,
                zone=r.preferred_zone,
                x=rx,
                y=ry,
                width=rw,
                height=rh,
                is_attached_to=None if r.id in {u.id for u in unattached_toilets} else r.is_attached_to,
                is_auto_inserted=r.is_circulation,
                is_circulation=r.is_circulation,
            )
        )

    # Tighten actual enclosed footprint to exact bounding box of placed rooms
    min_px = min(p.x for p in placed)
    min_py = min(p.y for p in placed)
    max_px = max(p.x2 for p in placed)
    max_py = max(p.y2 for p in placed)
    actual_env = BuildableBounds(
        x=round(min_px, 4),
        y=round(min_py, 4),
        width=round(max_px - min_px, 4),
        height=round(max_py - min_py, 4),
    )

    walls = _build_walls(placed, actual_env, ext_thickness_ft, int_thickness_ft, floor=floor_idx)
    doors, windows, final_edges = _place_connections_and_prune(
        placed,
        actual_env,
        planned_edges,
        high_daylight=high_daylight,
        open_flow=open_flow,
    )
    if is_upper_floor:
        doors = [d.model_copy(update={"floor": floor_idx}) for d in doors if not d.is_main_entrance]
    else:
        doors = [d.model_copy(update={"floor": floor_idx}) for d in doors]
    windows = [win.model_copy(update={"floor": floor_idx}) for win in windows]

    # Keep compiler-unused mid vars tidy
    _ = (cx_mid, cy_mid)

    status_name = "OPTIMAL" if status == cp_model.OPTIMAL else "FEASIBLE"
    notes.append(f"OR-Tools CP-SAT ({status_name}, {solver.WallTime():.2f}s): exact non-overlap, service caps & aspect bounds enforced.")
    return FloorPlanLayout(
        plot_width_ft=brief.plot_width_ft,
        plot_length_ft=brief.plot_length_ft,
        facing=brief.facing,
        floors=1,
        ceiling_height_ft=ceiling_height_ft,
        setbacks=setbacks,
        buildable=buildable,
        footprint=actual_env,
        solver_name=f"ortools_cpsat_v{variant}",
        rooms=placed,
        walls=walls,
        doors=doors,
        windows=windows,
        connections=final_edges,
        compass_north_angle_deg=compass_north_angle_deg(brief.facing),
        notes=notes,
    )
