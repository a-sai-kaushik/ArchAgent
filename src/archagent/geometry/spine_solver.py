"""Multi-topology staggered Spine-BSP & Open-Hub (no-hallway) architectural layout solver."""

from __future__ import annotations

import math

from archagent.geometry.connectivity import (
    build_adjacency_graph,
    door_graph_bfs_reachability,
    shared_edge_segment,
)
from archagent.schemas import (
    ArchitecturalBrief,
    BuildableBounds,
    ConnectionEdge,
    Direction,
    DoorOpening,
    FloorPlanLayout,
    PlacedRoom,
    RoomSpec,
    Setbacks,
    WallSegment,
    WindowOpening,
    ZoneBand,
    ZoningPlan,
)
from archagent.standards import (
    COMMON_TOILET_TOKENS,
    EXTERIOR_WALL_THICKNESS_FT,
    INTERIOR_WALL_THICKNESS_FT,
    MAIN_DOOR_MAX_FT,
    MAIN_DOOR_MIN_FT,
    NORTH_ANGLE_CW_DEG,
    SINGLE_DOOR_TYPES,
    SNAP_FT,
    STANDARD_DOOR_FT,
    WET_DOOR_FT,
    WINDOW_HEIGHT_DAYLIGHT_FT,
    WINDOW_HEIGHT_STANDARD_FT,
    WINDOW_HEIGHT_VENT_FT,
    WINDOW_SILL_DAYLIGHT_FT,
    WINDOW_SILL_STANDARD_FT,
    WINDOW_SILL_VENT_FT,
)

_SINGLE_DOOR_TYPES = SINGLE_DOOR_TYPES


def compass_north_angle_deg(facing: Direction) -> float:
    return NORTH_ANGLE_CW_DEG.get(facing, 180.0)


def _snap(val: float, step: float = SNAP_FT) -> float:
    return round(round(val / step) * step, 4)


def _partition_exact(total: float, weights: list[float], mins: list[float] | None = None) -> list[float]:
    n = len(weights)
    if n == 0:
        return []
    if n == 1:
        return [round(total, 4)]

    safe_w = [max(0.1, float(w)) for w in weights]
    min_vals = [max(2.5, float(m)) for m in mins] if mins else [2.5] * n
    sum_min = sum(min_vals)
    if sum_min >= total * 0.96:
        scale = (total * 0.96) / max(sum_min, 1e-6)
        min_vals = [m * scale for m in min_vals]

    fixed = [False] * n
    result = [0.0] * n
    remaining = total
    while True:
        free = [i for i in range(n) if not fixed[i]]
        if not free:
            break
        free_w = sum(safe_w[i] for i in free)
        clamped = False
        for i in free:
            alloc = remaining * (safe_w[i] / free_w)
            if alloc < min_vals[i]:
                result[i] = min_vals[i]
                remaining -= min_vals[i]
                fixed[i] = True
                clamped = True
        if not clamped:
            for i in free:
                result[i] = remaining * (safe_w[i] / free_w)
            break

    out: list[float] = []
    acc = 0.0
    for i in range(n - 1):
        v = max(SNAP_FT, _snap(result[i]))
        max_allow = total - acc - SNAP_FT * (n - 1 - i)
        v = round(min(v, max_allow), 4)
        out.append(v)
        acc += v
    out.append(round(total - acc, 4))
    return out


def _compute_human_scale_footprint(
    rooms: list[RoomSpec],
    buildable: BuildableBounds,
    cap_human_scale: bool = True,
    allow_hallway: bool = True,
    variant: int = 0,
    target_total_sqft: float | None = None,
    style_scale: float = 1.0,
) -> tuple[BuildableBounds, list[str]]:
    notes: list[str] = []
    if not cap_human_scale and target_total_sqft is None:
        return buildable, notes

    desired_rooms_area = sum(
        min(r.target_area_sqft, r.max_area_sqft) if r.max_area_sqft else r.target_area_sqft
        for r in rooms
    )
    has_beds = any(r.room_type in {"bedroom", "master_bedroom"} for r in rooms)
    mult = (1.16 if allow_hallway else 1.06) if has_beds else 1.04
    target_enclosed = desired_rooms_area * mult * style_scale

    if target_total_sqft is not None:
        if target_total_sqft > buildable.area_sqft + 1.0:
            notes.append(
                f"Maximum legal buildable area is {buildable.area_sqft:.0f} sq.ft — "
                f"cannot build more than this (requested {target_total_sqft:.0f} sq.ft)."
            )
            return buildable, notes
        target_enclosed = max(target_total_sqft, desired_rooms_area * 0.85)
    elif buildable.area_sqft <= target_enclosed * 1.18:
        return buildable, notes

    # Vary house silhouette slightly by topology variant!
    target_ratio = 1.16 if variant == 2 else (0.90 if variant == 3 else 1.04)
    ratio = min(1.22, max(0.82, target_ratio))
    ideal_w = math.sqrt(target_enclosed * ratio)
    ideal_h = target_enclosed / max(ideal_w, 1.0)

    fw = _snap(min(buildable.width, max(26.0 if has_beds else 16.0, ideal_w)))
    fh = _snap(min(buildable.height, max(26.0 if has_beds else 18.0, ideal_h)))
    if fw * fh < target_enclosed * 0.94:
        grow = math.sqrt((target_enclosed * 0.98) / max(fw * fh, 1.0))
        fw = _snap(min(buildable.width, fw * grow))
        fh = _snap(min(buildable.height, fh * grow))

    # Center horizontally; on roomy plots, center slightly forward for front + rear gardens!
    fx = round(buildable.x + _snap((buildable.width - fw) / 2.0), 4)
    spare_y = buildable.height - fh
    fy = round(buildable.y + _snap(spare_y * (0.35 if variant in {1, 2} else 0.15)), 4)
    garden_area = buildable.area_sqft - (fw * fh)
    if garden_area > 80.0:
        notes.append(
            f"Human-scale envelope applied ({fw:.1f}x{fh:.1f} ft = {fw*fh:.0f} sq.ft); "
            f"remaining {garden_area:.0f} sq.ft preserved as Open Garden / Courtyard."
        )
    return BuildableBounds(x=fx, y=fy, width=round(fw, 4), height=round(fh, 4)), notes


def _build_walls(
    rooms: list[PlacedRoom],
    envelope: BuildableBounds,
    ext_thickness: float,
    int_thickness: float,
    floor: int = 0,
) -> list[WallSegment]:
    tol = 0.05
    walls: list[WallSegment] = []
    seen: set[tuple[float, float, float, float]] = set()
    counter = 1
    ex1, ey1 = envelope.x, envelope.y
    ex2, ey2 = envelope.x + envelope.width, envelope.y + envelope.height

    def add_seg(x1: float, y1: float, x2: float, y2: float) -> None:
        nonlocal counter
        if (x2 < x1) or (abs(x2 - x1) < 1e-4 and y2 < y1):
            x1, y1, x2, y2 = x2, y2, x1, y1
        key = (round(x1, 2), round(y1, 2), round(x2, 2), round(y2, 2))
        if key in seen:
            return
        seen.add(key)
        is_ext = (
            (abs(x1 - x2) < tol and (abs(x1 - ex1) < tol or abs(x1 - ex2) < tol))
            or (abs(y1 - y2) < tol and (abs(y1 - ey1) < tol or abs(y1 - ey2) < tol))
        )
        walls.append(
            WallSegment(
                id=f"w_{floor}_{counter}",
                floor=floor,
                x1=round(x1, 4),
                y1=round(y1, 4),
                x2=round(x2, 4),
                y2=round(y2, 4),
                thickness_ft=ext_thickness if is_ext else int_thickness,
                is_exterior=is_ext,
            )
        )
        counter += 1

    add_seg(ex1, ey1, ex2, ey1)
    add_seg(ex1, ey2, ex2, ey2)
    add_seg(ex1, ey1, ex1, ey2)
    add_seg(ex2, ey1, ex2, ey2)
    for r in rooms:
        add_seg(r.x, r.y, r.x2, r.y)
        add_seg(r.x, r.y2, r.x2, r.y2)
        add_seg(r.x, r.y, r.x, r.y2)
        add_seg(r.x2, r.y, r.x2, r.y2)
    return walls


def _place_rect(
    spec: RoomSpec,
    x: float,
    y: float,
    w: float,
    h: float,
    zone: ZoneBand,
    is_attached_to: str | None = None,
    is_circulation: bool = False,
    is_auto_inserted: bool = False,
) -> PlacedRoom:
    return PlacedRoom(
        id=spec.id,
        name=spec.name,
        room_type=spec.room_type,
        floor=spec.floor,
        zone=zone,
        x=round(x, 4),
        y=round(y, 4),
        width=round(max(1.5, w), 4),
        height=round(max(1.5, h), 4),
        is_attached_to=is_attached_to,
        is_circulation=is_circulation,
        is_auto_inserted=is_auto_inserted,
    )


def _carve_attached_bath_compact(
    parent: PlacedRoom,
    bath_spec: RoomSpec,
    exterior_side: str = "top",
) -> tuple[PlacedRoom, PlacedRoom]:
    max_area = min(bath_spec.max_area_sqft or 56.0, 56.0)
    if exterior_side == "top" and parent.width <= 12.5:
        ch = _snap(min(5.0, max(4.0, max_area / max(parent.width, 4.0)), parent.height * 0.34))
        if parent.height - ch < 9.0 and parent.height > 12.5:
            ch = _snap(parent.height - 9.0)
        ph = round(parent.height - ch, 4)
        bath = _place_rect(bath_spec, parent.x, parent.y + ph, parent.width, ch, parent.zone, is_attached_to=parent.id)
        return parent.model_copy(update={"height": ph}), bath

    side = exterior_side if exterior_side in {"left", "right"} else "right"
    cw = _snap(min(5.5, max(4.25, max_area / max(parent.height, 4.0)), parent.width * 0.35))
    if parent.width - cw < 9.5 and parent.width > 13.75:
        cw = _snap(parent.width - 9.5)
    pw = round(parent.width - cw, 4)
    if side == "left":
        bath = _place_rect(bath_spec, parent.x, parent.y, cw, parent.height, parent.zone, is_attached_to=parent.id)
        return parent.model_copy(update={"x": round(parent.x + cw, 4), "width": pw}), bath
    bath = _place_rect(bath_spec, parent.x + pw, parent.y, cw, parent.height, parent.zone, is_attached_to=parent.id)
    return parent.model_copy(update={"width": pw}), bath


def _pack_horizontal_row(
    specs: list[RoomSpec],
    x0: float,
    y0: float,
    total_w: float,
    total_h: float,
    zone_prefix: str,
    weight_map: dict[str, float],
) -> list[PlacedRoom]:
    if not specs:
        return []
    weights = [weight_map.get(s.id, s.target_area_sqft) for s in specs]
    mins = [max(3.75, s.min_width_ft * 0.85) for s in specs]
    widths = _partition_exact(total_w, weights, mins)
    cols = ("left", "center", "right")
    out: list[PlacedRoom] = []
    cx = x0
    for idx, (spec, w) in enumerate(zip(specs, widths, strict=False)):
        col = cols[min(idx, 2)] if len(specs) > 1 else "center"
        out.append(_place_rect(spec, cx, y0, w, total_h, f"{zone_prefix}_{col}"))  # type: ignore[arg-type]
        cx += w
    return out


def _pack_vertical_wing(
    specs: list[RoomSpec],
    x0: float,
    y0: float,
    total_w: float,
    total_h: float,
    zone_str: ZoneBand,
    weight_map: dict[str, float],
    attached_map: dict[str, RoomSpec],
    bath_side: str = "top",
) -> list[PlacedRoom]:
    if not specs:
        return []
    weights: list[float] = []
    mins: list[float] = []
    for s in specs:
        w = weight_map.get(s.id, s.target_area_sqft)
        if s.id in attached_map:
            w += min(attached_map[s.id].target_area_sqft, 44.0)
        if s.room_type in {"toilet", "bathroom"}:
            max_h = min(5.5, (s.max_area_sqft or 54.0) / max(total_w, 4.0))
            mins.append(max(3.75, min(max_h, 4.5)))
            weights.append(min(w, total_w * max_h * 0.95))
        else:
            min_h = max(9.5 if s.room_type == "master_bedroom" else 8.5, s.min_width_ft * 0.85)
            if s.id in attached_map and bath_side == "top":
                min_h += 4.25
            mins.append(min_h)
            weights.append(w)

    heights = _partition_exact(total_h, weights, mins)

    toilet_idxs = [i for i, s in enumerate(specs) if s.room_type in {"toilet", "bathroom"}]
    non_toilet_idxs = [i for i, s in enumerate(specs) if s.room_type not in {"toilet", "bathroom"}]
    if toilet_idxs and non_toilet_idxs:
        for ti in toilet_idxs:
            cap_a = specs[ti].max_area_sqft or 54.0
            max_h = max(3.75, _snap(cap_a / max(total_w, 4.0)))
            if heights[ti] > max_h:
                excess = heights[ti] - max_h
                heights[ti] = round(max_h, 4)
                share = excess / len(non_toilet_idxs)
                for nti in non_toilet_idxs:
                    heights[nti] = round(heights[nti] + share, 4)
        diff = round(total_h - sum(heights), 4)
        heights[non_toilet_idxs[-1]] = round(heights[non_toilet_idxs[-1]] + diff, 4)

    placed: list[PlacedRoom] = []
    cy = y0
    for spec, h in zip(specs, heights, strict=False):
        room = _place_rect(spec, x0, cy, total_w, h, zone_str)
        if spec.id in attached_map:
            room, bath = _carve_attached_bath_compact(room, attached_map[spec.id], exterior_side=bath_side)
            placed.append(room)
            placed.append(bath)
        else:
            placed.append(room)
        cy += h
    return placed


def _place_connections_and_prune(
    rooms: list[PlacedRoom],
    envelope: BuildableBounds,
    planned_connections: list[ConnectionEdge],
    high_daylight: bool = False,
    open_flow: bool = False,
) -> tuple[list[DoorOpening], list[WindowOpening], list[ConnectionEdge]]:
    by_id = {r.id: r for r in rooms}
    adj_graph = build_adjacency_graph(rooms)
    doors: list[DoorOpening] = []
    used_pairs: set[tuple[str, str]] = set()
    active_edges: list[ConnectionEdge] = []
    door_idx = 1

    entry_doors: dict[str, int] = {r.id: 0 for r in rooms}
    total_doors: dict[str, int] = {r.id: 0 for r in rooms}

    def can_add_door(ra: PlacedRoom, rb: PlacedRoom, is_arch: bool, is_attached: bool) -> bool:
        if is_arch or is_attached:
            return True
        for r in (ra, rb):
            if r.room_type in _SINGLE_DOOR_TYPES and total_doors[r.id] >= 1:
                return False
            if r.room_type in {"bedroom", "master_bedroom"} and entry_doors[r.id] >= 1:
                return False
            if r.room_type == "kitchen" and total_doors[r.id] >= 2:
                return False
            if r.room_type == "utility" and total_doors[r.id] >= 1:
                return False
        return True

    def add_opening(ra_id: str, rb_id: str, ctype: str) -> bool:
        nonlocal door_idx
        if ra_id not in by_id or rb_id not in by_id or ra_id == rb_id:
            return False
        pair = (min(ra_id, rb_id), max(ra_id, rb_id))
        if pair in used_pairs:
            return True
        ra, rb = by_id[ra_id], by_id[rb_id]
        seg, length = shared_edge_segment(ra, rb)
        if seg is None or length < 2.25:
            return False
        is_arch = ctype == "open_arch"
        is_attached = ctype == "attached_door" or ra.is_attached_to == rb.id or rb.is_attached_to == ra.id
        if not can_add_door(ra, rb, is_arch, is_attached):
            return False

        coords = list(seg.coords)
        is_horiz = abs(coords[0][1] - coords[1][1]) < 1e-3
        # Position staircase entry at the LOWER landing on ground floor and UPPER landing on upper floors
        # so the rising stair flight NEVER blocks the stairwell doorway!
        is_stair_link = ra.room_type == "staircase" or rb.room_type == "staircase"
        if is_stair_link and length >= 6.0:
            stair_r = ra if ra.room_type == "staircase" else rb
            offset_ft = 2.0
            frac = (offset_ft / length) if stair_r.floor == 0 else ((length - offset_ft) / length)
            frac = min(0.85, max(0.15, frac))
            mid = seg.interpolate(frac, normalized=True)
        else:
            mid = seg.interpolate(0.5, normalized=True)
        if is_arch:
            span_factor = 0.72 if open_flow else 0.55
            width = min(max(3.5, length * span_factor), max(3.0, length - (0.75 if open_flow else 1.25)))
            otype = "open_arch"
        else:
            is_wet = ra.room_type in {"toilet", "bathroom"} or rb.room_type in {"toilet", "bathroom"}
            width = WET_DOOR_FT if is_wet else STANDARD_DOOR_FT
            width = min(width, max(2.25, length - 0.5))
            otype = "door"

        # Compute swing direction so doors ALWAYS open inward into the private room
        # (toilet/bath > bedroom > pooja/study/utility) and NEVER into a hallway/passage!
        swing_priority = {
            "toilet": 5,
            "bathroom": 5,
            "pooja": 4,
            "utility": 4,
            "study": 4,
            "master_bedroom": 3,
            "bedroom": 3,
            "kitchen": 2,
            "parking": 2,
            "balcony": 2,
            "dining": 1,
            "living": 1,
            "foyer": 1,
            "corridor": 0,
        }
        target_room = ra if swing_priority.get(ra.room_type, 2) >= swing_priority.get(rb.room_type, 2) else rb
        if is_horiz:
            swing_sign = 1 if target_room.cy >= mid.y else -1
        else:
            swing_sign = 1 if target_room.cx >= mid.x else -1

        doors.append(
            DoorOpening(
                id=f"d_0_{door_idx}",
                floor=0,
                room_a=ra_id,
                room_b=rb_id,
                x=round(mid.x, 4),
                y=round(mid.y, 4),
                width_ft=round(width, 2),
                orientation="horizontal" if is_horiz else "vertical",
                is_main_entrance=False,
                opening_type=otype,  # type: ignore[arg-type]
                swing_sign=swing_sign,
            )
        )
        used_pairs.add(pair)
        active_edges.append(ConnectionEdge(from_room=ra_id, to_room=rb_id, connection_type=ctype))  # type: ignore[arg-type]
        if not is_arch:
            total_doors[ra_id] += 1
            total_doors[rb_id] += 1
            if not is_attached:
                entry_doors[ra_id] += 1
                entry_doors[rb_id] += 1
        door_idx += 1
        return True

    # Main entrance on front exterior wall of foyer/living
    entry_room = next((r for r in rooms if r.room_type == "foyer"), None) or next(
        (r for r in rooms if r.room_type == "living"), None
    ) or rooms[0]
    dw = min(MAIN_DOOR_MAX_FT, max(MAIN_DOOR_MIN_FT, entry_room.width * 0.28))
    doors.append(
        DoorOpening(
            id="d_main_0",
            floor=0,
            room_a=entry_room.id,
            room_b=None,
            x=round(entry_room.cx, 4),
            y=round(entry_room.y, 4),
            width_ft=round(dw, 2),
            orientation="horizontal",
            is_main_entrance=True,
            opening_type="main_entry",
            swing_sign=1,
        )
    )
    active_edges.append(ConnectionEdge(from_room="EXTERIOR", to_room=entry_room.id, connection_type="main_entry"))

    # Wide exterior driveway / garage gate for every Car Parking bay (enter directly from outside road!)
    tol_ext = 0.25
    for pk in rooms:
        if pk.room_type != "parking":
            continue
        if abs(pk.y - envelope.y) <= tol_ext:
            gate_w = round(max(6.0, min(11.5, pk.width - 1.0)), 2)
            doors.append(
                DoorOpening(
                    id=f"d_garage_{pk.id}",
                    floor=pk.floor,
                    room_a=pk.id,
                    room_b=None,
                    x=round(pk.cx, 4),
                    y=round(pk.y, 4),
                    width_ft=gate_w,
                    orientation="horizontal",
                    is_main_entrance=False,
                    opening_type="open_arch",
                    swing_sign=1,
                )
            )
            active_edges.append(ConnectionEdge(from_room="EXTERIOR", to_room=pk.id, connection_type="open_arch"))
        elif abs(pk.x - envelope.x) <= tol_ext:
            gate_w = round(max(6.0, min(11.5, pk.height - 1.0)), 2)
            doors.append(
                DoorOpening(
                    id=f"d_garage_{pk.id}",
                    floor=pk.floor,
                    room_a=pk.id,
                    room_b=None,
                    x=round(pk.x, 4),
                    y=round(pk.cy, 4),
                    width_ft=gate_w,
                    orientation="vertical",
                    is_main_entrance=False,
                    opening_type="open_arch",
                    swing_sign=1,
                )
            )
            active_edges.append(ConnectionEdge(from_room="EXTERIOR", to_room=pk.id, connection_type="open_arch"))
        elif abs(pk.x2 - (envelope.x + envelope.width)) <= tol_ext:
            gate_w = round(max(6.0, min(11.5, pk.height - 1.0)), 2)
            doors.append(
                DoorOpening(
                    id=f"d_garage_{pk.id}",
                    floor=pk.floor,
                    room_a=pk.id,
                    room_b=None,
                    x=round(pk.x2, 4),
                    y=round(pk.cy, 4),
                    width_ft=gate_w,
                    orientation="vertical",
                    is_main_entrance=False,
                    opening_type="open_arch",
                    swing_sign=-1,
                )
            )
            active_edges.append(ConnectionEdge(from_room="EXTERIOR", to_room=pk.id, connection_type="open_arch"))

    for edge in planned_connections:
        if edge.connection_type == "main_entry" or edge.from_room == "EXTERIOR":
            continue
        add_opening(edge.from_room, edge.to_room, edge.connection_type)

    # Guarantee actual-door BFS reachability without violating privacy or door limits
    for _pass in range(3):
        reach, unreach, _viol = door_graph_bfs_reachability(rooms, doors, entry_room.id)
        if not unreach:
            break
        reach_set = set(reach)
        progressed = False
        for uid in unreach:
            u_room = by_id[uid]
            candidates = sorted(
                adj_graph.get(uid, []),
                key=lambda item: (
                    0 if by_id[item[0]].room_type == "corridor" else
                    1 if by_id[item[0]].room_type == "dining" else
                    2 if by_id[item[0]].room_type == "living" else
                    3 if by_id[item[0]].room_type == "foyer" else
                    4 if (u_room.room_type == "utility" and by_id[item[0]].room_type == "kitchen") else
                    5 if (u_room.is_attached_to == item[0]) else 9,
                    -item[1],
                ),
            )
            for nid, _len, _seg in candidates:
                if nid not in reach_set:
                    continue
                n_room = by_id[nid]
                ctype = (
                    "attached_door" if u_room.is_attached_to == nid else
                    "open_arch" if {u_room.room_type, n_room.room_type} <= {"living", "dining", "kitchen", "corridor", "foyer"} else
                    "door"
                )
                if add_opening(nid, uid, ctype):
                    reach_set.add(uid)
                    progressed = True
                    break
        if not progressed:
            break

    windows: list[WindowOpening] = []
    win_idx = 1
    tol = 0.08
    ex1, ey1 = envelope.x, envelope.y
    ex2, ey2 = envelope.x + envelope.width, envelope.y + envelope.height

    def collides_with_door(wx: float, wy: float, orient: str, wlen: float) -> bool:
        for d in doors:
            if d.orientation != orient:
                continue
            if orient == "horizontal" and abs(d.y - wy) < 0.25 and abs(d.x - wx) < (wlen + d.width_ft) * 0.55:
                return True
            if orient == "vertical" and abs(d.x - wx) < 0.25 and abs(d.y - wy) < (wlen + d.width_ft) * 0.55:
                return True
        return False

    for r in rooms:
        if r.room_type in {"parking", "corridor", "courtyard"}:
            continue
        if "terrace" in r.id.lower() or "terrace" in r.name.lower():
            continue
        is_vent = r.room_type in {"toilet", "bathroom", "utility", "pooja"}
        base_win_cap = 6.0 if high_daylight else 5.0
        base_win_ratio = 0.52 if high_daylight else 0.40
        w_len = 2.0 if is_vent else min(base_win_cap, max(2.75, min(r.width, r.height) * base_win_ratio))
        sill = WINDOW_SILL_VENT_FT if is_vent else (WINDOW_SILL_DAYLIGHT_FT if high_daylight else WINDOW_SILL_STANDARD_FT)
        w_ht = WINDOW_HEIGHT_VENT_FT if is_vent else (WINDOW_HEIGHT_DAYLIGHT_FT if high_daylight else WINDOW_HEIGHT_STANDARD_FT)

        sides: list[tuple[float, float, str, float]] = []
        if abs(r.y2 - ey2) < tol and r.width >= w_len + 1.0:
            sides.append((r.cx, ey2, "horizontal", r.width))
        if abs(r.x - ex1) < tol and r.height >= w_len + 1.0:
            sides.append((ex1, r.cy, "vertical", r.height))
        if abs(r.x2 - ex2) < tol and r.height >= w_len + 1.0:
            sides.append((ex2, r.cy, "vertical", r.height))
        if abs(r.y - ey1) < tol and r.width >= w_len + 1.0 and r.id != entry_room.id:
            sides.append((r.cx, ey1, "horizontal", r.width))

        max_w = 1 if is_vent else (2 if high_daylight else (1 if r.room_type in {"kitchen", "dining"} else 2))
        added = 0
        for wx, wy, orient, span in sides:
            if added >= max_w:
                break
            final_w = round(min(w_len, max(1.75, span - 1.5)), 2)
            if collides_with_door(wx, wy, orient, final_w):
                continue
            windows.append(
                WindowOpening(
                    id=f"win_0_{win_idx}",
                    floor=0,
                    room_id=r.id,
                    x=round(wx, 4),
                    y=round(wy, 4),
                    width_ft=final_w,
                    sill_height_ft=sill,
                    height_ft=w_ht,
                    orientation=orient,  # type: ignore[arg-type]
                )
            )
            win_idx += 1
            added += 1

    return doors, windows, active_edges


def _wing_min_height(
    specs: list[RoomSpec],
    attached_map: dict[str, RoomSpec],
    wing_width: float,
) -> float:
    """Compute realistic minimum vertical stack height so wings never crush bedrooms."""
    total = 0.0
    for s in specs:
        if s.room_type in {"master_bedroom", "bedroom"}:
            h = 9.5 if s.room_type == "master_bedroom" else 9.0
            if s.id in attached_map and wing_width <= 12.5:
                h += 4.25  # top-carved attached bath consumes height
            total += h
        elif s.room_type in {"toilet", "bathroom", "utility", "pooja"}:
            total += 4.0
        elif s.room_type == "kitchen":
            total += 6.5
        elif s.room_type in {"study", "courtyard"}:
            total += 7.5
        else:
            total += max(6.0, s.min_width_ft * 0.85)
    return round(max(11.5, total), 2)


def _solve_open_hub_no_hallway(
    envelope: BuildableBounds,
    rooms: list[RoomSpec],
    weight_map: dict[str, float],
    attached_map: dict[str, RoomSpec],
    unattached_toilets: list[RoomSpec],
    variant: int,
    pos_hints: dict[str, str] | None = None,
    buildable: BuildableBounds | None = None,
) -> tuple[list[PlacedRoom], list[ConnectionEdge], str, BuildableBounds]:
    """Open-Hub architecture with ZERO hallway — central Living/Dining directly feeds all rooms."""
    hints = pos_hints or {}
    beds = sorted(
        [r for r in rooms if r.room_type in {"master_bedroom", "bedroom"}],
        key=lambda b: (0 if b.room_type == "master_bedroom" else 1, b.id),
    )
    living = next((r for r in rooms if r.room_type == "living"), None)
    dining = next((r for r in rooms if r.room_type == "dining"), None)
    kitchen = next((r for r in rooms if r.room_type == "kitchen"), None)
    utility = next((r for r in rooms if r.room_type == "utility"), None)
    foyer = next((r for r in rooms if r.room_type == "foyer"), None)
    pooja = next((r for r in rooms if r.room_type == "pooja"), None)
    parking = next((r for r in rooms if r.room_type == "parking"), None)
    balcony = next((r for r in rooms if r.room_type == "balcony"), None)
    courtyard = next((r for r in rooms if r.room_type == "courtyard"), None)
    study = next((r for r in rooms if r.room_type == "study"), None)

    placed: list[PlacedRoom] = []
    edges: list[ConnectionEdge] = []

    def add_e(a: str, b: str, ctype: str = "door") -> None:
        edges.append(ConnectionEdge(from_room=a, to_room=b, connection_type=ctype))  # type: ignore[arg-type]

    # Split-wing Open-Hub (NO hallway):
    # Front band: Living (wide) + optional Parking/Pooja/Foyer/Balcony (flipped by variant!)
    # Rear band: Left [Bed/Bath] | Central Hub [Dining or Living extension] | Right [Master/Kitchen]
    cx, cy, cw, ch = envelope.x, envelope.y, envelope.width, envelope.height

    if dining is not None:
        # Opposite wings flanking a generous central Dining Hub (0 hallway!)
        # Mirror left/right wings and front band by variant so every prompt feels distinct.
        front_specs = [x for x in (balcony, foyer, living, pooja, parking) if x is not None]
        if variant in {1, 2}:
            front_specs = list(reversed(front_specs))

        left_specs: list[RoomSpec] = []
        right_specs: list[RoomSpec] = []
        if len(beds) == 1:
            left_specs.extend(unattached_toilets)
            if kitchen:
                left_specs.append(kitchen)
            right_specs.append(beds[0])
        else:
            right_specs.append(beds[0])
            for idx, b in enumerate(beds[1:]):
                (left_specs if idx % 2 == 0 else right_specs).append(b)
            for t in unattached_toilets:
                left_specs.insert(0, t)
        if kitchen:
            (left_specs if variant % 2 == 0 else right_specs).insert(0, kitchen)
        if utility and kitchen:
            (left_specs if variant % 2 == 0 else right_specs).insert(0, utility)
        if courtyard:
            right_specs.append(courtyard)
        if study:
            left_specs.append(study)
        if variant in {1, 3}:
            left_specs, right_specs = right_specs, left_specs

        # Honor explicit compass left/right position hints identically to Spine-BSP branches.
        kitchen_side = "left" if (kitchen and any(s.id == kitchen.id for s in left_specs)) else "right"
        master_side = "left" if (beds and any(s.id == beds[0].id for s in left_specs)) else "right"
        if (hints.get("kitchen") in {"left", "right"} and hints.get("kitchen") != kitchen_side) or (
            hints.get("master_bedroom") in {"left", "right"} and hints.get("master_bedroom") != master_side
        ):
            left_specs, right_specs = right_specs, left_specs

        # Ensure wing height/width can hold stacked rooms + compact attached baths without crushing bedrooms.
        est_wing_w = (cw - 8.5) / 2.0
        if buildable is not None and attached_map and est_wing_w <= 13.0 and buildable.width > cw:
            new_cw = _snap(min(buildable.width, max(cw, 35.5)))
            cx = round(buildable.x + _snap((buildable.width - new_cw) / 2.0), 4)
            cw = new_cw
            est_wing_w = (cw - 8.5) / 2.0
        min_front_d = 10.0
        min_rear_d = max(
            _wing_min_height(left_specs, attached_map, est_wing_w - 0.75),
            _wing_min_height(right_specs, attached_map, est_wing_w - 0.75),
        )
        if buildable is not None and ch < min_front_d + min_rear_d and buildable.height > ch:
            new_ch = _snap(min(buildable.height, min_front_d + min_rear_d + 1.0))
            cy = round(min(cy, buildable.y + buildable.height - new_ch), 4)
            ch = new_ch
        envelope = BuildableBounds(x=cx, y=cy, width=round(cw, 4), height=round(ch, 4))

        front_h, rear_h = _partition_exact(ch, [1.0, max(1.5, min_rear_d / 9.5)], [min_front_d, min_rear_d])
        placed.extend(_pack_horizontal_row(front_specs, cx, cy, cw, front_h, "front", weight_map))

        left_w, mid_w, right_w = _partition_exact(cw, [1.05, 0.82, 1.05], [10.0, 8.5, 10.0])
        hub_placed = _place_rect(dining, cx + left_w, cy + front_h, mid_w, rear_h, "mid_center")
        placed.append(hub_placed)
        placed.extend(
            _pack_vertical_wing(
                left_specs, cx, cy + front_h, left_w, rear_h, "back_left", weight_map, attached_map,
                bath_side="left" if left_w > 12.5 else "top",
            )
        )
        placed.extend(
            _pack_vertical_wing(
                right_specs, cx + left_w + mid_w, cy + front_h, right_w, rear_h, "back_right", weight_map, attached_map,
                bath_side="right" if right_w > 12.5 else "top",
            )
        )
        if living:
            add_e(living.id, hub_placed.id, "open_arch")
        if kitchen:
            add_e(hub_placed.id, kitchen.id, "open_arch")
        if utility and kitchen:
            add_e(kitchen.id, utility.id, "door")
        for b in beds:
            add_e(hub_placed.id, b.id, "door")
        for t in unattached_toilets:
            add_e(hub_placed.id, t.id, "door")
        for pid, bs in attached_map.items():
            add_e(pid, bs.id, "attached_door")
        label = f"Open-Hub Wing Layout v{variant} (NO hallway — central Dining directly serves every room with 1 door)."
    else:
        # Variant 1/3 (or no Dining): Direct Wide Living Hub touching every Bedroom + Bath + Kitchen!
        # Front: Kitchen/Living (flipped left/right by variant) -> Rear: Bedrooms + Common Bath directly off Living!
        front_specs = [x for x in (utility, kitchen, foyer, living, balcony, pooja, parking) if x is not None]
        if variant == 1:
            front_specs = list(reversed(front_specs))
        if hints.get("kitchen") == "right" and kitchen is not None:
            k_pos = next((i for i, s in enumerate(front_specs) if s.id == kitchen.id), 0)
            if k_pos < len(front_specs) / 2:
                front_specs = list(reversed(front_specs))
        elif hints.get("kitchen") == "left" and kitchen is not None:
            k_pos = next((i for i, s in enumerate(front_specs) if s.id == kitchen.id), 0)
            if k_pos >= len(front_specs) / 2:
                front_specs = list(reversed(front_specs))
        front_h, rear_h = _partition_exact(ch, [1.05, 1.15], [10.5, 11.5])
        placed.extend(_pack_horizontal_row(front_specs, cx, cy, cw, front_h, "front", weight_map))

        # Place Dining right next to Kitchen if dining exists
        rear_specs: list[RoomSpec] = []
        if dining:
            rear_specs.append(dining)
        rear_specs.extend(unattached_toilets)
        rear_specs.extend(beds)
        if variant == 3:
            rear_specs = list(reversed(rear_specs))
        if beds and hints.get("master_bedroom") in {"left", "right"}:
            m_pos = next((i for i, s in enumerate(rear_specs) if s.id == beds[0].id), 0)
            want_left = hints.get("master_bedroom") == "left"
            if (want_left and m_pos >= len(rear_specs) / 2) or (not want_left and m_pos < len(rear_specs) / 2):
                rear_specs = list(reversed(rear_specs))
        if study:
            rear_specs.append(study)
        if courtyard:
            rear_specs.append(courtyard)

        # Horizontal row across rear -> EVERY room touches the wide Living room wall directly (1 door each, ZERO hallway!)
        widths = _partition_exact(
            cw,
            [
                min(r.target_area_sqft, r.max_area_sqft or 999.0)
                if r.room_type != "toilet"
                else 42.0
                for r in rear_specs
            ],
            [4.5 if r.room_type in {"toilet", "bathroom"} else 9.0 for r in rear_specs],
        )
        # Keep Common Toilet compact horizontally (max 5.5 ft wide)
        t_idxs = [i for i, r in enumerate(rear_specs) if r.room_type in {"toilet", "bathroom"}]
        nt_idxs = [i for i, r in enumerate(rear_specs) if r.room_type not in {"toilet", "bathroom"}]
        if t_idxs and nt_idxs:
            for ti in t_idxs:
                max_tw = min(5.5, _snap((rear_specs[ti].max_area_sqft or 56.0) / max(rear_h, 4.0)))
                if widths[ti] > max(4.25, max_tw):
                    excess = widths[ti] - max(4.25, max_tw)
                    widths[ti] = round(max(4.25, max_tw), 4)
                    share = excess / len(nt_idxs)
                    for nti in nt_idxs:
                        widths[nti] = round(widths[nti] + share, 4)
            diff = round(cw - sum(widths), 4)
            widths[nt_idxs[-1]] = round(widths[nt_idxs[-1]] + diff, 4)

        rx = cx
        for spec, w in zip(rear_specs, widths, strict=False):
            rm = _place_rect(spec, rx, cy + front_h, w, rear_h, "back_center")
            if spec.id in attached_map:
                rm, bath = _carve_attached_bath_compact(rm, attached_map[spec.id], exterior_side="top")
                placed.append(rm)
                placed.append(bath)
            else:
                placed.append(rm)
            rx += w

        hub = living or dining
        if hub and kitchen:
            add_e(hub.id, kitchen.id, "open_arch")
        if hub and dining:
            add_e(hub.id, dining.id, "open_arch")
        if utility and kitchen:
            add_e(kitchen.id, utility.id, "door")
        for b in beds:
            if hub:
                add_e(hub.id, b.id, "door")
        for t in unattached_toilets:
            if hub:
                add_e(hub.id, t.id, "door")
        for pid, bs in attached_map.items():
            add_e(pid, bs.id, "attached_door")
        label = "Direct-Access Open Layout (NO hallway — wide Living Hub feeds every bedroom & bath with 1 door)."

    if foyer and living:
        add_e(foyer.id, living.id, "open_arch")
    if parking and (foyer or living):
        add_e(parking.id, (foyer or living).id, "door")  # type: ignore[union-attr]
    if balcony and living:
        add_e(living.id, balcony.id, "door")
    if pooja and living:
        add_e(living.id, pooja.id, "door")
    return placed, edges, label, envelope


def solve_floor_plan(
    brief: ArchitecturalBrief,
    setbacks: Setbacks,
    buildable: BuildableBounds,
    zoning: ZoningPlan | None = None,
    ceiling_height_ft: float = 10.0,
    ext_thickness_ft: float = EXTERIOR_WALL_THICKNESS_FT,
    int_thickness_ft: float = INTERIOR_WALL_THICKNESS_FT,
    cap_human_scale: bool = True,
) -> FloorPlanLayout:
    """Solve a non-grid architectural layout honoring exclusions and topology variants (0..3)."""
    rooms = [r for r in brief.rooms if r.room_type != "corridor"]
    variant = int(brief.layout_variant) % 4
    allow_hallway = brief.allow_hallway
    intent = brief.intent
    high_daylight = bool(intent and intent.daylight_level == "high")
    open_flow = bool(intent and intent.flow_preference == "open")
    private_flow = bool(intent and intent.flow_preference == "private")
    pos_hints = intent.position_hints if intent else {}
    style_scale = 1.0
    if intent:
        if "cozy" in intent.style_tags or "compact" in intent.style_tags:
            style_scale = 0.88
        elif "spacious" in intent.style_tags:
            style_scale = 1.12
    if private_flow and allow_hallway and variant == 0:
        variant = 3

    if not rooms:
        return FloorPlanLayout(
            plot_width_ft=brief.plot_width_ft,
            plot_length_ft=brief.plot_length_ft,
            facing=brief.facing,
            floors=1,
            ceiling_height_ft=ceiling_height_ft,
            setbacks=setbacks,
            buildable=buildable,
            footprint=buildable,
            compass_north_angle_deg=compass_north_angle_deg(brief.facing),
            notes=["No rooms provided."],
        )

    weight_map: dict[str, float] = {r.id: min(r.target_area_sqft, r.max_area_sqft or 999.0) for r in rooms}
    if zoning:
        for a in zoning.assignments:
            if a.room_id in weight_map:
                weight_map[a.room_id] = weight_map[a.room_id] * min(1.35, max(0.75, a.area_weight))

    envelope, notes = _compute_human_scale_footprint(
        rooms,
        buildable,
        cap_human_scale=cap_human_scale,
        allow_hallway=allow_hallway,
        variant=variant,
        target_total_sqft=intent.total_built_up_target_sqft if intent else None,
        style_scale=style_scale,
    )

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

    parking = next((r for r in rooms if r.room_type == "parking"), None)
    foyer = next((r for r in rooms if r.room_type == "foyer"), None)
    living = next((r for r in rooms if r.room_type == "living"), None)
    balcony = next((r for r in rooms if r.room_type == "balcony"), None)
    pooja = next((r for r in rooms if r.room_type == "pooja"), None)
    dining = next((r for r in rooms if r.room_type == "dining"), None)
    kitchen = next((r for r in rooms if r.room_type == "kitchen"), None)
    utility = next((r for r in rooms if r.room_type == "utility"), None)
    courtyard = next((r for r in rooms if r.room_type == "courtyard"), None)
    study = next((r for r in rooms if r.room_type == "study"), None)

    placed: list[PlacedRoom] = []
    planned_edges: list[ConnectionEdge] = []

    def add_edge(a: str, b: str, ctype: str = "door") -> None:
        planned_edges.append(ConnectionEdge(from_room=a, to_room=b, connection_type=ctype))  # type: ignore[arg-type]

    # Branch 1: NO hallway requested -> Open-Hub direct access architecture!
    if beds and not allow_hallway:
        placed, planned_edges, topo_note, envelope = _solve_open_hub_no_hallway(
            envelope,
            rooms,
            weight_map,
            attached_map,
            unattached_toilets,
            variant,
            pos_hints=pos_hints,
            buildable=buildable,
        )
        notes.append(topo_note)
        solver_name = f"open_hub_no_hallway_v{variant}"
    # Branch 2: Variant 3 Lateral Day/Night Split (Left Day Wing | Spine Hallway | Right Night Wing)
    elif beds and variant == 3 and envelope.width >= 27.0:
        cx, cy, cw, ch = envelope.x, envelope.y, envelope.width, envelope.height
        hall_w = 4.0 if cw >= 31.0 else 3.5
        rem_w = round(cw - hall_w, 4)
        day_w, night_w = _partition_exact(rem_w, [1.05, 1.0], [11.5, 11.0])

        day_specs = [x for x in (living, dining, kitchen, utility, courtyard, study, pooja) if x is not None]
        night_specs = list(unattached_toilets) + sorted(beds, key=lambda b: (0 if b.room_type == "master_bedroom" else 1, b.id))
        if parking:
            night_specs.insert(0, parking)

        # Put Day Wing on the right side if Kitchen compass/position hint asks for right (e.g. SW on N-facing)!
        flip_lateral = pos_hints.get("kitchen") == "right" or pos_hints.get("master_bedroom") == "left"
        if flip_lateral:
            night_x = cx
            hall_x = round(cx + night_w, 4)
            day_x = round(hall_x + hall_w, 4)
            day_zone: ZoneBand = "front_right"
            night_zone: ZoneBand = "back_left"
            bath_side = "left" if night_w > 12.5 else "top"
        else:
            day_x = cx
            hall_x = round(cx + day_w, 4)
            night_x = round(hall_x + hall_w, 4)
            day_zone = "front_left"
            night_zone = "back_right"
            bath_side = "right" if night_w > 12.5 else "top"

        day_placed = _pack_vertical_wing(day_specs, day_x, cy, day_w, ch, day_zone, weight_map, {}, bath_side="top")
        placed.extend(day_placed)

        hall_spec = RoomSpec(
            id="hallway_spine",
            name="Hallway / Passage",
            room_type="corridor",
            preferred_zone="mid_center",
            target_area_sqft=round(hall_w * ch, 1),
            min_width_ft=3.5,
            is_circulation=True,
            is_requested=False,
        )
        hall_placed = _place_rect(hall_spec, hall_x, cy, hall_w, ch, "mid_center", is_circulation=True, is_auto_inserted=True)
        placed.append(hall_placed)

        night_placed = _pack_vertical_wing(
            night_specs,
            night_x,
            cy,
            night_w,
            ch,
            night_zone,
            weight_map,
            attached_map,
            bath_side=bath_side,
        )
        placed.extend(night_placed)

        if living and dining:
            add_edge(living.id, dining.id, "open_arch")
        if dining and kitchen:
            add_edge(dining.id, kitchen.id, "open_arch")
        elif living and kitchen:
            add_edge(living.id, kitchen.id, "open_arch")
        if kitchen and utility:
            add_edge(kitchen.id, utility.id, "door")
        if living:
            add_edge(living.id, hall_placed.id, "open_arch")
        for b in beds:
            add_edge(hall_placed.id, b.id, "door")
        for t in unattached_toilets:
            add_edge(hall_placed.id, t.id, "door")
        for pid, bs in attached_map.items():
            add_edge(pid, bs.id, "attached_door")
        notes.append("Lateral Day/Night Wing topology (Variant 3): vertical Spine Hallway separates living wing from bedroom wing.")
        solver_name = "lateral_wing_spine_v3"
    # Branch 3: Classic / Mirrored / Wide-Spine topologies (Variants 0, 1, 2)
    elif beds:
        core_x, core_y, core_w, core_h = envelope.x, envelope.y, envelope.width, envelope.height
        use_combined_day = (dining is None)
        if use_combined_day:
            front_rooms = [x for x in (utility, kitchen, foyer, living, balcony, pooja, parking) if x is not None]
            mid_rooms: list[RoomSpec] = []
        else:
            front_rooms = [x for x in (balcony, foyer, living, pooja, parking) if x is not None]
            mid_rooms = [x for x in (utility, kitchen, dining, courtyard, study) if x is not None]

        # Mirror Day/Front arrangements on Variant 1 & 2, and honor compass/position hints!
        if variant == 1:
            front_rooms = list(reversed(front_rooms))
            mid_rooms = list(reversed(mid_rooms))
        elif variant == 2 and len(mid_rooms) >= 3:
            mid_rooms = [x for x in (kitchen, utility, dining, courtyard, study) if x is not None]

        # Apply explicit compass-derived left/right hint for Kitchen & Pooja
        k_hint = pos_hints.get("kitchen")
        if k_hint == "right" and kitchen in mid_rooms:
            mid_rooms = [x for x in mid_rooms if x.id not in {kitchen.id, utility.id if utility else ""}]
            mid_rooms.append(kitchen)
            if utility:
                mid_rooms.append(utility)
        elif k_hint == "left" and kitchen in mid_rooms:
            mid_rooms = [x for x in mid_rooms if x.id not in {kitchen.id, utility.id if utility else ""}]
            head = [utility, kitchen] if utility else [kitchen]
            mid_rooms = head + mid_rooms

        p_hint = pos_hints.get("pooja")
        if p_hint == "left" and pooja in front_rooms:
            front_rooms = [pooja] + [x for x in front_rooms if x.id != pooja.id]
        elif p_hint == "right" and pooja in front_rooms:
            front_rooms = [x for x in front_rooms if x.id != pooja.id] + [pooja]

        bed_sorted = sorted(beds, key=lambda b: (0 if b.room_type == "master_bedroom" else 1, b.id))
        left_wing: list[RoomSpec] = []
        right_wing: list[RoomSpec] = []

        if len(bed_sorted) == 1:
            right_wing.append(bed_sorted[0])
            left_wing.extend(unattached_toilets)
        else:
            right_wing.append(bed_sorted[0])
            for idx, b in enumerate(bed_sorted[1:]):
                (left_wing if idx % 2 == 0 else right_wing).append(b)
            for t in unattached_toilets:
                left_wing.insert(0, t)

        if variant == 1:
            left_wing, right_wing = right_wing, left_wing

        # Honor explicit compass/position hint for Master Bedroom (left vs right wing)
        m_hint = pos_hints.get("master_bedroom")
        if m_hint == "left" and any(r.room_type == "master_bedroom" for r in right_wing):
            left_wing, right_wing = right_wing, left_wing
        elif m_hint == "right" and any(r.room_type == "master_bedroom" for r in left_wing):
            left_wing, right_wing = right_wing, left_wing

        min_front_d = 11.0 if use_combined_day else (max(10.0, _snap(core_w / 2.75)) if len(front_rooms) == 1 and core_w > 28.0 else 10.0)
        min_front_d = min(min_front_d, 13.5)
        min_mid_d = 7.5 if mid_rooms else 0.0
        est_wing_w = max(10.0, (core_w - 4.0) / 2.0)
        min_rear_d = max(
            _wing_min_height(left_wing, attached_map, est_wing_w),
            _wing_min_height(right_wing, attached_map, est_wing_w),
        )
        if cap_human_scale and buildable.height > core_h and core_h < (min_front_d + min_mid_d + min_rear_d):
            core_h = _snap(min(buildable.height, min_front_d + min_mid_d + min_rear_d + 1.0))
            core_y = round(min(core_y, buildable.y + buildable.height - core_h), 4)
            envelope = BuildableBounds(x=core_x, y=core_y, width=core_w, height=core_h)
        if cap_human_scale and buildable.width > core_w:
            min_core_w = 34.0 if attached_map else 28.5
            if core_w < min_core_w:
                new_w = _snap(min(buildable.width, min_core_w))
                core_x = round(buildable.x + _snap((buildable.width - new_w) / 2.0), 4)
                core_w = new_w
                envelope = BuildableBounds(x=core_x, y=core_y, width=core_w, height=core_h)

        has_mid = len(mid_rooms) > 0
        front_w_sum = sum(weight_map.get(r.id, r.target_area_sqft) for r in front_rooms)
        mid_w_sum = sum(weight_map.get(r.id, r.target_area_sqft) for r in mid_rooms) if has_mid else 0.0
        rear_w_sum = max(
            sum(weight_map.get(r.id, r.target_area_sqft) + (40.0 if r.id in attached_map else 0.0) for r in left_wing),
            sum(weight_map.get(r.id, r.target_area_sqft) + (40.0 if r.id in attached_map else 0.0) for r in right_wing),
            120.0,
        ) * 2.1

        if has_mid:
            front_h, mid_h, rear_h = _partition_exact(
                core_h,
                [max(180.0, front_w_sum * 1.05), max(95.0, mid_w_sum), max(210.0, rear_w_sum)],
                [min_front_d, min_mid_d, min_rear_d],
            )
        else:
            front_h, rear_h = _partition_exact(
                core_h,
                [max(180.0, front_w_sum * 1.05), max(210.0, rear_w_sum)],
                [min_front_d, min_rear_d],
            )
            mid_h = 0.0

        y_mid = round(core_y + front_h, 4)
        y_rear = round(y_mid + mid_h, 4)
        placed.extend(_pack_horizontal_row(front_rooms, core_x, core_y, core_w, front_h, "front", weight_map))
        if has_mid:
            placed.extend(_pack_horizontal_row(mid_rooms, core_x, y_mid, core_w, mid_h, "mid", weight_map))

        hall_w = 4.0 if core_w >= 29.0 else 3.5
        hub_placed = next((p for p in placed if dining and p.id == dining.id), None) or next(
            (p for p in placed if living and p.id == living.id), None
        )
        rem_w = round(core_w - hall_w, 4)
        left_target = sum(weight_map.get(r.id, r.target_area_sqft) for r in left_wing) or 100.0
        right_target = sum(weight_map.get(r.id, r.target_area_sqft) for r in right_wing) or 100.0
        left_w, right_w = _partition_exact(rem_w, [left_target, right_target], [9.5, 9.5])

        if hub_placed is not None:
            min_wing_floor = 11.0 if rem_w >= 23.0 else 9.5
            min_left_for_hub = max(min_wing_floor, _snap((hub_placed.x + 3.0) - core_x - hall_w))
            max_left_for_hub = min(rem_w - min_wing_floor, _snap((hub_placed.x2 - 3.0) - core_x))
            if min_left_for_hub <= max_left_for_hub:
                ideal_left = _snap(hub_placed.cx - core_x - hall_w / 2.0)
                left_w = round(min(max_left_for_hub, max(min_left_for_hub, ideal_left)), 4)
                right_w = round(rem_w - left_w, 4)

        left_demand = len(left_wing) + (0.6 if any(r.id in attached_map for r in left_wing) else 0.0)
        right_demand = len(right_wing) + (0.6 if any(r.id in attached_map for r in right_wing) else 0.0)
        if (right_demand > left_demand and left_w > right_w + 1.0) or (
            left_demand > right_demand and right_w > left_w + 1.0
        ):
            left_wing, right_wing = right_wing, left_wing
        elif left_demand == right_demand and left_w > right_w + 1.0 and any(r.room_type == "master_bedroom" for r in right_wing):
            left_wing, right_wing = right_wing, left_wing

        hall_x = round(core_x + left_w, 4)
        right_x = round(hall_x + hall_w, 4)
        hall_spec = RoomSpec(
            id="hallway_spine",
            name="Hallway / Passage",
            room_type="corridor",
            preferred_zone="back_center",
            target_area_sqft=round(hall_w * rear_h, 1),
            min_width_ft=3.5,
            is_circulation=True,
            is_requested=False,
        )
        hall_placed = _place_rect(hall_spec, hall_x, y_rear, hall_w, rear_h, "back_center", is_circulation=True, is_auto_inserted=True)
        placed.append(hall_placed)

        placed.extend(
            _pack_vertical_wing(
                left_wing, core_x, y_rear, left_w, rear_h, "back_left", weight_map, attached_map,
                bath_side="left" if left_w > 12.5 else "top",
            )
        )
        placed.extend(
            _pack_vertical_wing(
                right_wing, right_x, y_rear, right_w, rear_h, "back_right", weight_map, attached_map,
                bath_side="right" if right_w > 12.5 else "top",
            )
        )

        if foyer and living:
            add_edge(foyer.id, living.id, "open_arch")
        if parking and (foyer or living):
            add_edge(parking.id, (foyer or living).id, "door")  # type: ignore[union-attr]
        if balcony and living:
            add_edge(living.id, balcony.id, "door")
        if pooja and living:
            add_edge(living.id, pooja.id, "door")
        if living and dining:
            add_edge(living.id, dining.id, "open_arch")
        if dining and kitchen:
            add_edge(dining.id, kitchen.id, "open_arch")
        elif living and kitchen:
            add_edge(living.id, kitchen.id, "open_arch")
        if kitchen and utility:
            add_edge(kitchen.id, utility.id, "door")
        if courtyard and dining:
            add_edge(dining.id, courtyard.id, "open_arch")
        elif courtyard and living:
            add_edge(living.id, courtyard.id, "open_arch")
        if study and dining:
            add_edge(dining.id, study.id, "door")
        elif study and living:
            add_edge(living.id, study.id, "door")
        if hub_placed:
            add_edge(hub_placed.id, hall_placed.id, "open_arch")
        for b in beds:
            add_edge(hall_placed.id, b.id, "door")
        for t in unattached_toilets:
            add_edge(hall_placed.id, t.id, "door")
        for pid, bs in attached_map.items():
            add_edge(pid, bs.id, "attached_door")

        notes.append(f"Staggered Spine-BSP (Variant {variant}): dedicated hallway enforces 1 entry door per bedroom.")
        solver_name = f"staggered_spine_bsp_v{variant}"
    else:
        placed = _pack_horizontal_row(rooms, envelope.x, envelope.y, envelope.width, envelope.height, "mid", weight_map)
        for i in range(len(placed) - 1):
            add_edge(placed[i].id, placed[i + 1].id, "open_arch")
        solver_name = "single_zone_row"

    walls = _build_walls(placed, envelope, ext_thickness_ft, int_thickness_ft, floor=0)
    doors, windows, final_edges = _place_connections_and_prune(
        placed,
        envelope,
        planned_edges,
        high_daylight=high_daylight,
        open_flow=open_flow,
    )

    return FloorPlanLayout(
        plot_width_ft=brief.plot_width_ft,
        plot_length_ft=brief.plot_length_ft,
        facing=brief.facing,
        floors=1,
        ceiling_height_ft=ceiling_height_ft,
        setbacks=setbacks,
        buildable=buildable,
        footprint=envelope,
        solver_name=solver_name,
        rooms=placed,
        walls=walls,
        doors=doors,
        windows=windows,
        connections=final_edges,
        compass_north_angle_deg=compass_north_angle_deg(brief.facing),
        notes=notes,
    )
