"""Multi-floor (G+1 duplex & G+2 triplex) program splitter and aligned-staircase solver."""

from __future__ import annotations

from archagent.geometry.cpsat_solver import solve_floor_plan_cpsat
from archagent.geometry.spine_solver import (
    _build_walls,
    _place_connections_and_prune,
    compass_north_angle_deg,
    solve_floor_plan,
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
    SolverEngine,
    WallSegment,
    WindowOpening,
    ZoningPlan,
)
from archagent.standards import (
    EXTERIOR_WALL_THICKNESS_FT,
    INTERIOR_WALL_THICKNESS_FT,
    ROOM_AREA_SPECS,
)

logger = get_logger(__name__)


def _stair_spec(floor_idx: int) -> RoomSpec:
    tgt, max_c, min_w = ROOM_AREA_SPECS["staircase"]
    return RoomSpec(
        id=f"staircase_f{floor_idx}",
        name="Staircase",
        room_type="staircase",
        floor=floor_idx,
        preferred_zone="mid_right",
        target_area_sqft=max(76.0, min(tgt, 96.0)),
        max_area_sqft=max_c,
        min_width_ft=max(min_w, 6.5),
        priority=1,
        is_circulation=True,
        is_requested=False,
    )


def _compute_shared_multifloor_envelope(
    per_floor: dict[int, list[RoomSpec]],
    buildable: BuildableBounds,
    *,
    cap_human_scale: bool,
) -> BuildableBounds:
    """Compute a single shared envelope sized for the LARGEST floor — never crushed to Ground alone!"""
    max_demand = max(
        sum(max(24.0, r.target_area_sqft) for r in fl_rooms)
        for fl_rooms in per_floor.values()
        if fl_rooms
    )
    if cap_human_scale:
        desired_area = min(buildable.area_sqft, max(max_demand * 1.28, 520.0))
    else:
        # When Human-scale cap is OFF, expand generously across the buildable plot!
        desired_area = min(buildable.area_sqft, max(max_demand * 1.45, buildable.area_sqft * 0.85))

    aspect = buildable.width / max(buildable.height, 1.0)
    env_h = min(buildable.height, max(20.0, (desired_area / max(aspect, 0.5)) ** 0.5))
    env_w = min(buildable.width, max(20.0, desired_area / max(env_h, 1.0)))
    # Snap cleanly to 0.5 ft grid inside buildable
    env_w = min(buildable.width, round(env_w * 2.0) / 2.0)
    env_h = min(buildable.height, round(env_h * 2.0) / 2.0)
    env_x = round(buildable.x + round(((buildable.width - env_w) / 2.0) * 4.0) / 4.0, 4)
    env_y = buildable.y  # Anchored to front road edge (y=0 setback)
    return BuildableBounds(x=env_x, y=env_y, width=round(env_w, 4), height=round(env_h, 4))


def split_brief_by_floor(brief: ArchitecturalBrief) -> dict[int, list[RoomSpec]]:
    """Split a multi-floor brief across floors 0..floors-1.

    - If the prompt/brief already assigns explicit per-floor rooms (any `r.floor > 0`),
      HONOR those floor assignments strictly and add ONLY the locked `staircase_f{k}`
      shaft on each floor (zero unrequested lounges, studies, or extra toilets!).
    - Otherwise (shorthand prompts like "3BHK duplex"), apply the typical Indian
      residential duplex/triplex program split.
    """
    floors = max(1, min(3, int(brief.floors)))
    if floors == 1:
        return {0: list(brief.rooms)}

    base_rooms = [r for r in brief.rooms if r.room_type not in {"corridor", "staircase"}]
    has_explicit_floors = any(r.floor > 0 for r in base_rooms)

    if has_explicit_floors:
        by_floor: dict[int, list[RoomSpec]] = {k: [] for k in range(floors)}
        for r in base_rooms:
            f_idx = max(0, min(floors - 1, int(r.floor)))
            by_floor[f_idx].append(r.model_copy(update={"floor": f_idx}))
        for k in range(floors):
            by_floor[k].append(_stair_spec(k))
        return by_floor
    beds = sorted(
        [r for r in base_rooms if r.room_type in {"master_bedroom", "bedroom"}],
        key=lambda b: (0 if b.room_type == "master_bedroom" else 1, b.id),
    )
    attached = [r for r in base_rooms if r.is_attached_to]
    common_wcs = [r for r in base_rooms if r.room_type in {"toilet", "bathroom"} and not r.is_attached_to]
    non_bed = [r for r in base_rooms if r.room_type not in {"master_bedroom", "bedroom", "toilet", "bathroom"}]

    by_floor: dict[int, list[RoomSpec]] = {k: [] for k in range(floors)}

    # Ground floor public & service core
    for r in non_bed:
        if r.room_type in {"living", "dining", "kitchen", "foyer", "parking", "pooja", "utility", "courtyard"}:
            by_floor[0].append(r.model_copy(update={"floor": 0}))
        elif r.room_type in {"balcony", "study"}:
            by_floor[1].append(r.model_copy(update={"floor": 1}))
        else:
            by_floor[0].append(r.model_copy(update={"floor": 0}))

    # Ensure ground has at least a living room anchor if user wrote minimal prompt
    if not any(r.room_type == "living" for r in by_floor[0]):
        by_floor[0].append(
            RoomSpec(
                id="living",
                name="Living Room",
                room_type="living",
                floor=0,
                preferred_zone="front_center",
                target_area_sqft=210.0,
                min_width_ft=11.0,
                priority=1,
            )
        )

    # Distribute bedrooms across floors:
    # - Keep Master Bedroom + its attached bath on First Floor (floor=1)
    # - Put 1 guest bedroom on Ground Floor when >= 3 bedrooms exist (classic Indian duplex!)
    master_bed = next((b for b in beds if b.room_type == "master_bedroom"), beds[0] if beds else None)
    other_beds = [b for b in beds if master_bed is None or b.id != master_bed.id]

    if master_bed is not None:
        m_copy = master_bed.model_copy(update={"floor": 1})
        by_floor[1].append(m_copy)
        for att in attached:
            if att.is_attached_to == master_bed.id:
                by_floor[1].append(att.model_copy(update={"floor": 1}))

    if len(beds) >= 3 and other_beds:
        guest = other_beds.pop(0)
        by_floor[0].append(guest.model_copy(update={"floor": 0}))
        for att in attached:
            if att.is_attached_to == guest.id:
                by_floor[0].append(att.model_copy(update={"floor": 0}))

    for idx, b in enumerate(other_beds):
        target_f = 1 if floors == 2 else (1 if idx % 2 == 0 else 2)
        by_floor[target_f].append(b.model_copy(update={"floor": target_f}))
        for att in attached:
            if att.is_attached_to == b.id:
                by_floor[target_f].append(att.model_copy(update={"floor": target_f}))

    # Add a compact Family Lounge on upper floors so circulation feels like a real Indian duplex/triplex
    for k in range(1, floors):
        if not any(r.room_type == "living" for r in by_floor[k]):
            by_floor[k].append(
                RoomSpec(
                    id=f"lounge_f{k}",
                    name="Family Lounge" if k == 1 else "Upper Lounge",
                    room_type="living",
                    floor=k,
                    preferred_zone="front_center",
                    target_area_sqft=150.0,
                    max_area_sqft=260.0,
                    min_width_ft=9.5,
                    priority=2,
                )
            )

    # Guarantee at least 1 common toilet on every floor
    for k in range(floors):
        if k == 0 and common_wcs:
            by_floor[0].append(common_wcs[0].model_copy(update={"id": "common_toilet_f0", "floor": 0, "is_attached_to": None}))
        else:
            by_floor[k].append(
                RoomSpec(
                    id=f"common_toilet_f{k}",
                    name="Common Toilet",
                    room_type="toilet",
                    floor=k,
                    preferred_zone="mid_right",
                    target_area_sqft=38.0,
                    max_area_sqft=56.0,
                    min_width_ft=4.25,
                    priority=1,
                    is_attached_to=None,
                )
            )

    # Triplex second floor (floor=2): ensure at least 1 habitable room if none landed there
    if floors == 3 and not any(r.room_type in {"bedroom", "master_bedroom", "study"} for r in by_floor[2]):
        by_floor[2].append(
            RoomSpec(
                id="study_f2",
                name="Study / Home Office",
                room_type="study",
                floor=2,
                preferred_zone="back_left",
                target_area_sqft=120.0,
                max_area_sqft=190.0,
                min_width_ft=8.0,
                priority=2,
            )
        )

    # Pair an identically locked Staircase room on EVERY floor
    for k in range(floors):
        by_floor[k].append(_stair_spec(k))

    return by_floor


def _pack_upper_floor_around_stair(
    floor_idx: int,
    rooms: list[RoomSpec],
    envelope: BuildableBounds,
    stair_box: BuildableBounds,
    ext_thickness_ft: float,
    int_thickness_ft: float,
    high_daylight: bool,
    open_flow: bool,
) -> tuple[list[PlacedRoom], list[WallSegment], list, list[WindowOpening], list[ConnectionEdge]]:
    """Deterministic fallback packing upper-floor rooms cleanly around a locked stairwell footprint."""
    stair_spec = next(r for r in rooms if r.room_type == "staircase")
    others = [r for r in rooms if r.room_type != "staircase"]
    stair_room = PlacedRoom(
        id=stair_spec.id,
        name=stair_spec.name,
        room_type="staircase",
        floor=floor_idx,
        zone="mid_right",
        x=stair_box.x,
        y=stair_box.y,
        width=stair_box.width,
        height=stair_box.height,
        is_auto_inserted=True,
        is_circulation=True,
    )

    # Partition envelope around stair_box into non-overlapping horizontal strips + side bay
    placed: list[PlacedRoom] = [stair_room]
    lounge = next((r for r in others if r.room_type == "living"), None)
    non_lounge = [r for r in others if lounge is None or r.id != lounge.id]

    # Put Lounge/landing beside staircase on left side if wide enough, else below staircase
    left_w = round(stair_box.x - envelope.x, 4)
    right_w = round((envelope.x + envelope.width) - (stair_box.x + stair_box.width), 4)
    below_h = round(stair_box.y - envelope.y, 4)
    above_h = round((envelope.y + envelope.height) - (stair_box.y + stair_box.height), 4)

    def _tile_strip(specs: list[RoomSpec], x0: float, y0: float, w: float, h: float, horiz: bool) -> None:
        if not specs or w <= 0.5 or h <= 0.5:
            return
        total_wt = sum(max(20.0, s.target_area_sqft) for s in specs)
        cursor = x0 if horiz else y0
        for i, s in enumerate(specs):
            share = max(20.0, s.target_area_sqft) / total_wt
            if horiz:
                rw = round((x0 + w) - cursor, 4) if i == len(specs) - 1 else round(w * share, 4)
                rw = max(0.5, rw)
                placed.append(
                    PlacedRoom(
                        id=s.id,
                        name=s.name,
                        room_type=s.room_type,
                        floor=floor_idx,
                        zone=s.preferred_zone,
                        x=round(cursor, 4),
                        y=round(y0, 4),
                        width=rw,
                        height=round(h, 4),
                        is_attached_to=s.is_attached_to,
                    )
                )
                cursor += rw
            else:
                rh = round((y0 + h) - cursor, 4) if i == len(specs) - 1 else round(h * share, 4)
                rh = max(0.5, rh)
                placed.append(
                    PlacedRoom(
                        id=s.id,
                        name=s.name,
                        room_type=s.room_type,
                        floor=floor_idx,
                        zone=s.preferred_zone,
                        x=round(x0, 4),
                        y=round(cursor, 4),
                        width=round(w, 4),
                        height=rh,
                        is_attached_to=s.is_attached_to,
                    )
                )
                cursor += rh

    # Assign rooms across the 4 clean non-overlapping bands around the locked stairwell
    if lounge is not None:
        if below_h >= 8.0:
            _tile_strip([lounge], envelope.x, envelope.y, envelope.width, below_h, horiz=True)
            below_h = 0.0
        elif left_w >= 8.5:
            _tile_strip([lounge], envelope.x, stair_box.y, left_w, stair_box.height, horiz=False)
            left_w = 0.0
        elif above_h >= 8.0:
            _tile_strip([lounge], envelope.x, stair_box.y + stair_box.height, envelope.width, above_h, horiz=True)
            above_h = 0.0
        else:
            non_lounge.insert(0, lounge)

    # Split remaining rooms between available strips (above > below > left > right)
    above_list: list[RoomSpec] = []
    below_list: list[RoomSpec] = []
    side_list: list[RoomSpec] = []
    for idx, s in enumerate(non_lounge):
        if above_h >= 8.0 and (below_h < 8.0 or idx % 2 == 0):
            above_list.append(s)
        elif below_h >= 8.0:
            below_list.append(s)
        else:
            side_list.append(s)

    if above_list and above_h > 0.5:
        _tile_strip(above_list, envelope.x, stair_box.y + stair_box.height, envelope.width, above_h, horiz=True)
    if below_list and below_h > 0.5:
        _tile_strip(below_list, envelope.x, envelope.y, envelope.width, below_h, horiz=True)
    if side_list:
        if left_w >= right_w and left_w > 0.5:
            _tile_strip(side_list, envelope.x, stair_box.y, left_w, stair_box.height, horiz=False)
        elif right_w > 0.5:
            _tile_strip(side_list, stair_box.x + stair_box.width, stair_box.y, right_w, stair_box.height, horiz=False)

    # Build simple hub-and-stair connections
    edges: list[ConnectionEdge] = []
    hub = next((p for p in placed if p.room_type == "living"), stair_room)
    if hub.id != stair_room.id:
        edges.append(ConnectionEdge(from_room=stair_room.id, to_room=hub.id, connection_type="open_arch"))
    for p in placed:
        if p.id in {stair_room.id, hub.id}:
            continue
        if p.is_attached_to:
            edges.append(ConnectionEdge(from_room=p.is_attached_to, to_room=p.id, connection_type="attached_door"))
        else:
            edges.append(ConnectionEdge(from_room=hub.id, to_room=p.id, connection_type="door"))

    walls = _build_walls(placed, envelope, ext_thickness_ft, int_thickness_ft, floor=floor_idx)
    doors, windows, final_edges = _place_connections_and_prune(
        placed,
        envelope,
        edges,
        high_daylight=high_daylight,
        open_flow=open_flow,
    )
    # Remove exterior "main_entry" door from upper floors — entry is via staircase!
    doors = [d.model_copy(update={"floor": floor_idx}) for d in doors if not d.is_main_entrance]
    windows = [w.model_copy(update={"floor": floor_idx}) for w in windows]
    return placed, walls, doors, windows, final_edges


def solve_multifloor_plan(
    brief: ArchitecturalBrief,
    setbacks: Setbacks,
    buildable: BuildableBounds,
    zoning: ZoningPlan | None = None,
    ceiling_height_ft: float = 10.0,
    ext_thickness_ft: float = EXTERIOR_WALL_THICKNESS_FT,
    int_thickness_ft: float = INTERIOR_WALL_THICKNESS_FT,
    cap_human_scale: bool = True,
    solver_engine: SolverEngine = "auto",
) -> FloorPlanLayout:
    """Solve G+1 duplex or G+2 triplex with vertically locked staircase shafts."""
    floors = max(2, min(3, int(brief.floors)))
    per_floor = split_brief_by_floor(brief.model_copy(update={"floors": floors}))
    high_daylight = bool(brief.intent and brief.intent.daylight_level == "high")
    open_flow = bool(brief.intent and brief.intent.flow_preference == "open")

    all_rooms: list[PlacedRoom] = []
    all_walls: list[WallSegment] = []
    all_doors = []
    all_windows: list[WindowOpening] = []
    all_edges: list[ConnectionEdge] = []
    notes: list[str] = []

    # Shared envelope sized for the LARGEST floor (never crushed down to a small Ground Floor!)
    shared_env = _compute_shared_multifloor_envelope(per_floor, buildable, cap_human_scale=cap_human_scale)

    # 1. Solve Ground Floor (floor=0) first inside the shared envelope
    g_brief = brief.model_copy(update={"floors": 1, "rooms": per_floor[0]})
    g_layout: FloorPlanLayout | None = None
    if solver_engine in {"auto", "ortools"}:
        g_layout = solve_floor_plan_cpsat(
            g_brief,
            setbacks=setbacks,
            buildable=shared_env,
            zoning=zoning,
            ceiling_height_ft=ceiling_height_ft,
            ext_thickness_ft=ext_thickness_ft,
            int_thickness_ft=int_thickness_ft,
            cap_human_scale=cap_human_scale,
            fixed_envelope=True,
            time_limit_s=7.0,
        )
    if g_layout is None:
        g_layout = solve_floor_plan(
            g_brief,
            setbacks=setbacks,
            buildable=shared_env,
            zoning=zoning,
            ceiling_height_ft=ceiling_height_ft,
            ext_thickness_ft=ext_thickness_ft,
            int_thickness_ft=int_thickness_ft,
            cap_human_scale=cap_human_scale,
        )

    # Lock shared multi-floor footprint to the UNION bounding box of shared_env and Ground Floor rooms
    g_env = shared_env if g_layout.active_envelope.area_sqft < shared_env.area_sqft * 0.85 else g_layout.active_envelope
    stair_g = next((r for r in g_layout.rooms if r.room_type == "staircase"), None)
    if stair_g is None:
        sw = min(7.0, round(g_env.width * 0.28, 2))
        sh = min(10.5, round(g_env.height * 0.32, 2))
        sx = round(g_env.x + g_env.width - sw, 4)
        sy = round(g_env.y + g_env.height - sh, 4)
        stair_box = BuildableBounds(x=sx, y=sy, width=sw, height=sh)
        notes.append(f"Staircase shaft anchored at ({sx:.1f}, {sy:.1f}) {sw:.1f}x{sh:.1f} ft across all {floors} floors.")
    else:
        stair_box = BuildableBounds(x=stair_g.x, y=stair_g.y, width=stair_g.width, height=stair_g.height)
        notes.append(
            f"Staircase shaft locked from Ground Floor at ({stair_box.x:.1f}, {stair_box.y:.1f}) "
            f"{stair_box.width:.1f}x{stair_box.height:.1f} ft across all {floors} floors."
        )

    all_rooms.extend(g_layout.rooms)
    all_walls.extend(g_layout.walls)
    all_doors.extend(g_layout.doors)
    all_windows.extend(g_layout.windows)
    all_edges.extend(g_layout.connections)
    notes.extend(g_layout.notes)

    # Wet-room centroids on Ground Floor for soft plumbing-stack alignment
    g_wet_centers = [(r.cx, r.cy) for r in g_layout.rooms if r.room_type in {"toilet", "bathroom", "kitchen", "utility"}]

    # 2. Solve Upper Floors (floor = 1 .. floors - 1) with LOCKED staircase footprint inside g_env
    for k in range(1, floors):
        f_rooms = per_floor[k]
        f_brief = brief.model_copy(update={"floors": 1, "rooms": f_rooms, "allow_hallway": True})
        pinned = {f"staircase_f{k}": stair_box}
        upper_layout: FloorPlanLayout | None = None
        if solver_engine in {"auto", "ortools"}:
            upper_layout = solve_floor_plan_cpsat(
                f_brief,
                setbacks=setbacks,
                buildable=g_env,
                zoning=None,
                ceiling_height_ft=ceiling_height_ft,
                ext_thickness_ft=ext_thickness_ft,
                int_thickness_ft=int_thickness_ft,
                cap_human_scale=cap_human_scale,
                pinned_rooms=pinned,
                wet_stack_targets=g_wet_centers,
                is_upper_floor=True,
                floor_idx=k,
                fixed_envelope=True,
                time_limit_s=7.0,
            )

        if upper_layout is not None:
            all_rooms.extend(upper_layout.rooms)
            all_walls.extend(upper_layout.walls)
            all_doors.extend(upper_layout.doors)
            all_windows.extend(upper_layout.windows)
            all_edges.extend(upper_layout.connections)
            notes.append(f"Floor {k}: solved via {upper_layout.solver_name} with locked staircase shaft.")
        else:
            pr, pw, pd, pwin, pedges = _pack_upper_floor_around_stair(
                floor_idx=k,
                rooms=f_rooms,
                envelope=g_env,
                stair_box=stair_box,
                ext_thickness_ft=ext_thickness_ft,
                int_thickness_ft=int_thickness_ft,
                high_daylight=high_daylight,
                open_flow=open_flow,
            )
            all_rooms.extend(pr)
            all_walls.extend(pw)
            all_doors.extend(pd)
            all_windows.extend(pwin)
            all_edges.extend(pedges)
            notes.append(f"Floor {k}: packed around locked staircase shaft (fallback packer).")

        # Explicit vertical ConnectionEdge tying staircase shaft between floors
        all_edges.append(
            ConnectionEdge(
                from_room=f"staircase_f{k - 1}",
                to_room=f"staircase_f{k}",
                connection_type="staircase",
            )
        )

    # Tighten shared footprint to the ACTUAL union bounding box of placed rooms across all floors!
    # Prevents giant unused white boxes in 2D and floating concrete slabs in Three.js 3D.
    if all_rooms:
        ux0 = min(r.x for r in all_rooms)
        uy0 = min(r.y for r in all_rooms)
        ux1 = max(r.x2 for r in all_rooms)
        uy1 = max(r.y2 for r in all_rooms)
        actual_union_env = BuildableBounds(
            x=round(ux0, 4),
            y=round(uy0, 4),
            width=round(ux1 - ux0, 4),
            height=round(uy1 - uy0, 4),
        )
    else:
        actual_union_env = g_env

    return FloorPlanLayout(
        plot_width_ft=brief.plot_width_ft,
        plot_length_ft=brief.plot_length_ft,
        facing=brief.facing,
        floors=floors,
        ceiling_height_ft=ceiling_height_ft,
        slab_thickness_ft=0.5,
        staircase_footprint=stair_box,
        setbacks=setbacks,
        buildable=buildable,
        footprint=actual_union_env,
        solver_name=f"multifloor_{g_layout.solver_name}_{floors}f",
        rooms=all_rooms,
        walls=all_walls,
        doors=all_doors,
        windows=all_windows,
        connections=all_edges,
        compass_north_angle_deg=compass_north_angle_deg(brief.facing),
        notes=notes,
    )
