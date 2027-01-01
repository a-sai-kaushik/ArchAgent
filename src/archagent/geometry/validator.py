"""Deterministic architectural Rule Engine & Spatial Critic (Agent 4 core using Shapely)."""

from __future__ import annotations

from shapely.geometry import Polygon

from archagent.geometry.connectivity import (
    build_adjacency_graph,
    door_graph_bfs_reachability,
    find_entry_room_id,
    room_to_polygon,
)
from archagent.schemas import (
    AdjacencyRule,
    ArchitecturalBrief,
    CriticIssue,
    CriticResult,
    ExtractedConstraint,
    FloorPlanLayout,
)
from archagent.standards import (
    ASPECT_RATIO_RELAXED,
    COMMON_TOILET_TOKENS,
    MAX_ASPECT_RATIO_HABITABLE,
    MAX_ASPECT_RATIO_RELAXED,
    MAX_SERVICE_AREA_SQFT,
    MIN_ROOM_NORMS,
    check_ceiling_height_standard,
)


def validate_layout(
    layout: FloorPlanLayout,
    adjacencies: list[AdjacencyRule] | None = None,
    brief: ArchitecturalBrief | None = None,
) -> CriticResult:
    """Validate overlaps, bounds, room locks, door caps, pass-through privacy & size hierarchy."""
    issues: list[CriticIssue] = []
    rooms = layout.rooms
    by_id = {r.id: r for r in rooms}
    adjacencies = adjacencies or []

    buildable_poly = Polygon(
        [
            (layout.buildable.x, layout.buildable.y),
            (layout.buildable.x + layout.buildable.width, layout.buildable.y),
            (layout.buildable.x + layout.buildable.width, layout.buildable.y + layout.buildable.height),
            (layout.buildable.x, layout.buildable.y + layout.buildable.height),
        ]
    )
    polys = {r.id: room_to_polygon(r) for r in rooms}

    # 1. Zero overlaps check (HARD ERROR)
    for i in range(len(rooms)):
        for j in range(i + 1, len(rooms)):
            ra, rb = rooms[i], rooms[j]
            if ra.floor != rb.floor:
                continue
            inter_area = polys[ra.id].intersection(polys[rb.id]).area
            if inter_area > 1e-2:
                issues.append(
                    CriticIssue(
                        severity="error",
                        code="OVERLAP",
                        room_ids=[ra.id, rb.id],
                        message=f"{ra.name} overlaps {rb.name} by {inter_area:.2f} sq.ft.",
                        suggested_fix=f"Separate {ra.name} and {rb.name} into non-overlapping zone slots.",
                    )
                )

    # 2. Within buildable setback boundary (HARD ERROR)
    buffered_bounds = buildable_poly.buffer(1e-2)
    for r in rooms:
        if not buffered_bounds.covers(polys[r.id]):
            issues.append(
                CriticIssue(
                    severity="error",
                    code="OUT_OF_BOUNDS",
                    room_ids=[r.id],
                    message=f"{r.name} extends outside the buildable setback boundary.",
                    suggested_fix=f"Reduce {r.name} size so all rooms stay within {layout.buildable.width:.1f}x{layout.buildable.height:.1f} ft.",
                )
            )

    # 3. Strict Room Lock check — no unrequested rooms allowed!
    # Applies to single-floor AND explicit per-floor multi-floor prompts (G+1 duplex / G+2 triplex).
    has_explicit_multifloor = brief is not None and any(r.floor > 0 for r in brief.rooms)
    if brief is not None and brief.strict_room_lock and (layout.floors == 1 or has_explicit_multifloor):
        allowed_ids = {r.id for r in brief.rooms}
        for r in rooms:
            if r.is_circulation or r.is_auto_inserted or r.room_type == "staircase":
                continue
            if r.id not in allowed_ids:
                issues.append(
                    CriticIssue(
                        severity="error",
                        code="UNREQUESTED_ROOM",
                        room_ids=[r.id],
                        message=f"{r.name} was placed even though it was not in the locked ArchitecturalBrief.",
                        suggested_fix=f"Remove {r.name} and redistribute area among requested rooms.",
                    )
                )

    # 4. Minimum room dimensions & areas + human-scale service caps
    for r in rooms:
        if r.is_circulation or r.is_auto_inserted:
            continue
        min_dim, min_area = MIN_ROOM_NORMS.get(r.room_type, (4.0, 20.0))
        short_side = min(r.width, r.height)
        area = r.area_sqft

        if short_side < min_dim - 0.5 or area < min_area * 0.85:
            issues.append(
                CriticIssue(
                    severity="error",
                    code="MIN_DIMENSION",
                    room_ids=[r.id],
                    message=(
                        f"{r.name} is {r.width:.2f}x{r.height:.2f} ft ({area:.0f} sq.ft) — not according to standards; "
                        f"by bye-law norms it should be at least {min_dim:.1f} ft wide and {min_area:.0f} sq.ft."
                    ),
                    suggested_fix=f"Increase target weight for {r.name} to meet minimum dimensions.",
                )
            )
        elif short_side < min_dim or area < min_area:
            issues.append(
                CriticIssue(
                    severity="warning",
                    code="TIGHT_DIMENSION",
                    room_ids=[r.id],
                    message=(
                        f"{r.name} is slightly compact at {r.width:.2f}x{r.height:.2f} ft ({area:.0f} sq.ft); "
                        f"recommended min is {min_dim:.1f} ft / {min_area:.0f} sq.ft."
                    ),
                    suggested_fix=f"Slightly increase area_weight for {r.name}.",
                )
            )

        max_svc = MAX_SERVICE_AREA_SQFT.get(r.room_type)
        if max_svc and area > max_svc:
            issues.append(
                CriticIssue(
                    severity="warning",
                    code="OVERSIZED_SERVICE_ROOM",
                    room_ids=[r.id],
                    message=(
                        f"{r.name} is oversized at {r.width:.1f}x{r.height:.1f} ft ({area:.0f} sq.ft) — not according to "
                        f"standards; by residential norms it should be in {min_area:.0f}–{max_svc:.0f} sq.ft."
                    ),
                    suggested_fix=f"Enable human-scale envelope capping so {r.name} stays realistic.",
                )
            )

    # 5. Aspect ratio sanity check
    for r in rooms:
        short_side = min(r.width, r.height)
        long_side = max(r.width, r.height)
        if short_side <= 0:
            continue
        ratio = long_side / short_side
        limit = MAX_ASPECT_RATIO_RELAXED if r.room_type in ASPECT_RATIO_RELAXED else MAX_ASPECT_RATIO_HABITABLE
        if ratio > limit:
            issues.append(
                CriticIssue(
                    severity="warning",
                    code="ASPECT_RATIO",
                    room_ids=[r.id],
                    message=f"{r.name} is elongated ({r.width:.2f}x{r.height:.2f} ft, ratio {ratio:.2f} > {limit:.1f}).",
                    suggested_fix=f"Rebalance wing height/width so {r.name} is closer to square.",
                )
            )

    # 5B. Ceiling height bye-law standard check
    ceil_msg = check_ceiling_height_standard(layout.ceiling_height_ft)
    if ceil_msg:
        issues.append(
            CriticIssue(
                severity="warning",
                code="CEILING_HEIGHT_STANDARD",
                room_ids=[],
                message=ceil_msg,
                suggested_fix="Set ceiling height between 9.0 ft and 12.0 ft for standard Indian residential norms.",
            )
        )

    # 6. Door-count rule engine (HARD ERROR on violations!)
    door_counts: dict[str, int] = {r.id: 0 for r in rooms}
    bed_entry_doors: dict[str, int] = {r.id: 0 for r in rooms}
    bed_attached_doors: dict[str, int] = {r.id: 0 for r in rooms}
    bed_balcony_doors: dict[str, int] = {r.id: 0 for r in rooms}

    for d in layout.doors:
        if d.opening_type == "open_arch":
            continue
        if d.is_main_entrance:
            if d.room_a in door_counts:
                door_counts[d.room_a] += 1
            continue
        if d.room_a not in by_id or not d.room_b or d.room_b not in by_id:
            continue
        ra, rb = by_id[d.room_a], by_id[d.room_b]
        door_counts[ra.id] += 1
        door_counts[rb.id] += 1
        is_att = (ra.is_attached_to == rb.id) or (rb.is_attached_to == ra.id)
        for r in (ra, rb):
            if r.room_type in {"bedroom", "master_bedroom"}:
                other = rb if r.id == ra.id else ra
                if is_att and other.room_type == "balcony":
                    bed_balcony_doors[r.id] += 1
                elif is_att:
                    bed_attached_doors[r.id] += 1
                else:
                    bed_entry_doors[r.id] += 1

    single_entry_bedrooms_ok = True
    for r in rooms:
        cnt = door_counts.get(r.id, 0)
        if r.room_type in {"bedroom", "master_bedroom"}:
            if bed_entry_doors[r.id] > 1 or bed_attached_doors[r.id] > 1 or bed_balcony_doors[r.id] > 1:
                single_entry_bedrooms_ok = False
                issues.append(
                    CriticIssue(
                        severity="error",
                        code="DOOR_LIMIT_EXCEEDED",
                        room_ids=[r.id],
                        message=(
                            f"{r.name} has {bed_entry_doors[r.id]} entry door(s), "
                            f"{bed_attached_doors[r.id]} attached bath door(s), and "
                            f"{bed_balcony_doors[r.id]} attached balcony door(s) — max allowed is 1 entry (+1 attached bath, +1 attached balcony)."
                        ),
                        suggested_fix=f"Route {r.name} solely off the Hallway Spine/Landing with 1 entry door.",
                    )
                )
        elif r.room_type in {"toilet", "bathroom", "pooja", "pantry", "store", "study", "balcony"} and cnt > 1:
            issues.append(
                CriticIssue(
                    severity="error",
                    code="DOOR_LIMIT_EXCEEDED",
                    room_ids=[r.id],
                    message=f"{r.name} has {cnt} doors — max allowed is 1.",
                    suggested_fix=f"Prune extra door(s) on {r.name}.",
                )
            )
        elif r.room_type == "kitchen" and cnt > 2:
            issues.append(
                CriticIssue(
                    severity="error",
                    code="DOOR_LIMIT_EXCEEDED",
                    room_ids=[r.id],
                    message=f"{r.name} has {cnt} doors — max allowed is 2 (entry + optional utility).",
                    suggested_fix="Remove redundant kitchen door(s).",
                )
            )

    # 6B. Common/shared/guest toilet must NEVER open solely from inside a bedroom!
    for d in layout.doors:
        if d.is_main_entrance or d.opening_type == "open_arch" or not d.room_b:
            continue
        ra, rb = by_id.get(d.room_a), by_id.get(d.room_b)
        if not ra or not rb:
            continue
        for wc, other in ((ra, rb), (rb, ra)):
            is_common_wc = wc.room_type in {"toilet", "bathroom"} and any(
                tok in wc.id.lower() or tok in wc.name.lower() for tok in COMMON_TOILET_TOKENS
            )
            if is_common_wc and other.room_type in {"bedroom", "master_bedroom"}:
                issues.append(
                    CriticIssue(
                        severity="error",
                        code="COMMON_TOILET_PRIVATE_ACCESS",
                        room_ids=[wc.id, other.id],
                        message=f"{wc.name} opens into private {other.name} instead of the common hallway/hub.",
                        suggested_fix=f"Detach {wc.name} and connect its door directly to Hallway / Passage or Dining.",
                    )
                )

    # 7. Actual-door BFS reachability & pass-through privacy check (supports multi-floor staircases!)
    ground_rooms = [r for r in rooms if r.floor == 0]
    entry_id = find_entry_room_id(ground_rooms or rooms)
    if layout.floors > 1:
        # Cross-floor connectivity via placed doors + vertical staircase ConnectionEdges
        from collections import deque

        adj_mf: dict[str, list[str]] = {r.id: [] for r in rooms}
        for d in layout.doors:
            if d.room_a in by_id and d.room_b and d.room_b in by_id:
                adj_mf[d.room_a].append(d.room_b)
                adj_mf[d.room_b].append(d.room_a)
        for edge in layout.connections:
            if edge.connection_type == "staircase" and edge.from_room in by_id and edge.to_room in by_id:
                adj_mf[edge.from_room].append(edge.to_room)
                adj_mf[edge.to_room].append(edge.from_room)
        mf_visited: set[str] = {entry_id} if entry_id else set()
        q: deque[str] = deque(mf_visited)
        while q:
            cur = q.popleft()
            for nb in adj_mf.get(cur, []):
                if nb not in mf_visited:
                    mf_visited.add(nb)
                    q.append(nb)

        # AUD-013: Run pass-through privacy BFS per floor — ground floor from main entrance,
        # upper floors (floor >= 1) starting from each upper floor's staircase landing so
        # bedrooms/toilets on upper floors cannot act as pass-through corridors.
        reachable_set: set[str] = set()
        unreachable_set: set[str] = set()
        privacy_violations_seen: set[str] = set()
        privacy_violations: list[str] = []

        for f_idx in range(layout.floors):
            f_rooms = [r for r in rooms if r.floor == f_idx]
            if not f_rooms:
                continue
            f_ids = {r.id for r in f_rooms}
            f_doors = [d for d in layout.doors if d.room_a in f_ids and (d.room_b is None or d.room_b in f_ids)]
            if f_idx == 0:
                f_entry = entry_id if entry_id in f_ids else find_entry_room_id(f_rooms)
                f_reach, f_unreach, f_priv = door_graph_bfs_reachability(f_rooms, f_doors, entry_room_id=f_entry)
                reachable_set.update(f_reach)
                unreachable_set.update(f_unreach)
            else:
                st_room = next((r for r in f_rooms if r.room_type == "staircase"), None)
                if st_room is not None:
                    f_reach, f_unreach, f_priv = door_graph_bfs_reachability(
                        f_rooms,
                        f_doors,
                        entry_room_id=st_room.id,
                    )
                    if st_room.id in mf_visited:
                        reachable_set.update(f_reach)
                        unreachable_set.update(f_unreach)
                    else:
                        unreachable_set.update(f_ids)
                else:
                    f_priv = []
                    for r in f_rooms:
                        if r.id in mf_visited:
                            reachable_set.add(r.id)
                        else:
                            unreachable_set.add(r.id)

            for rid in f_priv:
                if rid not in privacy_violations_seen:
                    privacy_violations_seen.add(rid)
                    privacy_violations.append(rid)

        reachable = [r.id for r in rooms if r.id in reachable_set]
        unreachable = [r.id for r in rooms if r.id in unreachable_set]

        # 7B. Vertical staircase alignment & landing access checks (HARD ERROR)
        for f_idx in range(layout.floors):
            st_cur = next((r for r in rooms if r.floor == f_idx and r.room_type == "staircase"), None)
            if st_cur is not None:
                st_openings = [
                    d for d in layout.doors if d.floor == f_idx and (d.room_a == st_cur.id or d.room_b == st_cur.id)
                ]
                if not st_openings:
                    issues.append(
                        CriticIssue(
                            severity="error",
                            code="STAIR_LANDING_BLOCKED",
                            room_ids=[st_cur.id],
                            message=f"Floor {f_idx} Staircase has no doorway/open-arch connecting to a hub or landing.",
                            suggested_fix="Ensure the staircase shaft shares a valid edge with the circulation hub on every floor.",
                        )
                    )
        for r in rooms:
            if r.room_type == "balcony" and r.is_attached_to:
                has_att_bal = any(
                    d.floor == r.floor and {d.room_a, d.room_b} == {r.id, r.is_attached_to}
                    for d in layout.doors
                )
                if not has_att_bal:
                    issues.append(
                        CriticIssue(
                            severity="warning",
                            code="BALCONY_DETACHED",
                            room_ids=[r.id, r.is_attached_to],
                            message=f"{r.name} is marked attached to {r.is_attached_to} but lacks a direct door.",
                            suggested_fix=f"Place {r.name} adjacent to {r.is_attached_to} with a connecting door.",
                        )
                    )
        for f_idx in range(layout.floors - 1):
            st_lo = next((r for r in rooms if r.floor == f_idx and r.room_type == "staircase"), None)
            st_hi = next((r for r in rooms if r.floor == f_idx + 1 and r.room_type == "staircase"), None)
            if st_lo and st_hi:
                drift = max(
                    abs(st_lo.x - st_hi.x),
                    abs(st_lo.y - st_hi.y),
                    abs(st_lo.width - st_hi.width),
                    abs(st_lo.height - st_hi.height),
                )
                if drift > 0.1:
                    issues.append(
                        CriticIssue(
                            severity="error",
                            code="STAIRCASE_MISALIGNED",
                            room_ids=[st_lo.id, st_hi.id],
                            message=f"Staircase shaft drifts by {drift:.2f} ft between Floor {f_idx} and Floor {f_idx + 1}.",
                            suggested_fix="Pin staircase (x, y, width, height) identically across every floor.",
                        )
                    )

        # 7C. Wet-wall plumbing stack advisory check (WARNING)
        lower_wet = [r for r in rooms if r.floor == 0 and r.room_type in {"toilet", "bathroom", "kitchen", "utility"}]
        if lower_wet:
            for r in rooms:
                if r.floor > 0 and r.room_type in {"toilet", "bathroom"}:
                    min_d = min(((r.cx - lw.cx) ** 2 + (r.cy - lw.cy) ** 2) ** 0.5 for lw in lower_wet)
                    if min_d > 6.5:
                        issues.append(
                            CriticIssue(
                                severity="warning",
                                code="WET_STACK_MISALIGNED",
                                room_ids=[r.id],
                                message=f"Floor {r.floor} {r.name} is {min_d:.1f} ft away from any ground-floor wet wall.",
                                suggested_fix="Align upper-floor toilets closer to ground-floor toilets/kitchen to reduce plumbing runs.",
                            )
                        )
    else:
        reachable, unreachable, privacy_violations = door_graph_bfs_reachability(rooms, layout.doors, entry_id)
    for rid in privacy_violations:
        rm = by_id[rid]
        issues.append(
            CriticIssue(
                severity="error",
                code="BEDROOM_PASS_THROUGH",
                room_ids=[rid],
                message=f"Reaching {rm.name} requires passing through a private bedroom, toilet, or kitchen.",
                suggested_fix=f"Connect {rm.name} directly to the Hallway Spine or Living/Dining hub.",
            )
        )
    for room_id in unreachable:
        room = by_id[room_id]
        if room_id in privacy_violations:
            continue
        issues.append(
            CriticIssue(
                severity="error",
                code="UNREACHABLE_ROOM",
                room_ids=[room_id],
                message=f"{room.name} is unreachable through actual placed doors from the main entrance.",
                suggested_fix=f"Place {room.name} adjacent to the Hallway Spine or Living/Dining hub.",
            )
        )

    # 8. Real-world size hierarchy check: Living Room should be >= largest Bedroom
    living_rooms = [r for r in rooms if r.room_type == "living"]
    bed_rooms = [r for r in rooms if r.room_type in {"master_bedroom", "bedroom"}]
    if living_rooms and bed_rooms:
        liv_area = living_rooms[0].area_sqft
        max_bed = max(bed_rooms, key=lambda b: b.area_sqft)
        if liv_area < max_bed.area_sqft * 0.95:
            issues.append(
                CriticIssue(
                    severity="warning",
                    code="SIZE_HIERARCHY",
                    room_ids=[living_rooms[0].id, max_bed.id],
                    message=(
                        f"{living_rooms[0].name} ({liv_area:.0f} sq.ft) is smaller than "
                        f"{max_bed.name} ({max_bed.area_sqft:.0f} sq.ft)."
                    ),
                    suggested_fix="Increase Living Room proportion so it serves as the primary social space.",
                )
            )

    # 9. Adjacency preference satisfaction
    adj_graph = build_adjacency_graph(rooms)
    adj_satisfied = 0
    adj_total = 0
    for rule in adjacencies:
        if rule.room_a not in by_id or rule.room_b not in by_id:
            continue
        adj_total += 1
        nbrs_a = {nid for nid, _len, _seg in adj_graph.get(rule.room_a, [])}
        if rule.relation in {"adjacent", "attached"}:
            if rule.room_b in nbrs_a:
                adj_satisfied += 1
            else:
                issues.append(
                    CriticIssue(
                        severity="warning",
                        code="ADJACENCY_MISSED",
                        room_ids=[rule.room_a, rule.room_b],
                        message=(
                            f"Preferred {rule.relation} link between {by_id[rule.room_a].name} and "
                            f"{by_id[rule.room_b].name} was not achieved."
                        ),
                        suggested_fix=(
                            f"Place {by_id[rule.room_a].name} and {by_id[rule.room_b].name} in the same or neighboring zone."
                        ),
                    )
                )
        elif rule.relation == "near":
            ra, rb = by_id[rule.room_a], by_id[rule.room_b]
            dist = ((ra.cx - rb.cx) ** 2 + (ra.cy - rb.cy) ** 2) ** 0.5
            max_near = max(layout.active_envelope.width, layout.active_envelope.height) * 0.65
            if rule.room_b in nbrs_a or dist <= max_near:
                adj_satisfied += 1
            else:
                issues.append(
                    CriticIssue(
                        severity="info",
                        code="NEAR_PREFERENCE",
                        room_ids=[rule.room_a, rule.room_b],
                        message=f"{ra.name} and {rb.name} are farther apart than preferred ({dist:.1f} ft).",
                    )
                )
        elif rule.relation == "separate":
            if rule.room_b not in nbrs_a:
                adj_satisfied += 1
            else:
                issues.append(
                    CriticIssue(
                        severity="warning",
                        code="SEPARATION_MISSED",
                        room_ids=[rule.room_a, rule.room_b],
                        message=f"{by_id[rule.room_a].name} and {by_id[rule.room_b].name} share a wall despite 'separate' preference.",
                    )
                )

    # 10. Audit extracted Hard vs Soft SpatialIntent constraints explicitly
    constraint_audit: list[ExtractedConstraint] = []
    hard_ok = 0
    hard_total = 0
    soft_ok = 0
    soft_total = 0

    if brief is not None and brief.intent is not None:
        env = layout.active_envelope
        env_cx = env.x + env.width / 2.0
        env_cy = env.y + env.height / 2.0

        def _find_room(key: str):
            return next((r for r in rooms if r.id == key or r.room_type == key), None)

        all_c = list(brief.intent.hard_constraints) + list(brief.intent.soft_constraints)
        for c in all_c:
            sat = True
            note = "Satisfied"
            if c.category == "exclusion":
                t = c.target_rooms[0] if c.target_rooms else ""
                if t == "hallway":
                    sat = all(r.room_type != "corridor" for r in rooms)
                elif t == "attached_bath":
                    sat = all(r.is_attached_to is None and "master_toilet" not in r.id for r in rooms)
                else:
                    sat = all(r.room_type != t for r in rooms)
                note = "Excluded cleanly" if sat else "Excluded item still present"
            elif c.category == "room_count" and c.numeric_value is not None:
                t = c.target_rooms[0] if c.target_rooms else ""
                if t == "bedroom":
                    actual = sum(1 for r in rooms if r.room_type in {"bedroom", "master_bedroom"})
                else:
                    actual = sum(1 for r in rooms if r.room_type in {"toilet", "bathroom"})
                sat = actual == int(c.numeric_value)
                note = f"{actual} placed (requested {int(c.numeric_value)})"
            elif c.category == "total_area" and c.numeric_value is not None:
                if c.numeric_value > layout.buildable.area_sqft + 1.0:
                    sat = False
                    note = f"Exceeds max legal buildable area ({layout.buildable.area_sqft:.0f} sq.ft)"
                else:
                    diff_pct = abs(env.area_sqft - c.numeric_value) / max(c.numeric_value, 1.0)
                    sat = diff_pct <= 0.16
                    note = f"Enclosed {env.area_sqft:.0f} sq.ft vs target {c.numeric_value:.0f} sq.ft"
            elif c.category in {"area", "dimensions"} and c.target_rooms and c.numeric_value is not None:
                rm = _find_room(c.target_rooms[0])
                if rm is None:
                    sat = False
                    note = "Room not found"
                else:
                    diff_pct = abs(rm.area_sqft - c.numeric_value) / max(c.numeric_value, 1.0)
                    sat = diff_pct <= 0.25 or rm.area_sqft >= c.numeric_value * 0.85
                    note = f"{rm.area_sqft:.0f} sq.ft vs target {c.numeric_value:.0f} sq.ft"
            elif c.category == "position" and c.target_rooms:
                rm = _find_room(c.target_rooms[0])
                if rm is None:
                    sat = False
                    note = "Room not found"
                else:
                    hint = brief.intent.position_hints.get(c.target_rooms[0], "")
                    if hint == "left":
                        sat = rm.cx <= env_cx + 0.5
                    elif hint == "right":
                        sat = rm.cx >= env_cx - 0.5
                    elif hint == "front":
                        sat = rm.cy <= env_cy + 1.0
                    elif hint == "back":
                        sat = rm.cy >= env_cy - 1.0
                    note = f"Placed on {'left' if rm.cx < env_cx else 'right'} / {'front' if rm.cy < env_cy else 'back'}"
            elif c.category == "adjacency" and len(c.target_rooms) >= 2:
                ra = _find_room(c.target_rooms[0])
                rb = _find_room(c.target_rooms[1])
                if ra and rb:
                    sat = rb.id in {nid for nid, _l, _s in adj_graph.get(ra.id, [])}
                    note = "Shared wall achieved" if sat else "Not sharing a wall"
            elif c.category == "separation" and len(c.target_rooms) >= 2:
                ra = _find_room(c.target_rooms[0])
                rb = _find_room(c.target_rooms[1])
                if ra and rb:
                    sat = rb.id not in {nid for nid, _l, _s in adj_graph.get(ra.id, [])}
                    note = "Separated cleanly" if sat else "Still sharing a wall"
            elif c.category == "daylight":
                hab = [r for r in rooms if r.room_type in {"living", "master_bedroom", "bedroom", "kitchen"}]
                win_rooms = {w.room_id for w in layout.windows}
                covered = sum(1 for r in hab if r.id in win_rooms)
                sat = covered >= max(1, len(hab) - 1)
                note = f"{covered}/{len(hab)} habitable rooms with exterior windows ({len(layout.windows)} total)"
            elif c.category == "flow":
                arches = sum(1 for d in layout.doors if d.opening_type == "open_arch")
                sat = arches >= 1
                note = f"{arches} wide open archway(s)"
            elif c.category == "privacy":
                sat = single_entry_bedrooms_ok and len(privacy_violations) == 0
                note = "1-entry bedrooms + zero pass-throughs" if sat else "Privacy check flagged"

            constraint_audit.append(c.model_copy(update={"satisfied": sat, "status_note": note}))
            if c.kind == "hard":
                hard_total += 1
                if sat:
                    hard_ok += 1
            else:
                soft_total += 1
                if sat:
                    soft_ok += 1

    hard_errors = sum(1 for i in issues if i.severity == "error")
    warnings = sum(1 for i in issues if i.severity == "warning")

    score = 100.0
    score -= hard_errors * 20.0
    score -= warnings * 5.0
    if adj_total > 0:
        score -= (1.0 - (adj_satisfied / adj_total)) * 10.0
    score = max(0.0, min(100.0, round(score, 1)))

    passed = hard_errors == 0
    door_badge = "Single-entry bedrooms OK" if single_entry_bedrooms_ok else "Door limit violated"
    status_label = "PASSED" if passed else f"FAILED ({hard_errors} error(s))"
    summary = (
        f"Spatial Critic {status_label} — Score {score}/100 | "
        f"Hard {hard_ok}/{hard_total} | Soft {soft_ok}/{soft_total} | "
        f"{len(reachable)}/{len(rooms)} reachable | {door_badge} | {warnings} warning(s)."
    )

    return CriticResult(
        passed=passed,
        score=score,
        hard_errors=hard_errors,
        warnings=warnings,
        reachable_rooms=reachable,
        unreachable_rooms=unreachable,
        adjacency_satisfied=adj_satisfied,
        adjacency_total=adj_total,
        door_counts=door_counts,
        single_entry_bedrooms_ok=single_entry_bedrooms_ok,
        hard_constraints_satisfied=(hard_ok, hard_total),
        soft_constraints_satisfied=(soft_ok, soft_total),
        constraint_audit=constraint_audit,
        issues=issues,
        summary=summary,
    )
