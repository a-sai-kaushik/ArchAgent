"""Shared-wall adjacency graph & strict door-aware BFS reachability using Shapely."""

from __future__ import annotations

from collections import deque

from shapely.geometry import LineString, Polygon

from archagent.schemas import DoorOpening, PlacedRoom
from archagent.standards import (
    CIRCULATION_HUB_TYPES,
    MIN_DOOR_SHARED_EDGE_FT,
    PASS_THROUGH_BLOCKED_TYPES,
)

__all__ = [
    "CIRCULATION_HUB_TYPES",
    "MIN_DOOR_SHARED_EDGE_FT",
    "PASS_THROUGH_BLOCKED_TYPES",
    "bfs_reachability",
    "build_adjacency_graph",
    "door_graph_bfs_reachability",
    "find_entry_room_id",
    "room_to_polygon",
    "shared_edge_segment",
]


def room_to_polygon(room: PlacedRoom) -> Polygon:
    """Convert a PlacedRoom rectangle to a Shapely Polygon."""
    return Polygon(
        [
            (room.x, room.y),
            (room.x2, room.y),
            (room.x2, room.y2),
            (room.x, room.y2),
        ]
    )


def shared_edge_segment(
    room_a: PlacedRoom,
    room_b: PlacedRoom,
    tol: float = 0.05,
) -> tuple[LineString | None, float]:
    """Return the shared 1D edge segment and its length between two axis-aligned rooms."""
    if abs(room_a.x2 - room_b.x) <= tol or abs(room_b.x2 - room_a.x) <= tol:
        x_edge = room_a.x2 if abs(room_a.x2 - room_b.x) <= tol else room_a.x
        y_lo = max(room_a.y, room_b.y)
        y_hi = min(room_a.y2, room_b.y2)
        if y_hi - y_lo > tol:
            return LineString([(x_edge, y_lo), (x_edge, y_hi)]), round(y_hi - y_lo, 4)

    if abs(room_a.y2 - room_b.y) <= tol or abs(room_b.y2 - room_a.y) <= tol:
        y_edge = room_a.y2 if abs(room_a.y2 - room_b.y) <= tol else room_a.y
        x_lo = max(room_a.x, room_b.x)
        x_hi = min(room_a.x2, room_b.x2)
        if x_hi - x_lo > tol:
            return LineString([(x_lo, y_edge), (x_hi, y_edge)]), round(x_hi - x_lo, 4)

    return None, 0.0


def build_adjacency_graph(
    rooms: list[PlacedRoom],
    min_shared_ft: float = MIN_DOOR_SHARED_EDGE_FT,
) -> dict[str, list[tuple[str, float, LineString]]]:
    """Build undirected adjacency graph where edges represent valid shared walls for doors."""
    graph: dict[str, list[tuple[str, float, LineString]]] = {r.id: [] for r in rooms}
    for i in range(len(rooms)):
        for j in range(i + 1, len(rooms)):
            seg, length = shared_edge_segment(rooms[i], rooms[j])
            if seg is not None and length >= min_shared_ft:
                graph[rooms[i].id].append((rooms[j].id, length, seg))
                graph[rooms[j].id].append((rooms[i].id, length, seg))
    return graph


def find_entry_room_id(rooms: list[PlacedRoom]) -> str | None:
    """Identify the primary entrance room (foyer/living/dining on front edge)."""
    if not rooms:
        return None
    min_y = min(r.y for r in rooms)
    front_rooms = [r for r in rooms if abs(r.y - min_y) <= 1.0]
    for rtype in ("foyer", "living", "dining", "corridor"):
        matches = [r for r in front_rooms if r.room_type == rtype]
        if matches:
            return matches[0].id
    for rtype in ("foyer", "living", "dining", "corridor", "parking"):
        matches = [r for r in rooms if r.room_type == rtype]
        if matches:
            return matches[0].id
    return front_rooms[0].id if front_rooms else rooms[0].id


def bfs_reachability(
    rooms: list[PlacedRoom],
    adjacency: dict[str, list[tuple[str, float, LineString]]] | None = None,
    entry_room_id: str | None = None,
) -> tuple[list[str], list[str], dict[str, str | None]]:
    """Run BFS over shared walls prohibiting pass-through via private bedrooms/toilets/kitchens."""
    if not rooms:
        return [], [], {}

    by_id = {r.id: r for r in rooms}
    graph = adjacency if adjacency is not None else build_adjacency_graph(rooms)
    start = entry_room_id or find_entry_room_id(rooms)
    if not start or start not in by_id:
        return [], [r.id for r in rooms], {}

    visited: set[str] = {start}
    parent: dict[str, str | None] = {start: None}
    queue: deque[str] = deque([start])

    hub_priority = {"foyer": 0, "living": 1, "dining": 2, "corridor": 3, "courtyard": 4, "parking": 5}

    while queue:
        curr_id = queue.popleft()
        curr_room = by_id[curr_id]

        # Only circulation/public hubs may expand onward (except kitchen->utility)
        if curr_id != start and curr_room.room_type in PASS_THROUGH_BLOCKED_TYPES:
            if curr_room.room_type == "kitchen":
                for nbr_id, _elen, _seg in graph.get(curr_id, []):
                    if nbr_id not in visited and by_id[nbr_id].room_type == "utility":
                        visited.add(nbr_id)
                        parent[nbr_id] = curr_id
            elif curr_room.room_type in {"bedroom", "master_bedroom"}:
                for nbr_id, _elen, _seg in graph.get(curr_id, []):
                    if nbr_id not in visited and by_id[nbr_id].is_attached_to == curr_id:
                        visited.add(nbr_id)
                        parent[nbr_id] = curr_id
            continue

        neighbors = sorted(
            graph.get(curr_id, []),
            key=lambda item: (hub_priority.get(by_id[item[0]].room_type, 10), -item[1]),
        )
        for nbr_id, _edge_len, _seg in neighbors:
            if nbr_id in visited:
                continue
            nbr_room = by_id[nbr_id]
            if nbr_room.is_attached_to and nbr_room.is_attached_to in by_id and curr_id != nbr_room.is_attached_to:
                parent_links = {x[0] for x in graph.get(nbr_room.is_attached_to, [])}
                if nbr_id in parent_links:
                    continue
            visited.add(nbr_id)
            parent[nbr_id] = curr_id
            queue.append(nbr_id)

    reachable = [r.id for r in rooms if r.id in visited]
    unreachable = [r.id for r in rooms if r.id not in visited]
    return reachable, unreachable, parent


def door_graph_bfs_reachability(
    rooms: list[PlacedRoom],
    doors: list[DoorOpening],
    entry_room_id: str | None = None,
) -> tuple[list[str], list[str], list[str]]:
    """Verify reachability strictly through ACTUAL placed doors/open_arches.

    Returns (reachable_ids, unreachable_ids, privacy_violation_room_ids).
    """
    if not rooms:
        return [], [], []

    by_id = {r.id: r for r in rooms}
    main_door = next((d for d in doors if d.is_main_entrance), None)
    start = entry_room_id or (main_door.room_a if main_door else find_entry_room_id(rooms))
    if not start or start not in by_id:
        return [], [r.id for r in rooms], []

    adj: dict[str, list[str]] = {r.id: [] for r in rooms}
    for d in doors:
        if d.room_a in by_id and d.room_b and d.room_b in by_id:
            adj[d.room_a].append(d.room_b)
            adj[d.room_b].append(d.room_a)

    visited: set[str] = {start}
    queue: deque[str] = deque([start])
    violations: list[str] = []

    while queue:
        curr_id = queue.popleft()
        curr_room = by_id[curr_id]

        for nbr_id in adj.get(curr_id, []):
            if nbr_id in visited:
                continue
            nbr_room = by_id[nbr_id]

            # Check if traversing through a private/blocked room to reach an unrelated room
            if curr_id != start and curr_room.room_type in PASS_THROUGH_BLOCKED_TYPES:
                allowed_child = (
                    (curr_room.room_type in {"bedroom", "master_bedroom"} and nbr_room.is_attached_to == curr_id)
                    or (curr_room.room_type == "kitchen" and nbr_room.room_type == "utility")
                )
                if not allowed_child:
                    violations.append(nbr_id)
                    continue

            visited.add(nbr_id)
            queue.append(nbr_id)

    reachable = [r.id for r in rooms if r.id in visited]
    unreachable = [r.id for r in rooms if r.id not in visited]
    return reachable, unreachable, violations
