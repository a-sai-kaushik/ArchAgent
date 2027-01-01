"""2D architectural blueprint SVG renderer consuming the canonical FloorPlanLayout JSON."""

from __future__ import annotations

import math

import svgwrite

from archagent.schemas import ComplianceReport, CriticResult, FloorPlanLayout, RoomType

ROOM_COLORS: dict[RoomType, str] = {
    "living": "#E8F1FA",
    "foyer": "#EEF4FA",
    "dining": "#F5EFE3",
    "kitchen": "#FCECD9",
    "pantry": "#FBE5C8",
    "store": "#ECE7DF",
    "utility": "#F2EDE7",
    "master_bedroom": "#EAE6F7",
    "bedroom": "#EFEBF9",
    "study": "#E6F4EE",
    "toilet": "#E0F2F4",
    "bathroom": "#E0F2F4",
    "pooja": "#FFF4D6",
    "courtyard": "#E4F4E2",
    "parking": "#EAECEF",
    "balcony": "#EDF5EA",
    "corridor": "#F3F4F6",
    "staircase": "#E8ECEF",
}

_FACING_LABEL = {
    "N": "NORTH ROAD",
    "S": "SOUTH ROAD",
    "E": "EAST ROAD",
    "W": "WEST ROAD",
    "NE": "NORTH-EAST ROAD",
    "NW": "NORTH-WEST ROAD",
    "SE": "SOUTH-EAST ROAD",
    "SW": "SOUTH-WEST ROAD",
}


def render_blueprint_svg(
    layout: FloorPlanLayout,
    compliance: ComplianceReport | None = None,
    critic: CriticResult | None = None,
    title: str = "ArchAgent Floor Plan Blueprint",
    floor: int = 0,
) -> str:
    """Render a clean architectural 2D SVG blueprint for one floor with schedule, compass, and dimensions."""
    floor_rooms = [r for r in layout.rooms if r.floor == floor] or list(layout.rooms)
    floor_walls = [w for w in layout.walls if w.floor == floor] or list(layout.walls)
    floor_doors = [d for d in layout.doors if d.floor == floor]
    floor_windows = [win for win in layout.windows if win.floor == floor]
    floor_label = "Single Floor" if layout.floors == 1 else ("Ground Floor (G)" if floor == 0 else f"Floor {floor} ({floor}F)")
    layout = layout.model_copy(update={"rooms": floor_rooms, "walls": floor_walls, "doors": floor_doors, "windows": floor_windows})
    scale = 18.0  # pixels per foot
    pad_left = 68.0
    pad_right = 56.0
    pad_top = 104.0
    pad_bottom = 90.0
    panel_w = 310.0

    plan_w_px = layout.plot_width_ft * scale
    plan_h_px = layout.plot_length_ft * scale

    canvas_w = pad_left + plan_w_px + pad_right + panel_w
    canvas_h = max(660.0, pad_top + plan_h_px + pad_bottom)

    # Convert architectural feet (y=0 bottom/front road) -> SVG pixels (y down)
    def px(x_ft: float) -> float:
        return pad_left + x_ft * scale

    def py(y_ft: float) -> float:
        return pad_top + (layout.plot_length_ft - y_ft) * scale

    dwg = svgwrite.Drawing(
        size=(f"{canvas_w:.0f}px", f"{canvas_h:.0f}px"),
        viewBox=f"0 0 {canvas_w:.0f} {canvas_h:.0f}",
        font_family="Segoe UI, Arial, sans-serif",
    )

    # Background & border
    dwg.add(dwg.rect((0, 0), (canvas_w, canvas_h), fill="#FAFBFD"))
    dwg.add(dwg.rect((12, 12), (canvas_w - 24, canvas_h - 24), fill="none", stroke="#CBD5E1", stroke_width=1.2, rx=8))

    # Header bar
    dwg.add(dwg.text(title, insert=(30, 42), font_size="20px", font_weight="700", fill="#0F172A"))
    subtitle = (
        f"Plot {layout.plot_width_ft:.1f} x {layout.plot_length_ft:.1f} ft "
        f"({layout.plot_width_ft * layout.plot_length_ft:.0f} sq.ft)  |  "
        f"Facing: {layout.facing}  |  Buildable: {layout.buildable.width:.1f} x {layout.buildable.height:.1f} ft "
        f"({layout.buildable.area_sqft:.0f} sq.ft)  |  {floor_label}"
    )
    dwg.add(dwg.text(subtitle, insert=(30, 64), font_size="12px", fill="#475569"))

    # Subtle 5-ft drafting grid inside plot
    gx = 0.0
    while gx <= layout.plot_width_ft + 0.01:
        dwg.add(
            dwg.line(
                (px(gx), py(0)),
                (px(gx), py(layout.plot_length_ft)),
                stroke="#E2E8F0",
                stroke_width=0.5,
            )
        )
        gx += 5.0
    gy = 0.0
    while gy <= layout.plot_length_ft + 0.01:
        dwg.add(
            dwg.line(
                (px(0), py(gy)),
                (px(layout.plot_width_ft), py(gy)),
                stroke="#E2E8F0",
                stroke_width=0.5,
            )
        )
        gy += 5.0

    # Road strip at bottom (y < 0)
    road_h = 34.0
    dwg.add(dwg.rect((px(0), py(0) + 10), (plan_w_px, road_h), fill="#E2E8F0", stroke="#94A3B8", stroke_width=0.8))
    dwg.add(
        dwg.text(
            _FACING_LABEL.get(layout.facing, f"{layout.facing} ROAD"),
            insert=(px(layout.plot_width_ft / 2), py(0) + 32),
            text_anchor="middle",
            font_size="11px",
            font_weight="700",
            letter_spacing="1.5px",
            fill="#334155",
        )
    )

    # Outer plot boundary (dashed)
    dwg.add(
        dwg.rect(
            (px(0), py(layout.plot_length_ft)),
            (plan_w_px, plan_h_px),
            fill="none",
            stroke="#334155",
            stroke_width=1.4,
            stroke_dasharray="7,4",
        )
    )

    # Setback area tint & Open Lawn / Garden buffer when human-scale envelope < buildable
    env = layout.active_envelope
    dwg.add(
        dwg.rect(
            (px(layout.buildable.x), py(layout.buildable.y + layout.buildable.height)),
            (layout.buildable.width * scale, layout.buildable.height * scale),
            fill="#ECF7EA" if (layout.footprint and layout.footprint.area_sqft < layout.buildable.area_sqft - 40.0) else "#FFFFFF",
            stroke="#64748B",
            stroke_width=1.0,
            stroke_dasharray="4,3" if (layout.footprint and layout.footprint.area_sqft < layout.buildable.area_sqft - 40.0) else "none",
        )
    )
    if layout.footprint and layout.footprint.area_sqft < layout.buildable.area_sqft - 40.0:
        dwg.add(
            dwg.text(
                "OPEN LAWN / GARDEN",
                insert=(px(layout.buildable.x + layout.buildable.width / 2), py(layout.buildable.y + layout.buildable.height - 1.8)),
                text_anchor="middle",
                font_size="10px",
                font_weight="700",
                letter_spacing="1.2px",
                fill="#15803D",
            )
        )
    # Fit building outline strictly to THIS floor's rooms (no unrequested auto-terrace box!)
    if floor_rooms:
        fx0 = min(r.x for r in floor_rooms)
        fy0 = min(r.y for r in floor_rooms)
        fx1 = max(r.x2 for r in floor_rooms)
        fy1 = max(r.y2 for r in floor_rooms)
    else:
        fx0, fy0, fx1, fy1 = env.x, env.y, env.x + env.width, env.y + env.height

    dwg.add(
        dwg.rect(
            (px(fx0), py(fy1)),
            ((fx1 - fx0) * scale, (fy1 - fy0) * scale),
            fill="#FFFFFF",
            stroke="#334155",
            stroke_width=1.0,
        )
    )

    # Room fills & labels
    for r in layout.rooms:
        rx = px(r.x)
        ry = py(r.y2)
        rw = r.width * scale
        rh = r.height * scale
        is_terrace = "terrace" in r.id.lower() or "terrace" in r.name.lower()
        fill = "#EFECE6" if is_terrace else ROOM_COLORS.get(r.room_type, "#F8FAFC")
        dwg.add(dwg.rect((rx, ry), (rw, rh), fill=fill, stroke="none"))

        # Architectural open terrace: stone-tile grid hatching + dashed parapet edge
        if is_terrace:
            tile_ft = 2.5
            gx_t = r.x + tile_ft
            while gx_t < r.x2 - 0.1:
                dwg.add(dwg.line((px(gx_t), py(r.y)), (px(gx_t), py(r.y2)), stroke="#CBD5E1", stroke_width=0.75))
                gx_t += tile_ft
            gy_t = r.y + tile_ft
            while gy_t < r.y2 - 0.1:
                dwg.add(dwg.line((px(r.x), py(gy_t)), (px(r.x2), py(gy_t)), stroke="#CBD5E1", stroke_width=0.75))
                gy_t += tile_ft
            dwg.add(
                dwg.rect(
                    (rx + 2, ry + 2),
                    (max(1.0, rw - 4), max(1.0, rh - 4)),
                    fill="none",
                    stroke="#64748B",
                    stroke_width=1.2,
                    stroke_dasharray="5,3",
                )
            )

        # Architectural staircase: dog-leg (U-turn) 2-flight stairs on multi-floor shafts (>= 5.5 ft wide)
        # so upper flights never block arrival landings, and clean arrival void on top floor!
        if r.room_type == "staircase":
            is_top_floor = layout.floors > 1 and r.floor >= layout.floors - 1
            if is_top_floor:
                # Top floor: NO climbing arrow to nowhere — clean open stairwell void + safety rail + FROM label
                dwg.add(
                    dwg.rect(
                        (px(r.x + 0.25), py(r.y2 - 0.25)),
                        ((r.width - 0.5) * scale, (r.height - 0.5) * scale),
                        fill="#F1F5F9",
                        stroke="#475569",
                        stroke_width=1.1,
                        stroke_dasharray="4,3",
                    )
                )
                dwg.add(dwg.line((px(r.x + 0.3), py(r.y + 0.3)), (px(r.x2 - 0.3), py(r.y2 - 0.3)), stroke="#94A3B8", stroke_width=0.9))
                dwg.add(dwg.line((px(r.x + 0.3), py(r.y2 - 0.3)), (px(r.x2 - 0.3), py(r.y + 0.3)), stroke="#94A3B8", stroke_width=0.9))
                from_lbl = "FROM G (DN)" if r.floor == 1 else f"FROM {r.floor - 1}F (DN)"
                dwg.add(
                    dwg.text(
                        from_lbl,
                        insert=(px(r.cx), py(r.cy) - 16),
                        text_anchor="middle",
                        font_size="7.5px",
                        font_weight="700",
                        fill="#0F766E",
                    )
                )
            else:
                along_y = r.height >= r.width
                span = r.height if along_y else r.width
                cross = r.width if along_y else r.height
                landing_ft = min(2.8, span * 0.24)
                run_ft = max(2.0, span - 2.0 * landing_ft)
                st_door = next(
                    (d for d in layout.doors if d.floor == r.floor and (d.room_a == r.id or d.room_b == r.id)),
                    None,
                )
                reverse_dir = False
                if st_door is not None:
                    d_coord = st_door.y if along_y else st_door.x
                    r_mid = r.cy if along_y else r.cx
                    reverse_dir = d_coord > r_mid

                use_dogleg = layout.floors > 1 and cross >= 5.5
                if use_dogleg:
                    # Two-flight U-turn (dog-leg): Flight 1 goes UP to mid-landing; Flight 2 returns UP to upper landing!
                    steps_half = max(5, min(7, int(run_ft / 0.95)))
                    if along_y:
                        # Dividing guardrail between Flight 1 and Flight 2
                        dwg.add(dwg.line((px(r.cx), py(r.y + landing_ft)), (px(r.cx), py(r.y2 - landing_ft)), stroke="#0F172A", stroke_width=1.4))
                        for si in range(steps_half + 1):
                            ty_ft = r.y + landing_ft + (run_ft * si / steps_half)
                            dwg.add(dwg.line((px(r.x + 0.15), py(ty_ft)), (px(r.cx - 0.1), py(ty_ft)), stroke="#64748B", stroke_width=0.9))
                            dwg.add(dwg.line((px(r.cx + 0.1), py(ty_ft)), (px(r.x2 - 0.15), py(ty_ft)), stroke="#64748B", stroke_width=0.9))
                        f1_x = px(r.x + r.width * 0.25)
                        f2_x = px(r.x + r.width * 0.75)
                        y_lo = r.y + landing_ft * 0.55
                        y_hi = r.y2 - landing_ft * 0.55
                        y_a, y_b = (y_hi, y_lo) if reverse_dir else (y_lo, y_hi)
                        hd1 = 1 if reverse_dir else -1
                        dwg.add(dwg.line((f1_x, py(y_a)), (f1_x, py(y_b)), stroke="#0F766E", stroke_width=1.3))
                        dwg.add(dwg.line((f1_x, py(y_b)), (f2_x, py(y_b)), stroke="#0F766E", stroke_width=1.1, stroke_dasharray="3,2"))
                        dwg.add(dwg.line((f2_x, py(y_b)), (f2_x, py(y_a)), stroke="#0F766E", stroke_width=1.3))
                        dwg.add(dwg.polyline([(f2_x - 3.5, py(y_a) + hd1 * 5.5), (f2_x, py(y_a)), (f2_x + 3.5, py(y_a) + hd1 * 5.5)], fill="none", stroke="#0F766E", stroke_width=1.3))
                        dwg.add(dwg.text("UP", insert=(f1_x, py((y_a + y_b) / 2.0)), text_anchor="middle", font_size="6.8px", font_weight="700", fill="#0F766E"))
                    else:
                        dwg.add(dwg.line((px(r.x + landing_ft), py(r.cy)), (px(r.x2 - landing_ft), py(r.cy)), stroke="#0F172A", stroke_width=1.4))
                        for si in range(steps_half + 1):
                            tx_ft = r.x + landing_ft + (run_ft * si / steps_half)
                            dwg.add(dwg.line((px(tx_ft), py(r.y + 0.15)), (px(tx_ft), py(r.cy - 0.1)), stroke="#64748B", stroke_width=0.9))
                            dwg.add(dwg.line((px(tx_ft), py(r.cy + 0.1)), (px(tx_ft), py(r.y2 - 0.15)), stroke="#64748B", stroke_width=0.9))
                        f1_y = py(r.y + r.height * 0.25)
                        f2_y = py(r.y + r.height * 0.75)
                        x_lo = r.x + landing_ft * 0.55
                        x_hi = r.x2 - landing_ft * 0.55
                        x_a, x_b = (x_hi, x_lo) if reverse_dir else (x_lo, x_hi)
                        hd1 = -1 if reverse_dir else 1
                        dwg.add(dwg.line((px(x_a), f1_y), (px(x_b), f1_y), stroke="#0F766E", stroke_width=1.3))
                        dwg.add(dwg.line((px(x_b), f1_y), (px(x_b), f2_y), stroke="#0F766E", stroke_width=1.1, stroke_dasharray="3,2"))
                        dwg.add(dwg.line((px(x_b), f2_y), (px(x_a), f2_y), stroke="#0F766E", stroke_width=1.3))
                        dwg.add(dwg.polyline([(px(x_a) + hd1 * 5.5, f2_y - 3.5), (px(x_a), f2_y), (px(x_a) + hd1 * 5.5, f2_y + 3.5)], fill="none", stroke="#0F766E", stroke_width=1.3))
                else:
                    steps = max(7, min(12, int(run_ft / 0.85)))
                    if along_y:
                        for si in range(steps + 1):
                            ty_ft = r.y + landing_ft + (run_ft * si / steps)
                            dwg.add(dwg.line((px(r.x + 0.15), py(ty_ft)), (px(r.x2 - 0.15), py(ty_ft)), stroke="#64748B", stroke_width=0.9))
                        y_start = r.y2 - landing_ft * 0.6 if reverse_dir else r.y + landing_ft * 0.6
                        y_end = r.y + landing_ft * 0.6 if reverse_dir else r.y2 - landing_ft * 0.6
                        head_dir = 1 if reverse_dir else -1  # SVG y increases downward
                        dwg.add(dwg.line((px(r.cx), py(y_start)), (px(r.cx), py(y_end)), stroke="#0F766E", stroke_width=1.4))
                        dwg.add(
                            dwg.polyline(
                                [
                                    (px(r.cx) - 4, py(y_end) - head_dir * 6),
                                    (px(r.cx), py(y_end)),
                                    (px(r.cx) + 4, py(y_end) - head_dir * 6),
                                ],
                                fill="none",
                                stroke="#0F766E",
                                stroke_width=1.4,
                            )
                        )
                    else:
                        for si in range(steps + 1):
                            tx_ft = r.x + landing_ft + (run_ft * si / steps)
                            dwg.add(dwg.line((px(tx_ft), py(r.y + 0.15)), (px(tx_ft), py(r.y2 - 0.15)), stroke="#64748B", stroke_width=0.9))
                        x_start = r.x2 - landing_ft * 0.6 if reverse_dir else r.x + landing_ft * 0.6
                        x_end = r.x + landing_ft * 0.6 if reverse_dir else r.x2 - landing_ft * 0.6
                        head_dir = -1 if reverse_dir else 1
                        dwg.add(dwg.line((px(x_start), py(r.cy)), (px(x_end), py(r.cy)), stroke="#0F766E", stroke_width=1.4))
                        dwg.add(
                            dwg.polyline(
                                [
                                    (px(x_end) - head_dir * 6, py(r.cy) - 4),
                                    (px(x_end), py(r.cy)),
                                    (px(x_end) - head_dir * 6, py(r.cy) + 4),
                                ],
                                fill="none",
                                stroke="#0F766E",
                                stroke_width=1.4,
                            )
                        )

        # Courtyard hatch lines
        if r.room_type == "courtyard":
            dwg.add(dwg.line((rx + 4, ry + 4), (rx + rw - 4, ry + rh - 4), stroke="#86EFAC", stroke_width=1.0, stroke_dasharray="4,3"))
            dwg.add(dwg.line((rx + rw - 4, ry + 4), (rx + 4, ry + rh - 4), stroke="#86EFAC", stroke_width=1.0, stroke_dasharray="4,3"))

        # Car Parking bay markings (dashed vehicle stall + entry arrow pointing in from the road!)
        if r.room_type == "parking" and rw >= 70 and rh >= 80:
            bay_w = min(rw - 24, 6.8 * scale)
            bay_h = min(rh - 26, 13.5 * scale)
            bx = rx + (rw - bay_w) / 2.0
            by = ry + (rh - bay_h) / 2.0
            dwg.add(
                dwg.rect(
                    (bx, by),
                    (bay_w, bay_h),
                    rx=8,
                    fill="#F8FAFC",
                    fill_opacity="0.55",
                    stroke="#64748B",
                    stroke_width=1.1,
                    stroke_dasharray="6,4",
                )
            )
            # Subtle windshield & rear-window lines indicating a parked car facing inward
            dwg.add(dwg.line((bx + 8, by + bay_h * 0.25), (bx + bay_w - 8, by + bay_h * 0.25), stroke="#94A3B8", stroke_width=0.9))
            dwg.add(dwg.line((bx + 8, by + bay_h * 0.78), (bx + bay_w - 8, by + bay_h * 0.78), stroke="#94A3B8", stroke_width=0.9))

        # Adaptive text sizing (rotate tall narrow hallway labels vertically so they stay clean)
        min_px = min(rw, rh)
        cx_px, cy_px = px(r.cx), py(r.cy)
        name_fs = 10.5 if min_px >= 90 else (8.5 if min_px >= 58 else 7.2)
        dim_fs = 8.8 if min_px >= 85 else 7.2
        is_tall_hall = r.room_type == "corridor" and rh > rw * 1.6
        txt_transform = f"rotate(-90 {cx_px:.1f} {cy_px:.1f})" if is_tall_hall else None
        extra = {"transform": txt_transform} if txt_transform else {}

        label_text = "OPEN TERRACE" if is_terrace else (r.name if len(r.name) <= 18 else r.name[:16] + "…")
        dwg.add(
            dwg.text(
                label_text,
                insert=(cx_px, cy_px - (5 if min_px >= 50 else 0)),
                text_anchor="middle",
                font_size=f"{name_fs:.1f}px",
                font_weight="700",
                fill="#475569" if r.is_circulation else "#0F172A",
                **extra,
            )
        )
        if min_px >= 42:
            dwg.add(
                dwg.text(
                    f"{r.width:.1f}' × {r.height:.1f}'",
                    insert=(cx_px, cy_px + 8),
                    text_anchor="middle",
                    font_size=f"{dim_fs:.1f}px",
                    fill="#334155",
                    **extra,
                )
            )
        if min_px >= 58:
            dwg.add(
                dwg.text(
                    f"{r.area_sqft:.0f} sq.ft",
                    insert=(cx_px, cy_px + 20),
                    text_anchor="middle",
                    font_size=f"{dim_fs:.1f}px",
                    fill="#64748B",
                    **extra,
                )
            )

    # Walls (interior first, exterior thicker on top; terrace-only exterior walls as dashed parapet)
    terrace_rects = [
        (r.x, r.y, r.x2, r.y2)
        for r in layout.rooms
        if "terrace" in r.id.lower() or "terrace" in r.name.lower()
    ]
    enclosed_rects = [
        (r.x, r.y, r.x2, r.y2)
        for r in layout.rooms
        if not ("terrace" in r.id.lower() or "terrace" in r.name.lower())
    ]

    def _touches_rect(mx: float, my: float, rects: list[tuple[float, float, float, float]]) -> bool:
        return any(x0 - 0.15 <= mx <= x1 + 0.15 and y0 - 0.15 <= my <= y1 + 0.15 for x0, y0, x1, y1 in rects)

    for w in sorted(layout.walls, key=lambda seg: seg.is_exterior):
        is_horiz_w = abs(w.y1 - w.y2) < 1e-3
        # Split exterior walls into terrace-only parapet sub-segments vs enclosed solid segments
        if w.is_exterior and terrace_rects:
            s_min = min(w.x1, w.x2) if is_horiz_w else min(w.y1, w.y2)
            s_max = max(w.x1, w.x2) if is_horiz_w else max(w.y1, w.y2)
            fixed_c = w.y1 if is_horiz_w else w.x1
            cuts = {s_min, s_max}
            for x0, y0, x1, y1 in terrace_rects + enclosed_rects:
                lo, hi = (x0, x1) if is_horiz_w else (y0, y1)
                if s_min < lo < s_max:
                    cuts.add(lo)
                if s_min < hi < s_max:
                    cuts.add(hi)
            pts = sorted(cuts)
            for ia in range(len(pts) - 1):
                a, b_seg = pts[ia], pts[ia + 1]
                if b_seg - a < 0.05:
                    continue
                mid_s = (a + b_seg) / 2.0
                mx, my = (mid_s, fixed_c) if is_horiz_w else (fixed_c, mid_s)
                is_parapet = _touches_rect(mx, my, terrace_rects) and not _touches_rect(mx, my, enclosed_rects)
                p1 = (px(a), py(fixed_c)) if is_horiz_w else (px(fixed_c), py(a))
                p2 = (px(b_seg), py(fixed_c)) if is_horiz_w else (px(fixed_c), py(b_seg))
                if is_parapet:
                    dwg.add(dwg.line(p1, p2, stroke="#64748B", stroke_width=3.0, stroke_dasharray="6,3", stroke_linecap="square"))
                else:
                    stroke_px = max(2.2, w.thickness_ft * scale * 0.72)
                    dwg.add(dwg.line(p1, p2, stroke="#0F172A", stroke_width=stroke_px, stroke_linecap="square"))
            continue

        stroke_px = max(2.2, w.thickness_ft * scale * 0.72)
        dwg.add(
            dwg.line(
                (px(w.x1), py(w.y1)),
                (px(w.x2), py(w.y2)),
                stroke="#0F172A" if w.is_exterior else "#1E293B",
                stroke_width=stroke_px,
                stroke_linecap="square",
            )
        )

    # Doors & open archways (clean cased openings for open_arch, swing arcs for real doors)
    for d in layout.doors:
        dx, dy = px(d.x), py(d.y)
        half = (d.width_ft * scale) / 2.0
        r_px = d.width_ft * scale
        is_arch = d.opening_type == "open_arch"
        color = "#B45309" if d.is_main_entrance else "#0369A1"

        if is_arch:
            is_garage_gate = d.room_b is None and not d.is_main_entrance
            if d.orientation == "horizontal":
                dwg.add(dwg.line((dx - half, dy), (dx + half, dy), stroke="#FFFFFF", stroke_width=10.5 if is_garage_gate else 8.5))
                dwg.add(
                    dwg.line(
                        (dx - half, dy),
                        (dx + half, dy),
                        stroke="#475569" if is_garage_gate else "#64748B",
                        stroke_width=2.0 if is_garage_gate else 1.3,
                        stroke_dasharray="6,4" if is_garage_gate else "5,4",
                    )
                )
                if is_garage_gate:
                    # Crisp jamb ticks + CAR ENTRY label outside toward the road
                    dwg.add(dwg.line((dx - half, dy - 4), (dx - half, dy + 4), stroke="#0F172A", stroke_width=2.4))
                    dwg.add(dwg.line((dx + half, dy - 4), (dx + half, dy + 4), stroke="#0F172A", stroke_width=2.4))
                    dwg.add(dwg.text("CAR ENTRY / DRIVEWAY", insert=(dx, dy + 17), text_anchor="middle", font_size="8.0px", font_weight="700", fill="#334155"))
            else:
                dwg.add(dwg.line((dx, dy - half), (dx, dy + half), stroke="#FFFFFF", stroke_width=10.5 if is_garage_gate else 8.5))
                dwg.add(
                    dwg.line(
                        (dx, dy - half),
                        (dx, dy + half),
                        stroke="#475569" if is_garage_gate else "#64748B",
                        stroke_width=2.0 if is_garage_gate else 1.3,
                        stroke_dasharray="6,4" if is_garage_gate else "5,4",
                    )
                )
                if is_garage_gate:
                    dwg.add(dwg.line((dx - 4, dy - half), (dx + 4, dy - half), stroke="#0F172A", stroke_width=2.4))
                    dwg.add(dwg.line((dx - 4, dy + half), (dx + 4, dy + half), stroke="#0F172A", stroke_width=2.4))
                    dwg.add(dwg.text("CAR ENTRY", insert=(dx, dy), text_anchor="middle", font_size="7.5px", font_weight="700", fill="#334155", transform=f"rotate(-90 {dx:.1f} {dy:.1f}) translate(0 -12)"))
            continue

        s = 1 if d.swing_sign >= 0 else -1
        if d.orientation == "horizontal":
            dwg.add(dwg.line((dx - half, dy), (dx + half, dy), stroke="#FFFFFF", stroke_width=8.5))
            hinge = (dx - half, dy)
            leaf_end = (dx - half, dy - s * r_px)
            dwg.add(dwg.line(hinge, leaf_end, stroke=color, stroke_width=2.0))
            sweep = 0 if s > 0 else 1
            path_d = f"M {dx + half:.1f} {dy:.1f} A {r_px:.1f} {r_px:.1f} 0 0 {sweep} {leaf_end[0]:.1f} {leaf_end[1]:.1f}"
            dwg.add(dwg.path(d=path_d, fill="none", stroke=color, stroke_width=1.1, stroke_dasharray="3,2"))
            if d.is_main_entrance:
                dwg.add(dwg.text("ENTRY", insert=(dx, dy + 17), text_anchor="middle", font_size="8.5px", font_weight="700", fill="#B45309"))
        else:
            dwg.add(dwg.line((dx, dy - half), (dx, dy + half), stroke="#FFFFFF", stroke_width=8.5))
            hinge = (dx, dy - half)
            leaf_end = (dx + s * r_px, dy - half)
            dwg.add(dwg.line(hinge, leaf_end, stroke=color, stroke_width=2.0))
            sweep = 0 if s > 0 else 1
            path_d = f"M {dx:.1f} {dy + half:.1f} A {r_px:.1f} {r_px:.1f} 0 0 {sweep} {leaf_end[0]:.1f} {leaf_end[1]:.1f}"
            dwg.add(dwg.path(d=path_d, fill="none", stroke=color, stroke_width=1.1, stroke_dasharray="3,2"))

    # Windows (clean blue glazing ticks on exterior walls)
    for win in layout.windows:
        wx, wy = px(win.x), py(win.y)
        half = (win.width_ft * scale) / 2.0
        if win.orientation == "horizontal":
            dwg.add(dwg.line((wx - half, wy), (wx + half, wy), stroke="#FFFFFF", stroke_width=8.0))
            dwg.add(dwg.line((wx - half, wy - 2.0), (wx + half, wy - 2.0), stroke="#0284C7", stroke_width=2.0))
            dwg.add(dwg.line((wx - half, wy + 2.0), (wx + half, wy + 2.0), stroke="#0284C7", stroke_width=2.0))
        else:
            dwg.add(dwg.line((wx, wy - half), (wx, wy + half), stroke="#FFFFFF", stroke_width=8.0))
            dwg.add(dwg.line((wx - 2.0, wy - half), (wx - 2.0, wy + half), stroke="#0284C7", stroke_width=2.0))
            dwg.add(dwg.line((wx + 2.0, wy - half), (wx + 2.0, wy + half), stroke="#0284C7", stroke_width=2.0))

    # Plot overall dimension lines
    y_top_dim = py(layout.plot_length_ft) - 14
    dwg.add(dwg.line((px(0), y_top_dim), (px(layout.plot_width_ft), y_top_dim), stroke="#475569", stroke_width=1.0))
    dwg.add(dwg.text(f"Plot Width: {layout.plot_width_ft:.1f} ft", insert=(px(layout.plot_width_ft / 2), y_top_dim - 5), text_anchor="middle", font_size="10px", font_weight="600", fill="#334155"))

    x_left_dim = px(0) - 18
    dwg.add(dwg.line((x_left_dim, py(0)), (x_left_dim, py(layout.plot_length_ft)), stroke="#475569", stroke_width=1.0))
    dwg.add(
        dwg.text(
            f"Plot Length: {layout.plot_length_ft:.1f} ft",
            insert=(x_left_dim - 6, py(layout.plot_length_ft / 2)),
            text_anchor="middle",
            font_size="10px",
            font_weight="600",
            fill="#334155",
            transform=f"rotate(-90 {x_left_dim - 6:.1f} {py(layout.plot_length_ft / 2):.1f})",
        )
    )

    # Setback callouts
    sb = layout.setbacks
    dwg.add(dwg.text(f"Front Setback: {sb.front_ft:.1f}'", insert=(px(layout.plot_width_ft) - 4, py(sb.front_ft / 2) + 3), text_anchor="end", font_size="8.5px", fill="#64748B"))
    dwg.add(dwg.text(f"Rear: {sb.rear_ft:.1f}'", insert=(px(layout.plot_width_ft / 2), py(layout.plot_length_ft - sb.rear_ft / 2) + 3), text_anchor="middle", font_size="8.5px", fill="#64748B"))

    # Right info panel: Compass + Compliance Badge + Room Schedule + Scale Bar
    panel_x = pad_left + plan_w_px + 34
    dwg.add(dwg.rect((panel_x, pad_top), (panel_w - 22, canvas_h - pad_top - 30), fill="#FFFFFF", stroke="#E2E8F0", stroke_width=1.2, rx=8))

    # Compass Rose
    ccx, ccy = panel_x + 56, pad_top + 58
    cr = 30.0
    dwg.add(dwg.circle((ccx, ccy), cr, fill="#F8FAFC", stroke="#94A3B8", stroke_width=1.2))
    ang_rad = math.radians(layout.compass_north_angle_deg - 90.0)  # 0 deg = UP (-y)
    nx = ccx + math.cos(ang_rad) * (cr - 7)
    ny = ccy + math.sin(ang_rad) * (cr - 7)
    sx = ccx - math.cos(ang_rad) * (cr - 11)
    sy = ccy - math.sin(ang_rad) * (cr - 11)
    dwg.add(dwg.line((sx, sy), (nx, ny), stroke="#DC2626", stroke_width=2.6))
    dwg.add(dwg.circle((nx, ny), 3.6, fill="#DC2626"))
    dwg.add(dwg.text("N", insert=(ccx + math.cos(ang_rad) * (cr + 11), ccy + math.sin(ang_rad) * (cr + 11) + 4), text_anchor="middle", font_size="12px", font_weight="700", fill="#DC2626"))
    dwg.add(dwg.text("ORIENTATION", insert=(panel_x + 112, pad_top + 42), font_size="10px", font_weight="700", fill="#64748B"))
    dwg.add(dwg.text(f"{layout.facing}-Facing Plot", insert=(panel_x + 112, pad_top + 60), font_size="13px", font_weight="700", fill="#0F172A"))
    dwg.add(dwg.text(f"Ceiling: {layout.ceiling_height_ft:.1f} ft", insert=(panel_x + 112, pad_top + 78), font_size="10.5px", fill="#475569"))

    # Critic badge
    badge_y = pad_top + 112
    if critic:
        b_bg = "#DCFCE7" if critic.passed else "#FEE2E2"
        b_fg = "#166534" if critic.passed else "#991B1B"
        b_txt = f"VALIDATED • {critic.score:.0f}/100" if critic.passed else f"REVIEW • {critic.score:.0f}/100"
        dwg.add(dwg.rect((panel_x + 16, badge_y), (panel_w - 54, 28), fill=b_bg, rx=6))
        dwg.add(dwg.text(b_txt, insert=(panel_x + 16 + (panel_w - 54) / 2, badge_y + 18), text_anchor="middle", font_size="11px", font_weight="700", fill=b_fg))
        if critic.single_entry_bedrooms_ok:
            dwg.add(dwg.text("✓ 1-Entry Door Rule OK (Spine Hallway)", insert=(panel_x + 16 + (panel_w - 54) / 2, badge_y + 42), text_anchor="middle", font_size="9px", font_weight="600", fill="#0F766E"))

    # Room Area Schedule Table
    ty = badge_y + 62
    dwg.add(dwg.text("ROOM AREA SCHEDULE", insert=(panel_x + 18, ty), font_size="11px", font_weight="700", fill="#0F172A"))
    ty += 12
    dwg.add(dwg.line((panel_x + 16, ty), (panel_x + panel_w - 38, ty), stroke="#CBD5E1", stroke_width=1.0))
    ty += 18

    total_area = 0.0
    for r in layout.rooms:
        total_area += r.area_sqft
        dwg.add(dwg.rect((panel_x + 18, ty - 9), (9, 9), fill=ROOM_COLORS.get(r.room_type, "#F1F5F9"), stroke="#64748B", stroke_width=0.6))
        nm = r.name if len(r.name) <= 18 else r.name[:16] + "…"
        dwg.add(dwg.text(nm, insert=(panel_x + 32, ty), font_size="10px", fill="#1E293B"))
        dwg.add(dwg.text(f"{r.width:.1f}x{r.height:.1f}", insert=(panel_x + 180, ty), text_anchor="end", font_size="9.5px", fill="#64748B"))
        dwg.add(dwg.text(f"{r.area_sqft:.0f} sf", insert=(panel_x + panel_w - 40, ty), text_anchor="end", font_size="10px", font_weight="600", fill="#0F172A"))
        ty += 18
        if ty > canvas_h - 140:
            break

    dwg.add(dwg.line((panel_x + 16, ty - 6), (panel_x + panel_w - 38, ty - 6), stroke="#94A3B8", stroke_width=1.0))
    dwg.add(dwg.text("Total Built-Up", insert=(panel_x + 18, ty + 12), font_size="10.5px", font_weight="700", fill="#0F172A"))
    dwg.add(dwg.text(f"{total_area:.0f} sq.ft", insert=(panel_x + panel_w - 40, ty + 12), text_anchor="end", font_size="10.5px", font_weight="700", fill="#0F172A"))

    # Cost estimate snippet
    if compliance:
        cy_cost = ty + 38
        dwg.add(dwg.text("ESTIMATED COST (TURNKEY)", insert=(panel_x + 18, cy_cost), font_size="10px", font_weight="700", fill="#64748B"))
        dwg.add(
            dwg.text(
                f"INR {compliance.cost.total_low_inr/1e5:.1f}L – {compliance.cost.total_high_inr/1e5:.1f}L",
                insert=(panel_x + 18, cy_cost + 18),
                font_size="13px",
                font_weight="700",
                fill="#0F766E",
            )
        )
        dwg.add(
            dwg.text(
                f"Tier: {compliance.cost.finish_tier.title()}  •  Coverage: {compliance.ground_coverage_pct:.1f}%",
                insert=(panel_x + 18, cy_cost + 34),
                font_size="9.5px",
                fill="#475569",
            )
        )

    # Scale bar
    sb_y = canvas_h - 56
    sb_x = panel_x + 20
    sb_len_px = 10.0 * scale
    dwg.add(dwg.text("SCALE BAR (FEET)", insert=(sb_x, sb_y - 10), font_size="9px", font_weight="700", fill="#64748B"))
    dwg.add(dwg.rect((sb_x, sb_y), (sb_len_px / 2, 7), fill="#0F172A"))
    dwg.add(dwg.rect((sb_x + sb_len_px / 2, sb_y), (sb_len_px / 2, 7), fill="#FFFFFF", stroke="#0F172A", stroke_width=1.0))
    dwg.add(dwg.text("0", insert=(sb_x, sb_y + 19), font_size="9px", fill="#475569"))
    dwg.add(dwg.text("5'", insert=(sb_x + sb_len_px / 2, sb_y + 19), text_anchor="middle", font_size="9px", fill="#475569"))
    dwg.add(dwg.text("10'", insert=(sb_x + sb_len_px, sb_y + 19), text_anchor="end", font_size="9px", fill="#475569"))

    return dwg.tostring()
