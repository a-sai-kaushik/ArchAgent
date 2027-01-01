"""Pure-Python 300-DPI PNG blueprint export using Matplotlib (zero GTK/Cairo DLL deps)."""

from __future__ import annotations

import io

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as patches  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402

from archagent.schemas import CriticResult, FloorPlanLayout  # noqa: E402
from archagent.viz.svg_renderer import ROOM_COLORS  # noqa: E402


def render_blueprint_png(
    layout: FloorPlanLayout,
    critic: CriticResult | None = None,
    dpi: int = 220,
    floor: int = 0,
) -> bytes:
    """Render one floor of FloorPlanLayout to crisp PNG bytes directly from canonical coordinates."""
    if layout.floors > 1:
        layout = layout.model_copy(
            update={
                "rooms": [r for r in layout.rooms if r.floor == floor],
                "walls": [w for w in layout.walls if w.floor == floor],
                "doors": [d for d in layout.doors if d.floor == floor],
                "windows": [win for win in layout.windows if win.floor == floor],
            }
        )
    fig_w = max(8.5, layout.plot_width_ft * 0.24)
    fig_h = max(7.0, layout.plot_length_ft * 0.22)
    fig, ax = plt.subplots(figsize=(fig_w, fig_h), dpi=dpi)
    fig.patch.set_facecolor("#FAFBFD")
    ax.set_facecolor("#FAFBFD")

    # Outer plot boundary
    plot_rect = patches.Rectangle(
        (0, 0),
        layout.plot_width_ft,
        layout.plot_length_ft,
        linewidth=1.5,
        edgecolor="#334155",
        facecolor="#F1F5F9",
        linestyle="--",
    )
    ax.add_patch(plot_rect)

    # Open Lawn / Garden buffer inside buildable when human-scale envelope is smaller
    if layout.footprint and layout.footprint.area_sqft < layout.buildable.area_sqft - 40.0:
        lawn_rect = patches.Rectangle(
            (layout.buildable.x, layout.buildable.y),
            layout.buildable.width,
            layout.buildable.height,
            linewidth=0.9,
            edgecolor="#64748B",
            facecolor="#ECF7EA",
            linestyle="--",
        )
        ax.add_patch(lawn_rect)
        if (layout.buildable.y + layout.buildable.height) - (layout.footprint.y + layout.footprint.height) > 2.5:
            ax.text(
                layout.buildable.x + layout.buildable.width / 2.0,
                layout.buildable.y + layout.buildable.height - 1.8,
                "OPEN LAWN / GARDEN",
                ha="center",
                va="center",
                fontsize=7.2,
                fontweight="bold",
                color="#15803D",
            )

    # Road strip below front edge (y < 0)
    road = patches.Rectangle(
        (0, -3.5),
        layout.plot_width_ft,
        2.8,
        linewidth=0.8,
        edgecolor="#94A3B8",
        facecolor="#E2E8F0",
    )
    ax.add_patch(road)
    ax.text(
        layout.plot_width_ft / 2.0,
        -2.1,
        f"{layout.facing} ROAD (FRONT)",
        ha="center",
        va="center",
        fontsize=8,
        fontweight="bold",
        color="#334155",
    )

    # Rooms
    for r in layout.rooms:
        # Staircase tread hatching & dog-leg U-turn arrows synced identically with SVG & 3D model
        if r.room_type == "staircase":
            is_top_floor = layout.floors > 1 and r.floor >= layout.floors - 1
            if is_top_floor:
                void_rect = patches.Rectangle(
                    (r.x + 0.25, r.y + 0.25),
                    max(0.5, r.width - 0.5),
                    max(0.5, r.height - 0.5),
                    linewidth=0.9,
                    edgecolor="#475569",
                    facecolor="#F1F5F9",
                    linestyle="--",
                    zorder=2.4,
                )
                ax.add_patch(void_rect)
                ax.plot([r.x + 0.3, r.x2 - 0.3], [r.y + 0.3, r.y2 - 0.3], color="#94A3B8", linewidth=0.7, zorder=2.5)
                ax.plot([r.x + 0.3, r.x2 - 0.3], [r.y2 - 0.3, r.y + 0.3], color="#94A3B8", linewidth=0.7, zorder=2.5)
                from_lbl = "FROM G (DN)" if r.floor == 1 else f"FROM {r.floor - 1}F (DN)"
                ax.text(r.cx, r.cy + r.height * 0.28, from_lbl, ha="center", va="center", fontsize=6.0, fontweight="bold", color="#0F766E", zorder=3)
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
                    steps_half = max(5, min(7, int(run_ft / 0.95)))
                    if along_y:
                        ax.plot([r.cx, r.cx], [r.y + landing_ft, r.y2 - landing_ft], color="#0F172A", linewidth=1.0, zorder=2.6)
                        for ti in range(steps_half + 1):
                            ty = r.y + landing_ft + (run_ft * ti / steps_half)
                            ax.plot([r.x + 0.2, r.cx - 0.1], [ty, ty], color="#64748B", linewidth=0.55, zorder=2.5)
                            ax.plot([r.cx + 0.1, r.x2 - 0.2], [ty, ty], color="#64748B", linewidth=0.55, zorder=2.5)
                        f1x, f2x = r.x + r.width * 0.25, r.x + r.width * 0.75
                        ya, yb = (r.y2 - landing_ft * 0.55, r.y + landing_ft * 0.55) if reverse_dir else (r.y + landing_ft * 0.55, r.y2 - landing_ft * 0.55)
                        ax.plot([f1x, f1x], [ya, yb], color="#0F766E", linewidth=1.0, zorder=2.8)
                        ax.plot([f1x, f2x], [yb, yb], color="#0F766E", linewidth=0.9, linestyle="--", zorder=2.8)
                        ax.annotate("", xy=(f2x, ya), xytext=(f2x, yb), arrowprops={"arrowstyle": "->", "color": "#0F766E", "lw": 1.0}, zorder=2.8)
                    else:
                        ax.plot([r.x + landing_ft, r.x2 - landing_ft], [r.cy, r.cy], color="#0F172A", linewidth=1.0, zorder=2.6)
                        for ti in range(steps_half + 1):
                            tx = r.x + landing_ft + (run_ft * ti / steps_half)
                            ax.plot([tx, tx], [r.y + 0.2, r.cy - 0.1], color="#64748B", linewidth=0.55, zorder=2.5)
                            ax.plot([tx, tx], [r.cy + 0.1, r.y2 - 0.2], color="#64748B", linewidth=0.55, zorder=2.5)
                        f1y, f2y = r.y + r.height * 0.25, r.y + r.height * 0.75
                        xa, xb = (r.x2 - landing_ft * 0.55, r.x + landing_ft * 0.55) if reverse_dir else (r.x + landing_ft * 0.55, r.x2 - landing_ft * 0.55)
                        ax.plot([xa, xb], [f1y, f1y], color="#0F766E", linewidth=1.0, zorder=2.8)
                        ax.plot([xb, xb], [f1y, f2y], color="#0F766E", linewidth=0.9, linestyle="--", zorder=2.8)
                        ax.annotate("", xy=(xa, f2y), xytext=(xb, f2y), arrowprops={"arrowstyle": "->", "color": "#0F766E", "lw": 1.0}, zorder=2.8)
                else:
                    steps = max(7, min(12, int(run_ft / 0.85)))
                    if along_y:
                        for ti in range(steps + 1):
                            ty = r.y + landing_ft + (run_ft * ti / steps)
                            ax.plot([r.x + 0.2, r.x2 - 0.2], [ty, ty], color="#64748B", linewidth=0.55, zorder=2.5)
                        y_start = r.y2 - landing_ft * 0.6 if reverse_dir else r.y + landing_ft * 0.6
                        y_end = r.y + landing_ft * 0.6 if reverse_dir else r.y2 - landing_ft * 0.6
                        ax.annotate(
                            "",
                            xy=(r.cx, y_end),
                            xytext=(r.cx, y_start),
                            arrowprops={"arrowstyle": "->", "color": "#0F766E", "lw": 1.1},
                            zorder=2.8,
                        )
                    else:
                        for ti in range(steps + 1):
                            tx = r.x + landing_ft + (run_ft * ti / steps)
                            ax.plot([tx, tx], [r.y + 0.2, r.y2 - 0.2], color="#64748B", linewidth=0.55, zorder=2.5)
                        x_start = r.x2 - landing_ft * 0.6 if reverse_dir else r.x + landing_ft * 0.6
                        x_end = r.x + landing_ft * 0.6 if reverse_dir else r.x2 - landing_ft * 0.6
                        ax.annotate(
                            "",
                            xy=(x_end, r.cy),
                            xytext=(x_start, r.cy),
                            arrowprops={"arrowstyle": "->", "color": "#0F766E", "lw": 1.1},
                            zorder=2.8,
                        )

        is_terrace = "terrace" in r.id.lower() or "terrace" in r.name.lower()
        rect = patches.Rectangle(
            (r.x, r.y),
            r.width,
            r.height,
            linewidth=0.6,
            edgecolor="none",
            facecolor="#EFECE6" if is_terrace else ROOM_COLORS.get(r.room_type, "#FFFFFF"),
        )
        ax.add_patch(rect)
        if is_terrace:
            tile_ft = 2.5
            gx_t = r.x + tile_ft
            while gx_t < r.x2 - 0.1:
                ax.plot([gx_t, gx_t], [r.y, r.y2], color="#CBD5E1", linewidth=0.6, zorder=1.6)
                gx_t += tile_ft
            gy_t = r.y + tile_ft
            while gy_t < r.y2 - 0.1:
                ax.plot([r.x, r.x2], [gy_t, gy_t], color="#CBD5E1", linewidth=0.6, zorder=1.6)
                gy_t += tile_ft
            parapet_rect = patches.Rectangle(
                (r.x + 0.12, r.y + 0.12),
                max(0.2, r.width - 0.24),
                max(0.2, r.height - 0.24),
                linewidth=1.0,
                edgecolor="#64748B",
                facecolor="none",
                linestyle="--",
                zorder=1.8,
            )
            ax.add_patch(parapet_rect)
        if r.room_type == "parking" and r.width >= 7.0 and r.height >= 10.0:
            bay_w = min(r.width - 2.0, 6.8)
            bay_h = min(r.height - 2.4, 13.5)
            bx = r.cx - bay_w / 2.0
            by = r.cy - bay_h / 2.0
            bay = patches.FancyBboxPatch(
                (bx, by),
                bay_w,
                bay_h,
                boxstyle="round,pad=0.0,rounding_size=0.4",
                linewidth=1.0,
                edgecolor="#64748B",
                facecolor="#F8FAFC",
                alpha=0.55,
                linestyle="--",
                zorder=1.7,
            )
            ax.add_patch(bay)
        display_name = "OPEN TERRACE" if is_terrace else r.name
        label = f"{display_name}\n{r.width:.1f}'×{r.height:.1f}'\n({r.area_sqft:.0f} sf)"
        fs = 7.5 if min(r.width, r.height) >= 7.5 else 6.0
        rot = 90 if (r.room_type == "corridor" and r.height > r.width * 1.6) else 0
        ax.text(
            r.cx,
            r.cy,
            label,
            ha="center",
            va="center",
            fontsize=fs,
            fontweight="bold",
            color="#475569" if r.is_circulation else "#0F172A",
            rotation=rot,
        )

    # Walls (terrace-only exterior edges drawn as dashed parapet lines)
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

    for w in sorted(layout.walls, key=lambda s: s.is_exterior):
        is_horiz_w = abs(w.y1 - w.y2) < 1e-3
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
                xs, ys = ([a, b_seg], [fixed_c, fixed_c]) if is_horiz_w else ([fixed_c, fixed_c], [a, b_seg])
                if is_parapet:
                    ax.plot(xs, ys, color="#64748B", linewidth=1.8, linestyle="--", zorder=2.9)
                else:
                    ax.plot(xs, ys, color="#0F172A", linewidth=3.4, solid_capstyle="projecting", zorder=3.0)
            continue
        ax.plot(
            [w.x1, w.x2],
            [w.y1, w.y2],
            color="#0F172A" if w.is_exterior else "#1E293B",
            linewidth=3.4 if w.is_exterior else 1.8,
            solid_capstyle="projecting",
        )

    # Doors & open archways
    for d in layout.doors:
        half = d.width_ft / 2.0
        col = "#B45309" if d.is_main_entrance else "#0369A1"
        if d.opening_type == "open_arch":
            is_garage_gate = d.room_b is None and not d.is_main_entrance
            if d.orientation == "horizontal":
                ax.plot([d.x - half, d.x + half], [d.y, d.y], color="#FFFFFF", linewidth=6.2 if is_garage_gate else 4.8, zorder=3.5)
                ax.plot([d.x - half, d.x + half], [d.y, d.y], color="#334155" if is_garage_gate else "#64748B", linewidth=1.4 if is_garage_gate else 1.0, linestyle="--", zorder=3.6)
                if is_garage_gate:
                    ax.text(d.x, d.y - 1.05, "CAR ENTRY", ha="center", va="top", fontsize=6.4, fontweight="bold", color="#334155", zorder=4.0)
            else:
                ax.plot([d.x, d.x], [d.y - half, d.y + half], color="#FFFFFF", linewidth=6.2 if is_garage_gate else 4.8, zorder=3.5)
                ax.plot([d.x, d.x], [d.y - half, d.y + half], color="#334155" if is_garage_gate else "#64748B", linewidth=1.4 if is_garage_gate else 1.0, linestyle="--", zorder=3.6)
                if is_garage_gate:
                    ax.text(d.x - 0.85, d.y, "CAR ENTRY", ha="center", va="center", fontsize=6.0, fontweight="bold", color="#334155", rotation=90, zorder=4.0)
            continue
        s = 1 if d.swing_sign >= 0 else -1
        if d.orientation == "horizontal":
            ax.plot([d.x - half, d.x + half], [d.y, d.y], color="#FFFFFF", linewidth=4.8)
            t1, t2 = (0, 90) if s > 0 else (270, 360)
            arc = patches.Arc(
                (d.x - half, d.y),
                d.width_ft * 2,
                d.width_ft * 2,
                angle=0,
                theta1=t1,
                theta2=t2,
                color=col,
                linewidth=0.9,
                linestyle="--",
            )
            ax.add_patch(arc)
            ax.plot([d.x - half, d.x - half], [d.y, d.y + s * d.width_ft], color=col, linewidth=1.3)
        else:
            ax.plot([d.x, d.x], [d.y - half, d.y + half], color="#FFFFFF", linewidth=4.8)
            t1, t2 = (0, 90) if s > 0 else (90, 180)
            arc = patches.Arc(
                (d.x, d.y - half),
                d.width_ft * 2,
                d.width_ft * 2,
                angle=0,
                theta1=t1,
                theta2=t2,
                color=col,
                linewidth=0.9,
                linestyle="--",
            )
            ax.add_patch(arc)
            ax.plot([d.x, d.x + s * d.width_ft], [d.y - half, d.y - half], color=col, linewidth=1.3)

    # Windows
    for win in layout.windows:
        half = win.width_ft / 2.0
        if win.orientation == "horizontal":
            ax.plot([win.x - half, win.x + half], [win.y, win.y], color="#0284C7", linewidth=3.0)
        else:
            ax.plot([win.x, win.x], [win.y - half, win.y + half], color="#0284C7", linewidth=3.0)

    badge = f" | Critic: {critic.score:.0f}/100" if critic else ""
    ax.set_title(
        f"ArchAgent 2D Blueprint — {layout.plot_width_ft:.0f}'×{layout.plot_length_ft:.0f}' "
        f"{layout.facing}-Facing{badge}",
        fontsize=11,
        fontweight="bold",
        color="#0F172A",
        pad=12,
    )
    ax.set_xlim(-3.5, layout.plot_width_ft + 3.5)
    ax.set_ylim(-4.5, layout.plot_length_ft + 3.5)
    ax.set_aspect("equal")
    ax.set_xlabel("Width (ft)", fontsize=8.5, color="#475569")
    ax.set_ylabel("Length (ft)", fontsize=8.5, color="#475569")
    ax.tick_params(labelsize=7.5, colors="#475569")
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)

    plt.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=dpi, facecolor=fig.get_facecolor())
    plt.close(fig)
    return buf.getvalue()
