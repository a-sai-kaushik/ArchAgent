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
) -> bytes:
    """Render the FloorPlanLayout to crisp PNG bytes directly from canonical coordinates."""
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
        rect = patches.Rectangle(
            (r.x, r.y),
            r.width,
            r.height,
            linewidth=0.6,
            edgecolor="none",
            facecolor=ROOM_COLORS.get(r.room_type, "#FFFFFF"),
        )
        ax.add_patch(rect)
        label = f"{r.name}\n{r.width:.1f}'×{r.height:.1f}'\n({r.area_sqft:.0f} sf)"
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

    # Walls
    for w in sorted(layout.walls, key=lambda s: s.is_exterior):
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
            if d.orientation == "horizontal":
                ax.plot([d.x - half, d.x + half], [d.y, d.y], color="#FFFFFF", linewidth=4.8)
                ax.plot([d.x - half, d.x + half], [d.y, d.y], color="#64748B", linewidth=1.0, linestyle="--")
            else:
                ax.plot([d.x, d.x], [d.y - half, d.y + half], color="#FFFFFF", linewidth=4.8)
                ax.plot([d.x, d.x], [d.y - half, d.y + half], color="#64748B", linewidth=1.0, linestyle="--")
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
