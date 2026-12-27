"""Offline AutoCAD DXF exporter (R2018, feet) with multi-floor side-by-side layer support."""

from __future__ import annotations

import io
import math

import ezdxf
from ezdxf import units

from archagent.schemas import FloorPlanLayout


def _add_rect(msp, x: float, y: float, w: float, h: float, layer: str, close: bool = True) -> None:
    pts = [(x, y), (x + w, y), (x + w, y + h), (x, y + h)]
    msp.add_lwpolyline(pts, close=close, dxfattribs={"layer": layer})


def render_blueprint_dxf(layout: FloorPlanLayout) -> bytes:
    """Render single- or multi-floor FloorPlanLayout into a layered AutoCAD R2018 DXF byte buffer."""
    doc = ezdxf.new("R2018")
    doc.units = units.FT
    msp = doc.modelspace()

    base_layers = [
        ("PLOT", 8, "DASHED"),
        ("SETBACKS", 3, "DASHED"),
        ("FOOTPRINT", 4, "CONTINUOUS"),
        ("WALLS_EXT", 7, "CONTINUOUS"),
        ("WALLS_INT", 2, "CONTINUOUS"),
        ("DOORS", 30, "CONTINUOUS"),
        ("WINDOWS", 5, "CONTINUOUS"),
        ("LABELS", 7, "CONTINUOUS"),
        ("DIMS", 6, "CONTINUOUS"),
    ]

    for f_idx in range(layout.floors):
        prefix = "" if layout.floors == 1 else f"F{f_idx}_"
        ox = f_idx * (layout.plot_width_ft + 10.0)
        for name, color, ltype in base_layers:
            lname = f"{prefix}{name}"
            if lname not in doc.layers:
                doc.layers.add(name=lname, color=color, linetype=ltype if ltype in doc.linetypes else "CONTINUOUS")

        # 1. Plot boundary, setbacks & enclosed footprint
        _add_rect(msp, ox, 0.0, layout.plot_width_ft, layout.plot_length_ft, f"{prefix}PLOT")
        bb = layout.buildable
        _add_rect(msp, ox + bb.x, bb.y, bb.width, bb.height, f"{prefix}SETBACKS")
        env = layout.active_envelope
        _add_rect(msp, ox + env.x, env.y, env.width, env.height, f"{prefix}FOOTPRINT")

        # 2. Structural & partition walls
        for w in [seg for seg in layout.walls if seg.floor == f_idx]:
            layer = f"{prefix}WALLS_EXT" if w.is_exterior else f"{prefix}WALLS_INT"
            half_t = w.thickness_ft / 2.0
            dx = w.x2 - w.x1
            dy = w.y2 - w.y1
            length = math.hypot(dx, dy)
            if length < 1e-4:
                continue
            nx = -dy / length * half_t
            ny = dx / length * half_t
            msp.add_lwpolyline(
                [
                    (ox + w.x1 + nx, w.y1 + ny),
                    (ox + w.x2 + nx, w.y2 + ny),
                    (ox + w.x2 - nx, w.y2 - ny),
                    (ox + w.x1 - nx, w.y1 - ny),
                ],
                close=True,
                dxfattribs={"layer": layer},
            )

        # 3. Doors (leaf + 90-degree inward swing arc) and open arches
        for d in [op for op in layout.doors if op.floor == f_idx]:
            hw = d.width_ft / 2.0
            s = 1 if d.swing_sign >= 0 else -1
            if d.opening_type == "open_arch":
                if d.orientation == "horizontal":
                    msp.add_line((ox + d.x - hw, d.y), (ox + d.x + hw, d.y), dxfattribs={"layer": f"{prefix}DOORS"})
                else:
                    msp.add_line((ox + d.x, d.y - hw), (ox + d.x, d.y + hw), dxfattribs={"layer": f"{prefix}DOORS"})
                continue

            if d.orientation == "horizontal":
                hinge = (ox + d.x - hw, d.y)
                leaf_end = (ox + d.x - hw, d.y + s * d.width_ft)
                msp.add_line(hinge, leaf_end, dxfattribs={"layer": f"{prefix}DOORS"})
                start_a, end_a = (0.0, 90.0) if s > 0 else (270.0, 360.0)
                msp.add_arc(center=hinge, radius=d.width_ft, start_angle=start_a, end_angle=end_a, dxfattribs={"layer": f"{prefix}DOORS"})
            else:
                hinge = (ox + d.x, d.y - hw)
                leaf_end = (ox + d.x + s * d.width_ft, d.y - hw)
                msp.add_line(hinge, leaf_end, dxfattribs={"layer": f"{prefix}DOORS"})
                start_a, end_a = (0.0, 90.0) if s > 0 else (90.0, 180.0)
                msp.add_arc(center=hinge, radius=d.width_ft, start_angle=start_a, end_angle=end_a, dxfattribs={"layer": f"{prefix}DOORS"})

        # 4. Windows (double parallel glass line)
        for win in [wi for wi in layout.windows if wi.floor == f_idx]:
            hw = win.width_ft / 2.0
            off = 0.12
            if win.orientation == "horizontal":
                msp.add_line((ox + win.x - hw, win.y - off), (ox + win.x + hw, win.y - off), dxfattribs={"layer": f"{prefix}WINDOWS"})
                msp.add_line((ox + win.x - hw, win.y + off), (ox + win.x + hw, win.y + off), dxfattribs={"layer": f"{prefix}WINDOWS"})
            else:
                msp.add_line((ox + win.x - off, win.y - hw), (ox + win.x - off, win.y + hw), dxfattribs={"layer": f"{prefix}WINDOWS"})
                msp.add_line((ox + win.x + off, win.y - hw), (ox + win.x + off, win.y + hw), dxfattribs={"layer": f"{prefix}WINDOWS"})

        # 5. Room labels & dimensions
        for r in [rm for rm in layout.rooms if rm.floor == f_idx]:
            line_h = 0.7 if min(r.width, r.height) >= 6.0 else 0.5
            msp.add_mtext(
                f"{r.name}\\P{r.width:.1f}' x {r.height:.1f}'\\P{r.area_sqft:.0f} sq.ft",
                dxfattribs={
                    "layer": f"{prefix}LABELS",
                    "char_height": line_h,
                    "insert": (ox + r.cx, r.cy),
                    "attachment_point": 5,
                },
            )

        # 6. Floor title & plot dims
        f_title = "" if layout.floors == 1 else ("Ground Floor (G) — " if f_idx == 0 else f"Floor {f_idx} ({f_idx}F) — ")
        msp.add_mtext(
            f"{f_title}Plot: {layout.plot_width_ft:.1f}' x {layout.plot_length_ft:.1f}' ({layout.facing}-Facing)",
            dxfattribs={
                "layer": f"{prefix}DIMS",
                "char_height": 1.0,
                "insert": (ox + layout.plot_width_ft / 2.0, -2.2),
                "attachment_point": 5,
            },
        )

    buf = io.StringIO()
    doc.write(buf)
    return buf.getvalue().encode("utf-8")
