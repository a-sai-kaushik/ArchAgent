"""Offline AutoCAD DXF exporter (R2018, feet) driven directly from FloorPlanLayout."""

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
    """Render FloorPlanLayout into a layered, editable AutoCAD R2018 DXF byte buffer."""
    doc = ezdxf.new("R2018")
    doc.units = units.FT
    msp = doc.modelspace()

    # Standard architectural CAD layers & ACI colors
    layer_defs = [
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
    for name, color, ltype in layer_defs:
        if name not in doc.layers:
            doc.layers.add(name=name, color=color, linetype=ltype if ltype in doc.linetypes else "CONTINUOUS")

    # 1. Plot boundary, setbacks & enclosed footprint
    _add_rect(msp, 0.0, 0.0, layout.plot_width_ft, layout.plot_length_ft, "PLOT")
    bb = layout.buildable
    _add_rect(msp, bb.x, bb.y, bb.width, bb.height, "SETBACKS")
    env = layout.active_envelope
    _add_rect(msp, env.x, env.y, env.width, env.height, "FOOTPRINT")

    # 2. Structural & partition walls (rendered as centerlines + thickness-offset double lines)
    for w in layout.walls:
        layer = "WALLS_EXT" if w.is_exterior else "WALLS_INT"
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
                (w.x1 + nx, w.y1 + ny),
                (w.x2 + nx, w.y2 + ny),
                (w.x2 - nx, w.y2 - ny),
                (w.x1 - nx, w.y1 - ny),
            ],
            close=True,
            dxfattribs={"layer": layer},
        )

    # 3. Doors (leaf + 90-degree inward swing arc) and open arches
    for d in layout.doors:
        hw = d.width_ft / 2.0
        s = 1 if d.swing_sign >= 0 else -1
        if d.opening_type == "open_arch":
            if d.orientation == "horizontal":
                msp.add_line((d.x - hw, d.y), (d.x + hw, d.y), dxfattribs={"layer": "DOORS"})
            else:
                msp.add_line((d.x, d.y - hw), (d.x, d.y + hw), dxfattribs={"layer": "DOORS"})
            continue

        if d.orientation == "horizontal":
            hinge = (d.x - hw, d.y)
            leaf_end = (d.x - hw, d.y + s * d.width_ft)
            msp.add_line(hinge, leaf_end, dxfattribs={"layer": "DOORS"})
            start_a, end_a = (0.0, 90.0) if s > 0 else (270.0, 360.0)
            msp.add_arc(center=hinge, radius=d.width_ft, start_angle=start_a, end_angle=end_a, dxfattribs={"layer": "DOORS"})
        else:
            hinge = (d.x, d.y - hw)
            leaf_end = (d.x + s * d.width_ft, d.y - hw)
            msp.add_line(hinge, leaf_end, dxfattribs={"layer": "DOORS"})
            start_a, end_a = (0.0, 90.0) if s > 0 else (90.0, 180.0)
            msp.add_arc(center=hinge, radius=d.width_ft, start_angle=start_a, end_angle=end_a, dxfattribs={"layer": "DOORS"})

    # 4. Windows (double parallel glass line)
    for win in layout.windows:
        hw = win.width_ft / 2.0
        off = 0.12
        if win.orientation == "horizontal":
            msp.add_line((win.x - hw, win.y - off), (win.x + hw, win.y - off), dxfattribs={"layer": "WINDOWS"})
            msp.add_line((win.x - hw, win.y + off), (win.x + hw, win.y + off), dxfattribs={"layer": "WINDOWS"})
        else:
            msp.add_line((win.x - off, win.y - hw), (win.x - off, win.y + hw), dxfattribs={"layer": "WINDOWS"})
            msp.add_line((win.x + off, win.y - hw), (win.x + off, win.y + hw), dxfattribs={"layer": "WINDOWS"})

    # 5. Room labels & dimensions
    for r in layout.rooms:
        line_h = 0.7 if min(r.width, r.height) >= 6.0 else 0.5
        msp.add_mtext(
            f"{r.name}\\P{r.width:.1f}' x {r.height:.1f}'\\P{r.area_sqft:.0f} sq.ft",
            dxfattribs={
                "layer": "LABELS",
                "char_height": line_h,
                "insert": (r.cx, r.cy),
                "attachment_point": 5,  # Middle center
            },
        )

    # 6. Outer plot dimension text
    msp.add_mtext(
        f"Plot: {layout.plot_width_ft:.1f}' x {layout.plot_length_ft:.1f}' ({layout.facing}-Facing)",
        dxfattribs={
            "layer": "DIMS",
            "char_height": 1.0,
            "insert": (layout.plot_width_ft / 2.0, -2.2),
            "attachment_point": 5,
        },
    )

    buf = io.StringIO()
    doc.write(buf)
    return buf.getvalue().encode("utf-8")
