"""Tests for 2D SVG, 2D PNG, and 100% offline Three.js 3D rendering."""

from __future__ import annotations

from archagent.agents.requirement_analyst import build_default_rooms
from archagent.geometry.bsp_packer import pack_floor_plan
from archagent.geometry.validator import validate_layout
from archagent.rag.rules_engine import compute_buildable_bounds, compute_setbacks
from archagent.schemas import ArchitecturalBrief
from archagent.viz.model_3d import render_threejs_html
from archagent.viz.png_exporter import render_blueprint_png
from archagent.viz.svg_renderer import render_blueprint_svg


def _sample_layout():
    rooms, adjs = build_default_rooms(3, ["courtyard", "pooja", "utility"])
    brief = ArchitecturalBrief(
        plot_width_ft=30.0,
        plot_length_ft=40.0,
        facing="N",
        bedrooms_count=3,
        rooms=rooms,
        adjacencies=adjs,
    )
    sb = compute_setbacks(30.0, 40.0)
    b = compute_buildable_bounds(30.0, 40.0, sb)
    layout = pack_floor_plan(brief, sb, b)
    critic = validate_layout(layout, adjacencies=adjs)
    return layout, critic


def test_svg_png_and_offline_threejs_outputs():
    layout, critic = _sample_layout()

    svg = render_blueprint_svg(layout, critic=critic)
    assert "<svg" in svg and "</svg>" in svg
    assert "Living Room" in svg
    assert "ROOM AREA SCHEDULE" in svg

    png = render_blueprint_png(layout, critic=critic, dpi=120)
    assert png.startswith(b"\x89PNG\r\n\x1a\n")
    assert len(png) > 5000

    html = render_threejs_html(layout)
    assert "OrbitControls" in html
    assert "THREE.WebGLRenderer" in html
    assert "getAzimuthalAngle" in html
    assert "compass-dial" in html
    assert "fenceGroup" in html
    assert "fence-slider" in html
    assert "gardenGroup" in html
    # Guarantee ZERO external CDN / script / stylesheet loads
    assert 'src="http' not in html
    assert "src='http" not in html
    assert 'href="http' not in html
    assert "href='http" not in html
    assert "unpkg.com" not in html
    assert "jsdelivr" not in html
    assert "cdnjs" not in html
    assert "fonts.googleapis" not in html
