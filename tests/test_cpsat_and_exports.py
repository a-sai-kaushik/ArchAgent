"""Tests for OR-Tools CP-SAT solver, Spine-BSP fallback, DXF CAD export, and PDF sheet export."""

from __future__ import annotations

import io
import json
from pathlib import Path

import ezdxf

from archagent.agents.requirement_analyst import run_requirement_analyst
from archagent.export_bundle import BUNDLE_SCHEMA_VERSION, export_run_bundle
from archagent.geometry.bsp_packer import pack_floor_plan
from archagent.geometry.cpsat_solver import solve_floor_plan_cpsat
from archagent.geometry.validator import validate_layout
from archagent.rag.rules_engine import compute_buildable_bounds, compute_setbacks
from archagent.schemas import UIParameters
from archagent.viz.dxf_exporter import render_blueprint_dxf
from archagent.viz.pdf_exporter import render_blueprint_pdf
from archagent.viz.png_exporter import render_blueprint_png


class _OfflineLLM:
    def with_structured_output(self, *_args, **_kwargs):
        raise RuntimeError("Offline test — deterministic fallback")

    def invoke(self, _messages):
        raise RuntimeError("Offline test — deterministic fallback")


def _make_brief(prompt: str, w: float, length: float, facing: str = "N", variant: int = 0):
    ui = UIParameters(plot_width_ft=w, plot_length_ft=length, facing=facing, layout_variant=variant)  # type: ignore[arg-type]
    brief = run_requirement_analyst(
        {"raw_prompt": prompt, "ui_params": ui, "errors": [], "agent_logs": []},
        llm_override=_OfflineLLM(),
    )["brief"]
    sb = compute_setbacks(w, length)
    bb = compute_buildable_bounds(w, length, sb)
    return ui, brief, sb, bb


def test_cpsat_solves_2bhk_50x60_with_tight_service_caps_and_aspect_ratio():
    ui, brief, sb, bb = _make_brief("2BHK house on a 50x60 north-facing plot", 50.0, 60.0, "N")
    layout = solve_floor_plan_cpsat(brief, sb, bb, ceiling_height_ft=ui.ceiling_height_ft)
    assert layout is not None, "CP-SAT should find a valid 2BHK layout on a roomy 50x60 plot"
    assert layout.solver_name.startswith("ortools_cpsat_")

    critic = validate_layout(layout, adjacencies=brief.adjacencies, brief=brief)
    assert critic.passed, critic.issues
    assert critic.single_entry_bedrooms_ok

    # Verify CP-SAT solves the exact two warnings Spine-BSP had on 50x60!
    common_wc = next(r for r in layout.rooms if "common" in r.id.lower())
    assert common_wc.area_sqft <= 68.0, f"Common toilet oversized: {common_wc.area_sqft}"
    assert common_wc.is_attached_to is None

    living = next(r for r in layout.rooms if r.room_type == "living")
    ratio = max(living.width, living.height) / min(living.width, living.height)
    assert ratio <= 2.81, f"Living room elongated: {living.width}x{living.height} (ratio={ratio:.2f})"


def test_cpsat_solves_3bhk_40x50_and_auto_dispatch():
    ui, brief, sb, bb = _make_brief("3BHK east-facing house on a 40x50 plot", 40.0, 50.0, "E")
    layout = pack_floor_plan(brief, sb, bb, ceiling_height_ft=ui.ceiling_height_ft, solver_engine="auto")
    critic = validate_layout(layout, adjacencies=brief.adjacencies, brief=brief)
    assert critic.passed, critic.issues
    assert layout.solver_name.startswith(("ortools_cpsat_", "staggered_spine_bsp_"))


def test_bsp_packer_spine_bsp_mode_explicit():
    ui, brief, sb, bb = _make_brief("2BHK north-facing house on a 30x40 plot", 30.0, 40.0, "N")
    layout = pack_floor_plan(brief, sb, bb, ceiling_height_ft=ui.ceiling_height_ft, solver_engine="spine_bsp")
    assert layout.solver_name.startswith("staggered_spine_bsp_")


def test_dxf_exporter_round_trip_layers_and_entities():
    ui, brief, sb, bb = _make_brief("2BHK north-facing house on a 30x40 plot", 30.0, 40.0, "N")
    layout = pack_floor_plan(brief, sb, bb, ceiling_height_ft=ui.ceiling_height_ft, solver_engine="spine_bsp")
    dxf_bytes = render_blueprint_dxf(layout)
    assert len(dxf_bytes) > 5000

    doc = ezdxf.read(io.StringIO(dxf_bytes.decode("utf-8")))
    expected_layers = {"PLOT", "SETBACKS", "FOOTPRINT", "WALLS_EXT", "WALLS_INT", "DOORS", "WINDOWS", "LABELS", "DIMS"}
    assert expected_layers.issubset({layer.dxf.name for layer in doc.layers})
    assert len(list(doc.modelspace())) >= len(layout.rooms) + len(layout.walls)


def test_pdf_exporter_and_bundle_v11(tmp_path: Path):
    ui, brief, sb, bb = _make_brief("2BHK north-facing house on a 30x40 plot", 30.0, 40.0, "N")
    layout = pack_floor_plan(brief, sb, bb, ceiling_height_ft=ui.ceiling_height_ft, solver_engine="spine_bsp")
    critic = validate_layout(layout, adjacencies=brief.adjacencies, brief=brief)
    png_bytes = render_blueprint_png(layout, critic=critic)
    dxf_bytes = render_blueprint_dxf(layout)
    pdf_bytes = render_blueprint_pdf(layout, png_bytes, compliance=None, critic=critic, prompt_summary="2BHK test")

    assert pdf_bytes.startswith(b"%PDF-")
    assert len(pdf_bytes) > 10_000

    run_dir = export_run_bundle(
        tmp_path,
        raw_prompt="2BHK test",
        ui_params=ui,
        layout=layout,
        svg_str="<svg></svg>",
        png_bytes=png_bytes,
        three_html="<html></html>",
        dxf_bytes=dxf_bytes,
        pdf_bytes=pdf_bytes,
        brief=brief,
        critic=critic,
    )
    manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["schema_version"] == BUNDLE_SCHEMA_VERSION == "1.2"
    assert "blueprint.dxf" in manifest["files"]
    assert "presentation_sheet.pdf" in manifest["files"]
    assert (run_dir / "blueprint.dxf").exists()
    assert (run_dir / "presentation_sheet.pdf").exists()
