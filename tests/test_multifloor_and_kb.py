"""Tests for multi-floor (G+1 duplex / G+2 triplex) layouts, KB provenance, and rate overrides."""

from __future__ import annotations

import io
import json
import re
from pathlib import Path

import ezdxf
import pytest

from archagent.agents.intent_parser import detect_floors_from_prompt
from archagent.agents.requirement_analyst import run_requirement_analyst
from archagent.geometry.bsp_packer import pack_floor_plan
from archagent.geometry.connectivity import room_to_polygon
from archagent.geometry.validator import validate_layout
from archagent.rag.loader import load_kb_documents
from archagent.rag.rules_engine import (
    compute_buildable_bounds,
    compute_setbacks,
    load_active_rate_table,
)
from archagent.schemas import UIParameters
from archagent.viz.dxf_exporter import render_blueprint_dxf
from archagent.viz.model_3d import render_threejs_html
from archagent.viz.pdf_exporter import render_blueprint_pdf
from archagent.viz.png_exporter import render_blueprint_png


class _OfflineLLM:
    def with_structured_output(self, *_args, **_kwargs):
        raise RuntimeError("Offline test — deterministic fallback")

    def invoke(self, _messages):
        raise RuntimeError("Offline test — deterministic fallback")


def _build_multi(prompt: str, w: float, length: float, floors: int, facing: str = "N"):
    ui = UIParameters(plot_width_ft=w, plot_length_ft=length, facing=facing, floors=floors)  # type: ignore[arg-type]
    brief = run_requirement_analyst(
        {"raw_prompt": prompt, "ui_params": ui, "errors": [], "agent_logs": []},
        llm_override=_OfflineLLM(),
    )["brief"]
    sb = compute_setbacks(w, length)
    bb = compute_buildable_bounds(w, length, sb)
    layout = pack_floor_plan(brief, sb, bb, ceiling_height_ft=ui.ceiling_height_ft, solver_engine="auto")
    critic = validate_layout(layout, adjacencies=brief.adjacencies, brief=brief)
    return brief, layout, critic


def test_detect_floors_from_prompt():
    assert detect_floors_from_prompt("3BHK duplex house", fallback=1) == 2
    assert detect_floors_from_prompt("2BHK 2-floors north-facing house on a 30x40 plot", fallback=1) == 2
    assert detect_floors_from_prompt("2BHK two floors house", fallback=1) == 2
    assert detect_floors_from_prompt("2BHK 2 stories house", fallback=1) == 2
    assert detect_floors_from_prompt("G+1 north facing", fallback=1) == 2
    assert detect_floors_from_prompt("4BHK triplex G+2", fallback=1) == 3
    assert detect_floors_from_prompt("3BHK 3-floors house", fallback=1) == 3
    assert detect_floors_from_prompt("2BHK house", fallback=1) == 1


@pytest.mark.parametrize(
    "prompt,w,length,floors",
    [
        ("3BHK duplex house on a 30x40 north-facing plot", 30.0, 40.0, 2),
        ("4BHK triplex G+2 house on a 40x50 east-facing plot", 40.0, 50.0, 3),
    ],
)
def test_multifloor_staircase_alignment_and_exports(prompt: str, w: float, length: float, floors: int):
    _brief, layout, critic = _build_multi(prompt, w, length, floors)
    assert layout.floors == floors
    assert layout.staircase_footprint is not None

    # Every floor must contain rooms + a vertically locked staircase shaft matching within 0.01 ft
    stairs = []
    for f in range(floors):
        f_rooms = [r for r in layout.rooms if r.floor == f]
        assert f_rooms, f"Missing rooms on floor {f}"
        st = next((r for r in f_rooms if r.room_type == "staircase"), None)
        assert st is not None, f"Missing staircase on floor {f}"
        stairs.append(st)

        # Zero overlaps within each floor
        polys = [room_to_polygon(r) for r in f_rooms]
        for i in range(len(polys)):
            for j in range(i + 1, len(polys)):
                assert polys[i].intersection(polys[j]).area <= 1e-2

    for i in range(floors - 1):
        assert abs(stairs[i].x - stairs[i + 1].x) <= 0.01
        assert abs(stairs[i].y - stairs[i + 1].y) <= 0.01
        assert abs(stairs[i].width - stairs[i + 1].width) <= 0.01
        assert abs(stairs[i].height - stairs[i + 1].height) <= 0.01

    assert not any(i.code == "STAIRCASE_MISALIGNED" for i in critic.issues)
    assert not any(i.code == "UNREACHABLE_ROOM" for i in critic.issues), critic.issues

    # Multi-floor DXF exports F0_*, F1_* layers side-by-side
    dxf_bytes = render_blueprint_dxf(layout)
    doc = ezdxf.read(io.StringIO(dxf_bytes.decode("utf-8")))
    layer_names = {layer.dxf.name for layer in doc.layers}
    for f in range(floors):
        assert f"F{f}_WALLS_EXT" in layer_names
        assert f"F{f}_LABELS" in layer_names

    # Multi-page PDF exports exactly 1 page per floor
    floor_pngs = [(f, render_blueprint_png(layout, critic=critic, floor=f)) for f in range(floors)]
    pdf_bytes = render_blueprint_pdf(layout, floor_pngs[0][1], floor_pngs=floor_pngs, critic=critic, prompt_summary=prompt)
    assert pdf_bytes.startswith(b"%PDF-")
    page_count = len(re.findall(rb"/Type\s*/Page\b", pdf_bytes))
    assert page_count == floors

    # Three.js offline HTML stacks all floors and contains zero CDN links
    html = render_threejs_html(layout)
    assert '"floors": ' + str(floors) in html
    assert "staircaseFootprint" in html
    assert 'src="http' not in html and 'href="http' not in html


def test_kb_source_kind_and_local_rates_override():
    rates = load_active_rate_table()
    assert rates["standard"][0] <= rates["standard"][1]
    assert rates["basic"][1] <= rates["standard"][1] <= rates["luxury"][1]

    kb_dir = Path(__file__).resolve().parents[1] / "knowledge_base"
    if kb_dir.exists():
        docs = load_kb_documents(kb_dir)
        assert docs
        kinds = {d.metadata.get("source_kind") for d in docs}
        assert "indicative" in kinds
        # User supplied official PDFs under knowledge_base/
        if list(kb_dir.glob("*.pdf")):
            assert "official" in kinds


def test_kb_loader_deduplicates_identical_files(tmp_path: Path):
    sub = tmp_path / "building_byelaws"
    sub.mkdir(parents=True)
    content = "# Bye-Law Sample\nMinimum plot setback front 5 ft rear 3 ft side 2.5 ft for residential plots."
    (sub / "a.md").write_text(content, encoding="utf-8")
    (sub / "b.md").write_text(content, encoding="utf-8")
    docs = load_kb_documents(tmp_path)
    assert len(docs) == 1
    assert docs[0].metadata["source_kind"] == "indicative"


def test_local_rates_json_schema_valid():
    p = Path(__file__).resolve().parents[1] / "knowledge_base" / "cost_sheets" / "local_rates.json"
    data = json.loads(p.read_text(encoding="utf-8"))
    for tier in ("basic", "standard", "luxury"):
        pair = data["rates_inr_per_sqft"][tier]
        assert isinstance(pair, list) and len(pair) == 2 and pair[0] <= pair[1]
