"""Golden prompt regression matrix + standards/KB/bundle contract tests (100% offline, no Ollama)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from langchain_core.documents import Document

from archagent.agents.compliance_cost import run_compliance_cost
from archagent.agents.intent_parser import parse_spatial_intent
from archagent.agents.requirement_analyst import run_requirement_analyst
from archagent.export_bundle import BUNDLE_SCHEMA_VERSION, export_run_bundle
from archagent.geometry.bsp_packer import pack_floor_plan
from archagent.geometry.validator import validate_layout
from archagent.rag.rules_engine import compute_buildable_bounds, compute_setbacks
from archagent.rag.store import compute_kb_fingerprint
from archagent.schemas import UIParameters
from archagent.standards import (
    check_ceiling_height_standard,
    check_room_request_standard,
    select_zoning_template_key,
)


class _StubLLM:
    def invoke(self, _messages):
        class _Msg:
            content = "Stub compliance summary for offline golden tests."

        return _Msg()


class _StubTemplateStore:
    def query(self, category: str, _query_text: str, k: int = 3):
        if category == "zoning_templates":
            # Intentionally return ALL 4 templates in wrong order (Compact first) to verify deterministic tier selection!
            return [
                Document(page_content="Compact Spine Template rules", metadata={"category": category, "source_file": "zoning.md", "section": "Compact Spine Template (Plot Area up to 950 sq.ft)"}),
                Document(page_content="Standard L-Hub & Spine Template rules", metadata={"category": category, "source_file": "zoning.md", "section": "Standard L-Hub & Spine Template (Plot Area 951 to 1,600 sq.ft)"}),
                Document(page_content="Medium Asymmetric Wing Template rules", metadata={"category": category, "source_file": "zoning.md", "section": "Medium Asymmetric Wing Template (Plot Area 1,601 to 2,600 sq.ft)"}),
                Document(page_content="Large Villa Garden-Buffer Template rules", metadata={"category": category, "source_file": "zoning.md", "section": "Large Villa Garden-Buffer Template (Plot Area above 2,600 sq.ft)"}),
            ][:k]
        return [
            Document(page_content="Indicative stub citation.", metadata={"category": category, "source_file": f"{category}.md", "section": "Stub"}),
        ]


class _OfflineLLM:
    def with_structured_output(self, *_args, **_kwargs):
        raise RuntimeError("Offline test — use deterministic fallback")

    def invoke(self, _messages):
        raise RuntimeError("Offline test — use deterministic fallback")


def _run_case(prompt: str, w: float, length: float, facing: str = "N", variant: int = 0, cap_scale: bool = True):
    ui = UIParameters(plot_width_ft=w, plot_length_ft=length, facing=facing, layout_variant=variant, cap_human_scale=cap_scale)  # type: ignore[arg-type]
    brief = run_requirement_analyst(
        {"raw_prompt": prompt, "ui_params": ui, "errors": [], "agent_logs": []},
        llm_override=_OfflineLLM(),
    )["brief"]
    sb = compute_setbacks(w, length)
    bb = compute_buildable_bounds(w, length, sb)
    layout = pack_floor_plan(brief, sb, bb, ceiling_height_ft=ui.ceiling_height_ft, cap_human_scale=cap_scale)
    critic = validate_layout(layout, adjacencies=brief.adjacencies, brief=brief)
    return ui, brief, layout, critic


def test_golden_2bhk_30x40_north():
    _ui, _brief, _layout, critic = _run_case("2BHK north-facing house on a 30x40 plot", 30.0, 40.0, "N")
    assert critic.passed, critic.issues
    assert critic.single_entry_bedrooms_ok


def test_golden_3bhk_40x50_east():
    _ui, _brief, layout, critic = _run_case("3BHK east-facing house on a 40x50 plot", 40.0, 50.0, "E")
    assert critic.passed, critic.issues
    living = next(r for r in layout.rooms if r.room_type == "living")
    max_bed = max((r for r in layout.rooms if r.room_type in {"master_bedroom", "bedroom"}), key=lambda r: r.area_sqft)
    assert living.area_sqft >= max_bed.area_sqft * 0.95


def test_golden_50x60_garden_buffer_and_template_selection():
    ui, brief, layout, critic = _run_case("2BHK house on a 50x60 north-facing plot", 50.0, 60.0, "N", cap_scale=True)
    assert critic.passed, critic.issues
    assert layout.active_envelope.area_sqft < layout.buildable.area_sqft

    res = run_compliance_cost(
        {"brief": brief, "ui_params": ui, "errors": [], "agent_logs": []},
        store_override=_StubTemplateStore(),  # type: ignore[arg-type]
        llm_override=_StubLLM(),
    )
    assert "Large Villa Garden-Buffer Template" in res["compliance"].zoning_template_name
    assert select_zoning_template_key(3000.0) == "Large Villa Garden-Buffer Template"


def test_golden_strict_exclusions_no_hallway_no_attached_bath():
    _ui, brief, layout, critic = _run_case(
        "2BHK house with no hallway and no bathroom in master bedroom",
        40.0,
        50.0,
        "N",
    )
    assert critic.passed, critic.issues
    assert brief.allow_hallway is False
    assert all(r.room_type != "corridor" for r in layout.rooms)
    assert all(r.is_attached_to is None for r in layout.rooms)


def test_golden_oversized_total_area_conflict():
    max_legal = compute_buildable_bounds(30.0, 40.0, compute_setbacks(30.0, 40.0)).area_sqft
    intent = parse_spatial_intent("2BHK house total area 2000 sq ft", facing="N", max_legal_buildable_sqft=max_legal)
    assert intent.total_area_exceeds_buildable is True
    assert f"{max_legal:.0f}" in intent.area_conflict_message


@pytest.mark.parametrize("variant", [0, 1, 2, 3])
def test_golden_open_hub_respects_compass_position_hints(variant: int):
    _ui, _brief, layout, critic = _run_case(
        "2BHK house with no hallway and kitchen in SW corner",
        40.0,
        50.0,
        "N",
        variant=variant,
    )
    assert critic.passed, critic.issues
    env_cx = layout.active_envelope.x + layout.active_envelope.width / 2.0
    kitchen = next(r for r in layout.rooms if r.room_type == "kitchen")
    # For N-facing, SW maps to plot-local back + right!
    assert kitchen.cx >= env_cx - 0.5, f"variant={variant}: kitchen landed left ({kitchen.cx:.1f} < {env_cx:.1f})"


def test_golden_common_toilet_privacy():
    _ui, _brief, layout, critic = _run_case("3BHK house with 1 attached bath and 1 common toilet", 40.0, 50.0, "N")
    assert critic.passed, critic.issues
    common_wcs = [r for r in layout.rooms if "common" in r.id.lower() or "common" in r.name.lower()]
    assert common_wcs
    for wc in common_wcs:
        assert wc.is_attached_to is None
    assert not any(i.code == "COMMON_TOILET_PRIVATE_ACCESS" for i in critic.issues)


def test_standards_range_warnings_surface_clear_messages():
    assert check_ceiling_height_standard(10.0) is None
    low_ceil = check_ceiling_height_standard(8.0)
    assert low_ceil is not None and "not according to standards" in low_ceil and "9.0" in low_ceil and "12.0" in low_ceil

    high_ceil = check_ceiling_height_standard(13.5)
    assert high_ceil is not None and "9.0" in high_ceil and "12.0" in high_ceil

    bad_toilet = check_room_request_standard("toilet", target_area_sqft=120.0)
    assert bad_toilet is not None and "16–68" in bad_toilet or ("16" in (bad_toilet or "") and "68" in (bad_toilet or ""))

    small_bed = check_room_request_standard("bedroom", width_ft=7.0, length_ft=10.0)
    assert small_bed is not None and "not according to standards" in small_bed


def test_kb_fingerprint_deterministic(tmp_path: Path):
    kb = tmp_path / "kb"
    (kb / "cat").mkdir(parents=True)
    f = kb / "cat" / "doc.md"
    f.write_text("# Test\nRule A\n", encoding="utf-8")
    fp1 = compute_kb_fingerprint(kb)
    fp2 = compute_kb_fingerprint(kb)
    assert fp1 == fp2 and len(fp1) == 64
    f.write_text("# Test\nRule B\n", encoding="utf-8")
    assert compute_kb_fingerprint(kb) != fp1


def test_export_run_bundle_writes_standard_8_files(tmp_path: Path):
    ui, brief, layout, critic = _run_case("2BHK north-facing house on a 30x40 plot", 30.0, 40.0, "N")
    run_dir = export_run_bundle(
        tmp_path,
        raw_prompt="2BHK north-facing house",
        ui_params=ui,
        layout=layout,
        svg_str="<svg></svg>",
        png_bytes=b"\x89PNG",
        three_html="<html></html>",
        brief=brief,
        compliance=None,
        critic=critic,
        critic_history=[],
        kb_fingerprint="abc123",
    )
    expected = {
        "manifest.json",
        "brief.json",
        "compliance.json",
        "layout.json",
        "critic.json",
        "blueprint.svg",
        "blueprint.png",
        "model_3d.html",
    }
    assert {p.name for p in run_dir.iterdir()} == expected
    manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["schema_version"] == BUNDLE_SCHEMA_VERSION
    assert manifest["kb_fingerprint"] == "abc123"
    assert manifest["critic_passed"] is True
