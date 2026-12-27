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
from archagent.export_bundle import BUNDLE_SCHEMA_VERSION, export_run_bundle, validate_manifest
from archagent.geometry.bsp_packer import pack_floor_plan
from archagent.geometry.connectivity import room_to_polygon
from archagent.geometry.validator import validate_layout
from archagent.rag.loader import load_kb_documents
from archagent.rag.rules_engine import (
    compute_buildable_bounds,
    compute_setbacks,
    load_active_rate_table,
)
from archagent.schemas import (
    AgentFallbackInfo,
    BuildableBounds,
    ConnectionEdge,
    CriticResult,
    DoorOpening,
    FloorPlanLayout,
    PlacedRoom,
    Setbacks,
    UIParameters,
)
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


def _make_minimal_multifloor_layout(*, with_passthrough: bool = True, floors: int = 2) -> FloorPlanLayout:
    sb = Setbacks(front_ft=2.0, rear_ft=2.0, left_ft=2.0, right_ft=2.0)
    bb = BuildableBounds(x=2.0, y=2.0, width=26.0, height=32.0)
    rooms = [
        PlacedRoom(id="living_0", name="Living Room", room_type="living", floor=0, x=2.0, y=2.0, width=16.0, height=16.0),
        PlacedRoom(id="stair_0", name="Staircase G", room_type="staircase", floor=0, x=18.0, y=2.0, width=8.0, height=10.0),
        PlacedRoom(id="stair_1", name="Staircase 1F", room_type="staircase", floor=1, x=18.0, y=2.0, width=8.0, height=10.0),
        PlacedRoom(id="bed_1f", name="Bedroom 1F", room_type="bedroom", floor=1, x=6.0, y=2.0, width=12.0, height=12.0),
        PlacedRoom(id="bed_2f", name="Bedroom 2F", room_type="bedroom", floor=1, x=6.0, y=14.0, width=12.0, height=12.0),
        PlacedRoom(
            id="att_wc_1f",
            name="Attached Bath 1F",
            room_type="bathroom",
            floor=1,
            x=2.0,
            y=2.0,
            width=4.0,
            height=6.0,
            is_attached_to="bed_1f",
        ),
    ]
    doors = [
        DoorOpening(id="d_main", floor=0, room_a="living_0", room_b=None, x=10.0, y=2.0, is_main_entrance=True),
        DoorOpening(id="d_g_st", floor=0, room_a="living_0", room_b="stair_0", x=18.0, y=6.0, orientation="vertical"),
        DoorOpening(id="d_1_b1", floor=1, room_a="stair_1", room_b="bed_1f", x=18.0, y=6.0, orientation="vertical"),
        DoorOpening(id="d_1_att", floor=1, room_a="bed_1f", room_b="att_wc_1f", x=6.0, y=5.0, orientation="vertical"),
    ]
    if with_passthrough:
        doors.append(DoorOpening(id="d_b1_b2", floor=1, room_a="bed_1f", room_b="bed_2f", x=12.0, y=14.0))
    else:
        rooms.append(
            PlacedRoom(
                id="corridor_1f",
                name="Landing Hall 1F",
                room_type="corridor",
                floor=1,
                x=18.0,
                y=12.0,
                width=4.0,
                height=8.0,
                is_circulation=True,
            )
        )
        doors.append(DoorOpening(id="d_1_corr", floor=1, room_a="stair_1", room_b="corridor_1f", x=20.0, y=12.0))
        doors.append(
            DoorOpening(id="d_corr_b2", floor=1, room_a="corridor_1f", room_b="bed_2f", x=18.0, y=16.0, orientation="vertical")
        )
    connections = [ConnectionEdge(from_room="stair_0", to_room="stair_1", connection_type="staircase")]
    if floors >= 3:
        rooms.extend(
            [
                PlacedRoom(id="stair_2", name="Staircase 2F", room_type="staircase", floor=2, x=18.0, y=2.0, width=8.0, height=10.0),
                PlacedRoom(id="bed_3a", name="Bedroom 3A", room_type="bedroom", floor=2, x=6.0, y=2.0, width=12.0, height=12.0),
                PlacedRoom(id="bed_3b", name="Bedroom 3B", room_type="bedroom", floor=2, x=6.0, y=14.0, width=12.0, height=12.0),
            ]
        )
        doors.extend(
            [
                DoorOpening(id="d_2_a", floor=2, room_a="stair_2", room_b="bed_3a", x=18.0, y=6.0, orientation="vertical"),
                DoorOpening(id="d_2_ab", floor=2, room_a="bed_3a", room_b="bed_3b", x=12.0, y=14.0),
            ]
        )
        connections.append(ConnectionEdge(from_room="stair_1", to_room="stair_2", connection_type="staircase"))

    return FloorPlanLayout(
        plot_width_ft=30.0,
        plot_length_ft=36.0,
        facing="N",
        floors=floors,
        staircase_footprint=BuildableBounds(x=18.0, y=2.0, width=8.0, height=10.0),
        setbacks=sb,
        buildable=bb,
        rooms=rooms,
        doors=doors,
        connections=connections,
    )


def test_upper_floor_passthrough_privacy_bfs():
    bad_layout = _make_minimal_multifloor_layout(with_passthrough=True, floors=3)
    bad_critic = validate_layout(bad_layout)
    pass_through_ids = {rid for iss in bad_critic.issues if iss.code == "BEDROOM_PASS_THROUGH" for rid in iss.room_ids}
    assert not bad_critic.passed
    assert "bed_2f" in pass_through_ids
    assert "bed_3b" in pass_through_ids
    # Attached bathroom off its parent bedroom is permitted
    assert "att_wc_1f" not in pass_through_ids

    good_layout = _make_minimal_multifloor_layout(with_passthrough=False, floors=2)
    good_critic = validate_layout(good_layout)
    assert not any(iss.code == "BEDROOM_PASS_THROUGH" for iss in good_critic.issues)
    assert not any(iss.code == "UNREACHABLE_ROOM" for iss in good_critic.issues)


def test_export_bundle_unique_run_ids_and_manifest_hashes(tmp_path: Path):
    import hashlib

    layout = _make_minimal_multifloor_layout(with_passthrough=False, floors=2)
    critic = validate_layout(layout)
    fallback = [
        AgentFallbackInfo(
            agent_name="layout_generator",
            model_attempted="llama3.1:8b",
            available=False,
            structured_ok=False,
            fallback_reason="Offline test",
            fallback_path="deterministic_zoning",
            is_degraded=True,
        )
    ]

    run_a = export_run_bundle(
        tmp_path,
        raw_prompt="2BHK test prompt",
        ui_params=UIParameters(plot_width_ft=30.0, plot_length_ft=36.0, floors=2),
        layout=layout,
        svg_str="<svg xmlns='http://www.w3.org/2000/svg'></svg>",
        png_bytes=b"\x89PNG\r\n\x1a\nfake",
        three_html="<html><body>offline</body></html>",
        dxf_bytes=b"0\nSECTION\n",
        pdf_bytes=b"%PDF-1.4\n",
        critic=critic,
        fallback_info=fallback,
    )
    run_b = export_run_bundle(
        tmp_path,
        raw_prompt="2BHK test prompt",
        ui_params=UIParameters(plot_width_ft=30.0, plot_length_ft=36.0, floors=2),
        layout=layout,
        svg_str="<svg xmlns='http://www.w3.org/2000/svg'></svg>",
        png_bytes=b"\x89PNG\r\n\x1a\nfake",
        three_html="<html><body>offline</body></html>",
        critic=critic,
    )

    id_re = re.compile(r"^plan_\d{8}_\d{6}_[0-9a-f]{6}$")
    assert id_re.match(run_a.name)
    assert id_re.match(run_b.name)
    assert run_a != run_b
    assert not list(tmp_path.glob(".staging_*"))

    manifest = json.loads((run_a / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["schema_version"] == BUNDLE_SCHEMA_VERSION == "1.2"
    assert manifest["run_id"] == run_a.name
    assert manifest["llm_degraded"] is True
    assert manifest["compliance_status"] == "UNVERIFIED"
    assert manifest["cost_status"] == "INSUFFICIENT_COST_DATA"
    assert "git_commit" in manifest
    assert manifest["terminal_status"] == "PASSED"
    assert manifest["geometry_validation_status"] == "VALIDATED_GEOMETRY_ONLY"

    for fname in manifest["files"]:
        if fname == "manifest.json":
            continue
        fpath = run_a / fname
        entry = manifest["file_entries"][fname]
        data = fpath.read_bytes()
        assert entry["size_bytes"] == len(data)
        assert entry["sha256"] == hashlib.sha256(data).hexdigest()


def test_export_bundle_failed_critic_never_marked_valid(tmp_path: Path):
    layout = _make_minimal_multifloor_layout(with_passthrough=True, floors=2)
    failed_critic = CriticResult(passed=False, score=80.0, hard_errors=1, warnings=0)

    run_dir = export_run_bundle(
        tmp_path,
        raw_prompt="failed layout test",
        ui_params=None,
        layout=layout,
        svg_str="<svg></svg>",
        png_bytes=b"png",
        three_html="<html></html>",
        critic=failed_critic,
        terminal_status="PASSED",  # Must be overridden because critic.passed is False
    )
    manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["critic_passed"] is False
    assert manifest["geometry_validation_status"] == "FAILED"
    assert manifest["terminal_status"] == "FAILED"

    tampered = dict(manifest, geometry_validation_status="VALIDATED_GEOMETRY_ONLY")
    with pytest.raises(ValueError, match="critic_passed is False"):
        validate_manifest(run_dir, tampered)


def test_export_bundle_cleans_staging_on_failure(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    import archagent.export_bundle as eb

    layout = _make_minimal_multifloor_layout(with_passthrough=False, floors=2)
    critic = validate_layout(layout)

    def _boom(_bundle_dir, _manifest):
        raise ValueError("Injected manifest validation failure")

    monkeypatch.setattr(eb, "validate_manifest", _boom)
    with pytest.raises(ValueError, match="Injected manifest validation failure"):
        export_run_bundle(
            tmp_path,
            raw_prompt="boom",
            ui_params=None,
            layout=layout,
            svg_str="<svg></svg>",
            png_bytes=b"png",
            three_html="<html></html>",
            critic=critic,
        )

    assert list(tmp_path.iterdir()) == []


def test_export_bundle_records_resolved_floors_and_cross_export_consistency(tmp_path: Path):
    from archagent.viz.dxf_exporter import render_blueprint_dxf
    from archagent.viz.model_3d import render_threejs_html
    from archagent.viz.png_exporter import render_blueprint_png
    from archagent.viz.svg_renderer import render_blueprint_svg

    layout = _make_minimal_multifloor_layout(with_passthrough=False, floors=2)
    critic = validate_layout(layout)
    svg_str = render_blueprint_svg(layout, critic=critic, floor=0)
    png_bytes = render_blueprint_png(layout, critic=critic, floor=0)
    dxf_bytes = render_blueprint_dxf(layout)
    three_html = render_threejs_html(layout, height_px=400)

    # Sidebar ui_params.floors=1 while resolved layout.floors=2 (prompt override case)
    run_dir = export_run_bundle(
        tmp_path,
        raw_prompt="2BHK 2-floors north-facing house",
        ui_params=UIParameters(plot_width_ft=30.0, plot_length_ft=36.0, floors=1),
        layout=layout,
        svg_str=svg_str,
        png_bytes=png_bytes,
        three_html=three_html,
        dxf_bytes=dxf_bytes,
        critic=critic,
    )
    manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["ui_params"]["floors"] == 1
    assert manifest["resolved_floors"] == 2

    # Same canonical FloorPlanLayout rooms appear in SVG, DXF, and Three.js HTML
    dxf_text = dxf_bytes.decode("utf-8", errors="ignore")
    for room in layout.rooms:
        assert room.name in three_html
        assert room.name in dxf_text
        if room.floor == 0:
            assert room.name in svg_str
