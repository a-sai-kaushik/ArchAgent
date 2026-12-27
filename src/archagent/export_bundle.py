"""Standardized run export bundle writer for ArchAgent outputs/plan_* directories."""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

from archagent.schemas import (
    ArchitecturalBrief,
    ComplianceReport,
    CriticAttempt,
    CriticResult,
    FloorPlanLayout,
    UIParameters,
)

BUNDLE_SCHEMA_VERSION = "1.1"


def export_run_bundle(
    out_dir: Path,
    *,
    raw_prompt: str,
    ui_params: UIParameters | None,
    layout: FloorPlanLayout,
    svg_str: str,
    png_bytes: bytes,
    three_html: str,
    dxf_bytes: bytes | None = None,
    pdf_bytes: bytes | None = None,
    brief: ArchitecturalBrief | None = None,
    compliance: ComplianceReport | None = None,
    critic: CriticResult | None = None,
    critic_history: list[CriticAttempt] | None = None,
    kb_fingerprint: str = "",
) -> Path:
    """Write the standardized ArchAgent output bundle under `outputs/plan_YYYYMMDD_HHMMSS/`."""
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = out_dir / f"plan_{stamp}"
    run_dir.mkdir(parents=True, exist_ok=True)

    layout_json = layout.model_dump_json(indent=2)
    (run_dir / "layout.json").write_text(layout_json, encoding="utf-8")
    (run_dir / "blueprint.svg").write_text(svg_str, encoding="utf-8")
    (run_dir / "blueprint.png").write_bytes(png_bytes)
    (run_dir / "model_3d.html").write_text(three_html, encoding="utf-8")

    files = [
        "manifest.json",
        "brief.json",
        "compliance.json",
        "layout.json",
        "critic.json",
        "blueprint.svg",
        "blueprint.png",
        "model_3d.html",
    ]
    if dxf_bytes is not None:
        (run_dir / "blueprint.dxf").write_bytes(dxf_bytes)
        files.append("blueprint.dxf")
    if pdf_bytes is not None:
        (run_dir / "presentation_sheet.pdf").write_bytes(pdf_bytes)
        files.append("presentation_sheet.pdf")

    (run_dir / "brief.json").write_text(
        brief.model_dump_json(indent=2) if brief is not None else "{}",
        encoding="utf-8",
    )
    (run_dir / "compliance.json").write_text(
        compliance.model_dump_json(indent=2) if compliance is not None else "{}",
        encoding="utf-8",
    )
    critic_payload = {
        "result": critic.model_dump() if critic is not None else None,
        "history": [a.model_dump() for a in (critic_history or [])],
    }
    (run_dir / "critic.json").write_text(json.dumps(critic_payload, indent=2), encoding="utf-8")

    manifest = {
        "schema_version": BUNDLE_SCHEMA_VERSION,
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "raw_prompt": raw_prompt,
        "ui_params": ui_params.model_dump() if ui_params is not None else None,
        "solver_name": layout.solver_name,
        "critic_score": critic.score if critic is not None else None,
        "critic_passed": critic.passed if critic is not None else None,
        "room_count": len(layout.rooms),
        "kb_fingerprint": kb_fingerprint,
        "files": files,
    }
    (run_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return run_dir
