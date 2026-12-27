"""Standardized atomic run export bundle writer for ArchAgent outputs/plan_* directories."""

from __future__ import annotations

import hashlib
import json
import os
import re
import secrets
import shutil
import subprocess
from datetime import datetime
from pathlib import Path
from typing import Any

from archagent.schemas import (
    AgentFallbackInfo,
    ArchitecturalBrief,
    ComplianceReport,
    CriticAttempt,
    CriticResult,
    FloorPlanLayout,
    UIParameters,
)

BUNDLE_SCHEMA_VERSION = "1.2"

_REQUIRED_MANIFEST_KEYS = (
    "schema_version",
    "run_id",
    "created_at",
    "raw_prompt",
    "solver_name",
    "critic_score",
    "critic_passed",
    "geometry_validation_status",
    "terminal_status",
    "compliance_status",
    "llm_degraded",
    "cost_status",
    "git_commit",
    "room_count",
    "kb_fingerprint",
    "files",
    "file_entries",
)
_SHA256_HEX_RE = re.compile(r"^[0-9a-f]{64}$")


def _generate_run_id(out_dir: Path) -> str:
    """Return a unique run ID formatted as `plan_YYYYMMDD_HHMMSS_<6hex>`."""
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    for _ in range(16):
        candidate = f"plan_{stamp}_{secrets.token_hex(3)}"
        if not (out_dir / candidate).exists() and not (out_dir / f".staging_{candidate}").exists():
            return candidate
    return f"plan_{stamp}_{secrets.token_hex(6)}"


def _get_git_commit() -> str:
    """Return the current short git commit hash, or empty string if unavailable."""
    try:
        repo_root = Path(__file__).resolve().parents[2]
        res = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=repo_root,
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if res.returncode == 0:
            return res.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return ""
    return ""


def _file_sha256_and_size(path: Path) -> dict[str, Any]:
    """Compute SHA-256 hex digest and byte length for a written file."""
    hasher = hashlib.sha256()
    size_bytes = 0
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(65536)
            if not chunk:
                break
            hasher.update(chunk)
            size_bytes += len(chunk)
    return {"sha256": hasher.hexdigest(), "size_bytes": size_bytes}


def _resolve_statuses(
    *,
    critic: CriticResult | None,
    compliance: ComplianceReport | None,
    terminal_status: str | None,
    compliance_status: str | None,
    llm_degraded: bool | None,
    cost_status: str | None,
    fallback_info: list[AgentFallbackInfo] | None,
) -> tuple[str, str, str, bool, str]:
    """Resolve honest manifest statuses; never imply validation when critic failed."""
    critic_failed = critic is not None and (not critic.passed or critic.hard_errors > 0)

    if critic is None:
        geom_status = "UNVERIFIED"
    elif critic_failed:
        geom_status = "FAILED"
    else:
        geom_status = "VALIDATED_GEOMETRY_ONLY"

    if terminal_status:
        resolved_terminal = str(terminal_status)
        if critic_failed and resolved_terminal == "PASSED":
            resolved_terminal = "FAILED"
    elif critic is None:
        resolved_terminal = "UNVERIFIED"
    elif critic_failed:
        resolved_terminal = "FAILED"
    else:
        resolved_terminal = "PASSED"

    resolved_compliance = (
        str(compliance_status)
        if compliance_status
        else str(getattr(compliance, "compliance_status", "UNVERIFIED") or "UNVERIFIED")
    )

    if llm_degraded is not None:
        resolved_degraded = bool(llm_degraded)
    elif fallback_info:
        resolved_degraded = any(bool(getattr(item, "is_degraded", False)) for item in fallback_info)
    else:
        resolved_degraded = False

    if cost_status:
        resolved_cost = str(cost_status)
    elif compliance is not None and getattr(compliance, "cost", None) is not None:
        resolved_cost = str(getattr(compliance.cost, "status", "INSUFFICIENT_COST_DATA") or "INSUFFICIENT_COST_DATA")
    else:
        resolved_cost = "INSUFFICIENT_COST_DATA"

    return geom_status, resolved_terminal, resolved_compliance, resolved_degraded, resolved_cost


def validate_manifest(bundle_dir: Path, manifest: dict[str, Any]) -> None:
    """Validate manifest schema completeness, artifact hashes, sizes, and status honesty."""
    missing = [key for key in _REQUIRED_MANIFEST_KEYS if key not in manifest]
    if missing:
        raise ValueError(f"Manifest missing required keys: {missing}")

    if manifest["schema_version"] != BUNDLE_SCHEMA_VERSION:
        raise ValueError(
            f"Unsupported manifest schema_version={manifest['schema_version']!r}; expected {BUNDLE_SCHEMA_VERSION!r}"
        )

    critic_passed = manifest["critic_passed"]
    if critic_passed is False:
        if manifest["geometry_validation_status"] == "VALIDATED_GEOMETRY_ONLY":
            raise ValueError("Manifest cannot mark geometry validated when critic_passed is False.")
        if manifest["terminal_status"] == "PASSED":
            raise ValueError("Manifest cannot set terminal_status='PASSED' when critic_passed is False.")

    files = manifest["files"]
    entries = manifest["file_entries"]
    if not isinstance(files, list) or not isinstance(entries, dict):
        raise ValueError("Manifest 'files' must be a list and 'file_entries' must be a dict.")

    payload_files = [name for name in files if name != "manifest.json"]
    for fname in payload_files:
        fpath = bundle_dir / fname
        if not fpath.is_file():
            raise ValueError(f"Manifest references missing file: {fname}")
        entry = entries.get(fname)
        if not isinstance(entry, dict):
            raise ValueError(f"Manifest missing checksum/size entry for file: {fname}")
        sha = entry.get("sha256", "")
        size = entry.get("size_bytes")
        if not isinstance(sha, str) or not _SHA256_HEX_RE.match(sha):
            raise ValueError(f"Manifest has invalid sha256 for file: {fname}")
        actual_size = fpath.stat().st_size
        if not isinstance(size, int) or size != actual_size:
            raise ValueError(f"Manifest size mismatch for {fname}: recorded={size}, actual={actual_size}")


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
    terminal_status: str | None = None,
    compliance_status: str | None = None,
    llm_degraded: bool | None = None,
    cost_status: str | None = None,
    fallback_info: list[AgentFallbackInfo] | None = None,
) -> Path:
    """Atomically write the standardized ArchAgent bundle under `outputs/plan_YYYYMMDD_HHMMSS_<6hex>/`."""
    out_dir.mkdir(parents=True, exist_ok=True)
    run_id = _generate_run_id(out_dir)
    staging_dir = out_dir / f".staging_{run_id}"
    run_dir = out_dir / run_id
    staging_dir.mkdir(parents=False, exist_ok=False)

    try:
        layout_json = layout.model_dump_json(indent=2)
        (staging_dir / "layout.json").write_text(layout_json, encoding="utf-8")
        (staging_dir / "blueprint.svg").write_text(svg_str, encoding="utf-8")
        (staging_dir / "blueprint.png").write_bytes(png_bytes)
        (staging_dir / "model_3d.html").write_text(three_html, encoding="utf-8")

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
            (staging_dir / "blueprint.dxf").write_bytes(dxf_bytes)
            files.append("blueprint.dxf")
        if pdf_bytes is not None:
            (staging_dir / "presentation_sheet.pdf").write_bytes(pdf_bytes)
            files.append("presentation_sheet.pdf")

        (staging_dir / "brief.json").write_text(
            brief.model_dump_json(indent=2) if brief is not None else "{}",
            encoding="utf-8",
        )
        (staging_dir / "compliance.json").write_text(
            compliance.model_dump_json(indent=2) if compliance is not None else "{}",
            encoding="utf-8",
        )
        critic_payload = {
            "result": critic.model_dump() if critic is not None else None,
            "history": [a.model_dump() for a in (critic_history or [])],
        }
        (staging_dir / "critic.json").write_text(json.dumps(critic_payload, indent=2), encoding="utf-8")

        file_entries: dict[str, dict[str, Any]] = {}
        for fname in files:
            if fname == "manifest.json":
                continue
            file_entries[fname] = _file_sha256_and_size(staging_dir / fname)

        geom_status, resolved_terminal, resolved_compliance, resolved_degraded, resolved_cost = _resolve_statuses(
            critic=critic,
            compliance=compliance,
            terminal_status=terminal_status,
            compliance_status=compliance_status,
            llm_degraded=llm_degraded,
            cost_status=cost_status,
            fallback_info=fallback_info,
        )

        manifest: dict[str, Any] = {
            "schema_version": BUNDLE_SCHEMA_VERSION,
            "run_id": run_id,
            "created_at": datetime.now().isoformat(timespec="seconds"),
            "raw_prompt": raw_prompt,
            "ui_params": ui_params.model_dump() if ui_params is not None else None,
            "solver_name": layout.solver_name,
            "critic_score": critic.score if critic is not None else None,
            "critic_passed": bool(critic.passed) if critic is not None else None,
            "geometry_validation_status": geom_status,
            "terminal_status": resolved_terminal,
            "compliance_status": resolved_compliance,
            "llm_degraded": resolved_degraded,
            "fallback_info": [item.model_dump() for item in (fallback_info or [])],
            "cost_status": resolved_cost,
            "git_commit": _get_git_commit(),
            "resolved_floors": int(layout.floors),
            "room_count": len(layout.rooms),
            "kb_fingerprint": kb_fingerprint,
            "files": files,
            "file_entries": file_entries,
        }
        (staging_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        validate_manifest(staging_dir, manifest)

        os.rename(staging_dir, run_dir)
    except Exception:
        shutil.rmtree(staging_dir, ignore_errors=True)
        raise

    return run_dir
