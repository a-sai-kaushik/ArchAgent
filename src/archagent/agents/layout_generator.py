"""Agent 3: Layout Generator — Architect LLM (RAG Template + Connections) + Staggered Spine-BSP Solver."""

from __future__ import annotations

from archagent.config import get_settings
from archagent.geometry.bsp_packer import pack_floor_plan
from archagent.llm import create_chat_llm, invoke_structured_with_retry
from archagent.schemas import (
    ArchAgentState,
    ArchitecturalBrief,
    CriticResult,
    RoomZoning,
    ZoningPlan,
)

_SYSTEM_PROMPT = """You are Agent 3 (Chief Architect — Zoning & Circulation Planner) for Indian single-floor homes.
Think like a real residential architect in 4 steps BEFORE outputting JSON:
1. Divide the buildable area into Public (Front), Semi-Private (Center), and Private (Rear) wings using the retrieved Zoning Template.
2. Assign ONLY the exact room IDs from the locked brief — NEVER invent or add extra rooms.
3. Keep realistic area_weight multipliers (0.85 to 1.25; Living >= Bedroom; Toilets compact).
4. Plan explicit `connections` so a dedicated Hallway/Passage serves EVERY bedroom with EXACTLY 1 entry door (+1 attached bath door max).
Allowed ZoneBand literals: front_left, front_center, front_right, mid_left, mid_center, mid_right, back_left, back_center, back_right."""


def _baseline_zoning(brief: ArchitecturalBrief) -> ZoningPlan:
    return ZoningPlan(
        assignments=[
            RoomZoning(
                room_id=r.id,
                zone=r.preferred_zone,
                area_weight=1.0,
                attach_to=r.is_attached_to,
                rationale="Architect template baseline zoning",
            )
            for r in brief.rooms
        ],
        connections=list(brief.connections),
        design_notes="Staggered Spine-BSP baseline using retrieved architectural template.",
    )


def _apply_deterministic_repairs(
    zoning: ZoningPlan,
    brief: ArchitecturalBrief,
    critic: CriticResult | None,
) -> ZoningPlan:
    """Lock assignments strictly to brief rooms and nudge failing weights cleanly."""
    by_id = {r.id: r for r in brief.rooms}
    assign_map: dict[str, RoomZoning] = {a.room_id: a for a in zoning.assignments if a.room_id in by_id}

    for r in brief.rooms:
        if r.id not in assign_map:
            assign_map[r.id] = RoomZoning(
                room_id=r.id,
                zone=r.preferred_zone,
                area_weight=1.0,
                attach_to=r.is_attached_to,
            )

    if critic and critic.issues:
        for issue in critic.issues:
            if issue.code in {"MIN_DIMENSION", "TIGHT_DIMENSION", "SIZE_HIERARCHY"}:
                for rid in issue.room_ids:
                    if rid in assign_map and by_id[rid].room_type not in {"toilet", "bathroom", "pooja", "utility"}:
                        curr = assign_map[rid]
                        assign_map[rid] = curr.model_copy(
                            update={"area_weight": round(min(1.4, curr.area_weight * 1.15), 2)}
                        )

    return ZoningPlan(
        assignments=list(assign_map.values()),
        connections=zoning.connections or list(brief.connections),
        design_notes=zoning.design_notes,
    )


def run_layout_generator(state: ArchAgentState, llm_override=None) -> dict:
    """LangGraph node for Agent 3: Architect Zoning + Staggered Spine-BSP Solver."""
    brief = state.get("brief")
    compliance = state.get("compliance")
    if brief is None or compliance is None:
        raise ValueError("Agent 3 requires `brief` and `compliance`.")

    settings = get_settings()
    ui = state.get("ui_params")
    prev_critic = state.get("critic_result")
    prev_zoning = state.get("zoning_plan")
    iteration = int(state.get("iteration") or 0) + 1
    errors = list(state.get("errors") or [])
    logs = list(state.get("agent_logs") or [])

    room_list_str = "\n".join(
        f"- id={r.id}, name={r.name}, type={r.room_type}, target={r.target_area_sqft:.0f}sqft, attached_to={r.is_attached_to}"
        for r in brief.rooms
    )
    template_block = (
        f"Retrieved Zoning Template ({compliance.zoning_template_name}):\n{compliance.zoning_template_excerpt}"
        if compliance.zoning_template_name
        else "Use asymmetric Public Front -> Semi-Private Hub -> Hallway Spine -> Private Rear zoning."
    )
    feedback_str = "None (first attempt)."
    if prev_critic and prev_critic.issues:
        feedback_str = "\n".join(
            f"- [{i.severity.upper()}] {i.code} ({', '.join(i.room_ids)}): {i.message}"
            for i in prev_critic.issues[:8]
        )

    user_msg = (
        f"Attempt #{iteration} | Facing: {brief.facing} | Buildable: {compliance.buildable.width:.1f}x{compliance.buildable.height:.1f} ft\n\n"
        f"{template_block}\n\n"
        f"LOCKED Room List (do NOT add or drop rooms):\n{room_list_str}\n\n"
        f"Previous Critic feedback:\n{feedback_str}\n"
    )

    candidate: ZoningPlan | None = None
    try:
        llm = llm_override or create_chat_llm(model_override=ui.llm_model if ui else None)
        candidate, err = invoke_structured_with_retry(llm, ZoningPlan, _SYSTEM_PROMPT, user_msg)
        if err:
            errors.append(f"Agent 3 (iter {iteration}) zoning fallback: {err[:140]}")
    except Exception as exc:
        errors.append(f"Agent 3 (iter {iteration}) Ollama unavailable: {str(exc)[:140]}")

    if candidate is None or not candidate.assignments:
        candidate = prev_zoning or _baseline_zoning(brief)

    repaired_zoning = _apply_deterministic_repairs(candidate, brief, prev_critic)

    layout = pack_floor_plan(
        brief=brief,
        setbacks=compliance.setbacks,
        buildable=compliance.buildable,
        zoning=repaired_zoning,
        ceiling_height_ft=ui.ceiling_height_ft if ui else settings.default_ceiling_height_ft,
        ext_thickness_ft=settings.exterior_wall_thickness_ft,
        int_thickness_ft=settings.interior_wall_thickness_ft,
        cap_human_scale=ui.cap_human_scale if ui else True,
        solver_engine=ui.solver_engine if ui else "auto",
    )

    logs.append(
        f"Agent 3 ({layout.solver_name}, attempt {iteration}): Placed {len(layout.rooms)} room(s) "
        f"(incl. circulation), {len(layout.doors)} opening(s), envelope {layout.active_envelope.width:.1f}x{layout.active_envelope.height:.1f} ft."
    )
    return {
        "zoning_plan": repaired_zoning,
        "layout": layout,
        "iteration": iteration,
        "errors": errors,
        "agent_logs": logs,
    }
