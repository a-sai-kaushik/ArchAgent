"""Agent 4: Spatial Critic — validates geometry with Shapely and controls refinement loop."""

from __future__ import annotations

from archagent.geometry.validator import validate_layout
from archagent.schemas import ArchAgentState, CriticAttempt, CriticResult


def critic_rank_key(result: CriticResult) -> tuple[bool, bool, int, float]:
    """Strict lexicographic ranking: zero hard errors > passed > fewer hard errors > score."""
    return (
        result.hard_errors == 0,
        bool(result.passed),
        -int(result.hard_errors),
        float(result.score),
    )


def run_spatial_critic(state: ArchAgentState) -> dict:
    """LangGraph node for Agent 4: Spatial Critic."""
    layout = state.get("layout")
    brief = state.get("brief")
    if layout is None:
        raise ValueError("Agent 4 requires `layout` from Agent 3.")

    iteration = int(state.get("iteration") or 1)
    zoning = state.get("zoning_plan")
    history = list(state.get("critic_history") or [])
    logs = list(state.get("agent_logs") or [])
    best_layout = state.get("best_layout")
    best_result = state.get("best_critic_result")
    best_score = float(state.get("best_critic_score", -1.0))

    result = validate_layout(layout, adjacencies=brief.adjacencies if brief else [], brief=brief)

    history.append(
        CriticAttempt(
            iteration=iteration,
            score=result.score,
            passed=result.passed,
            hard_errors=result.hard_errors,
            warnings=result.warnings,
            zoning_notes=(zoning.design_notes if zoning else ""),
            issues=result.issues,
        )
    )

    # Atomically update (best_layout, best_critic_result, best_critic_score) as a matched pair.
    if best_layout is None or best_result is None or critic_rank_key(result) > critic_rank_key(best_result):
        best_layout = layout
        best_result = result
        best_score = result.score

    logs.append(f"Agent 4 (Spatial Critic, attempt {iteration}): {result.summary}")
    return {
        "critic_result": result,
        "critic_history": history,
        "best_layout": best_layout,
        "best_critic_result": best_result,
        "best_critic_score": best_score,
        "agent_logs": logs,
    }
