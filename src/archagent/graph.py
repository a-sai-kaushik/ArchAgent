"""LangGraph cyclic multi-agent workflow wiring all 4 specialist ArchAgent nodes."""

from __future__ import annotations

from collections.abc import Callable
from typing import Literal

from langgraph.graph import END, START, StateGraph

from archagent.agents.compliance_cost import run_compliance_cost
from archagent.agents.layout_generator import run_layout_generator
from archagent.agents.requirement_analyst import run_requirement_analyst
from archagent.agents.spatial_critic import run_spatial_critic
from archagent.rag.store import LocalKnowledgeStore
from archagent.schemas import ArchAgentState, TerminalStatus, UIParameters


def determine_terminal_status(state: ArchAgentState) -> TerminalStatus:
    """Determine explicit workflow terminal status without silent success on failure."""
    compliance = state.get("compliance")
    if compliance is not None:
        if compliance.setback_evaluation is not None and not compliance.setback_evaluation.is_feasible:
            return "INFEASIBLE"
        if compliance.buildable is None:
            return "INFEASIBLE"

    best_result = state.get("best_critic_result") or state.get("critic_result")
    if best_result is None:
        return "UNVERIFIED"
    if best_result.hard_errors > 0 or not best_result.passed:
        return "FAILED"
    return "PASSED"


def _hard_error_signature(issues) -> tuple[tuple[str, tuple[str, ...]], ...]:
    """Stable signature of hard validation errors for duplicate-loop detection."""
    if not issues:
        return ()
    return tuple(
        sorted(
            (str(i.code), tuple(sorted(str(rid) for rid in i.room_ids)))
            for i in issues
            if i.severity == "error"
        )
    )


def _is_duplicate_error_loop(state: ArchAgentState) -> bool:
    """Return True when the last two critic attempts produced the exact same hard error signature."""
    history = state.get("critic_history") or []
    if len(history) < 2:
        return False
    prev_sig = _hard_error_signature(history[-2].issues)
    curr_sig = _hard_error_signature(history[-1].issues)
    return bool(curr_sig) and curr_sig == prev_sig


def _finalize_status(state: ArchAgentState) -> dict:
    terminal_status = determine_terminal_status(state)
    logs = list(state.get("agent_logs") or [])
    iteration = int(state.get("iteration") or 0)
    max_iter = int(state.get("max_iterations") or 4)
    best_result = state.get("best_critic_result") or state.get("critic_result")
    if terminal_status == "FAILED" and best_result is not None and _is_duplicate_error_loop(state):
        logs.append(
            f"Workflow terminal status: FAILED (stopped early at attempt {iteration}: "
            "identical hard error signature repeated across consecutive attempts)."
        )
    elif terminal_status == "FAILED" and best_result is not None and iteration >= max_iter:
        logs.append(
            f"Workflow terminal status: FAILED (hit max_iterations={max_iter} with "
            f"{best_result.hard_errors} hard error(s), passed={best_result.passed})."
        )
    else:
        logs.append(f"Workflow terminal status: {terminal_status}.")
    return {
        "terminal_status": terminal_status,
        "agent_logs": logs,
    }


def _route_after_compliance(state: ArchAgentState) -> Literal["layout_generator", "finalize_status"]:
    compliance = state.get("compliance")
    if compliance is not None:
        if compliance.setback_evaluation is not None and not compliance.setback_evaluation.is_feasible:
            return "finalize_status"
        if compliance.buildable is None:
            return "finalize_status"
    return "layout_generator"


def _route_after_critic(state: ArchAgentState) -> Literal["layout_generator", "finalize_status"]:
    critic = state.get("critic_result")
    iteration = int(state.get("iteration") or 0)
    max_iter = int(state.get("max_iterations") or 4)
    if critic and critic.passed and critic.hard_errors == 0:
        return "finalize_status"
    if iteration >= max_iter:
        return "finalize_status"
    if _is_duplicate_error_loop(state):
        return "finalize_status"
    return "layout_generator"


def build_archagent_graph(
    llm_override=None,
    store_override: LocalKnowledgeStore | None = None,
):
    """Compile the stateful 4-agent cyclic LangGraph workflow."""
    graph = StateGraph(ArchAgentState)

    graph.add_node(
        "requirement_analyst",
        lambda state: run_requirement_analyst(state, llm_override=llm_override),
    )
    graph.add_node(
        "compliance_cost",
        lambda state: run_compliance_cost(
            state,
            store_override=store_override,
            llm_override=llm_override,
        ),
    )
    graph.add_node(
        "layout_generator",
        lambda state: run_layout_generator(state, llm_override=llm_override),
    )
    graph.add_node("spatial_critic", run_spatial_critic)
    graph.add_node("finalize_status", _finalize_status)

    graph.add_edge(START, "requirement_analyst")
    graph.add_edge("requirement_analyst", "compliance_cost")
    graph.add_conditional_edges(
        "compliance_cost",
        _route_after_compliance,
        {
            "layout_generator": "layout_generator",
            "finalize_status": "finalize_status",
        },
    )
    graph.add_edge("layout_generator", "spatial_critic")
    graph.add_conditional_edges(
        "spatial_critic",
        _route_after_critic,
        {
            "layout_generator": "layout_generator",
            "finalize_status": "finalize_status",
        },
    )
    graph.add_edge("finalize_status", END)
    return graph.compile()


def run_workflow(
    raw_prompt: str,
    ui_params: UIParameters,
    progress_callback: Callable[[str, ArchAgentState], None] | None = None,
    llm_override=None,
    store_override: LocalKnowledgeStore | None = None,
) -> ArchAgentState:
    """Execute the full ArchAgent workflow with optional per-node progress callback."""
    compiled = build_archagent_graph(llm_override=llm_override, store_override=store_override)
    initial: ArchAgentState = {
        "raw_prompt": raw_prompt,
        "ui_params": ui_params,
        "iteration": 0,
        "max_iterations": ui_params.max_iterations,
        "best_critic_score": -1.0,
        "critic_history": [],
        "errors": [],
        "agent_logs": [],
        "terminal_status": None,
        "fallback_info": [],
    }

    if progress_callback is None:
        return compiled.invoke(initial)

    merged: ArchAgentState = dict(initial)  # type: ignore[assignment]
    for update in compiled.stream(initial, stream_mode="updates"):
        for node_name, node_delta in update.items():
            merged.update(node_delta)
            progress_callback(node_name, merged)
    return merged
