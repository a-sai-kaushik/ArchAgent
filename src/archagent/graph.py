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
from archagent.schemas import ArchAgentState, UIParameters


def _route_after_critic(state: ArchAgentState) -> Literal["layout_generator", "done"]:
    critic = state.get("critic_result")
    iteration = int(state.get("iteration") or 0)
    max_iter = int(state.get("max_iterations") or 4)
    if critic and critic.passed:
        return "done"
    if iteration >= max_iter:
        return "done"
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

    graph.add_edge(START, "requirement_analyst")
    graph.add_edge("requirement_analyst", "compliance_cost")
    graph.add_edge("compliance_cost", "layout_generator")
    graph.add_edge("layout_generator", "spatial_critic")
    graph.add_conditional_edges(
        "spatial_critic",
        _route_after_critic,
        {
            "layout_generator": "layout_generator",
            "done": END,
        },
    )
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
    }

    if progress_callback is None:
        return compiled.invoke(initial)

    merged: ArchAgentState = dict(initial)  # type: ignore[assignment]
    for update in compiled.stream(initial, stream_mode="updates"):
        for node_name, node_delta in update.items():
            merged.update(node_delta)
            progress_callback(node_name, merged)
    return merged
