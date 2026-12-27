"""Deterministic end-to-end LangGraph workflow test without requiring live Ollama."""

from __future__ import annotations

from types import SimpleNamespace

from archagent.graph import run_workflow
from archagent.schemas import UIParameters


class _DummyStructured:
    def invoke(self, _messages):
        return None  # Trigger deterministic fallback cleanly


class _DummyLLM:
    def with_structured_output(self, _schema):
        return _DummyStructured()

    def invoke(self, _messages):
        return SimpleNamespace(content="Offline deterministic summary verified.")


class _DummyStore:
    def query(self, _category, _query_text, k=2):
        return []


def test_langgraph_workflow_mocked_end_to_end():
    ui = UIParameters(
        plot_width_ft=30.0,
        plot_length_ft=40.0,
        facing="N",
        floors=1,
        finish_tier="standard",
        max_iterations=3,
    )
    events: list[str] = []
    state = run_workflow(
        "2BHK north-facing house with open kitchen, courtyard, and pooja room",
        ui,
        progress_callback=lambda node, _st: events.append(node),
        llm_override=_DummyLLM(),
        store_override=_DummyStore(),
    )
    assert "requirement_analyst" in events
    assert "compliance_cost" in events
    assert "layout_generator" in events
    assert "spatial_critic" in events
    assert state["brief"] is not None
    assert state["compliance"] is not None
    assert state["best_layout"] is not None
    assert state["best_critic_result"] is not None
    assert len(state["critic_history"]) >= 1
    assert state["best_critic_score"] >= 0.0


def test_deterministic_repair_handles_attached_room_aspect_ratio():
    from archagent.agents.layout_generator import _apply_deterministic_repairs, _baseline_zoning
    from archagent.agents.requirement_analyst import build_default_rooms
    from archagent.schemas import ArchitecturalBrief, CriticIssue, CriticResult

    rooms, adjs = build_default_rooms(3, ["courtyard", "pooja", "utility", "parking"])
    brief = ArchitecturalBrief(
        plot_width_ft=30.0,
        plot_length_ft=40.0,
        facing="N",
        bedrooms_count=3,
        rooms=rooms,
        adjacencies=adjs,
    )
    zoning = _baseline_zoning(brief)
    critic = CriticResult(
        passed=False,
        score=60.0,
        hard_errors=0,
        warnings=1,
        issues=[
            CriticIssue(
                severity="warning",
                code="ASPECT_RATIO",
                room_ids=["master_toilet"],
                message="Attached toilet elongated.",
            )
        ],
    )
    repaired = _apply_deterministic_repairs(zoning, brief, critic)
    assert len(repaired.assignments) == len(rooms)
