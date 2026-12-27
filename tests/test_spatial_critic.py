"""Tests for Spatial Critic lexicographic ranking, atomic best-pair updates, and terminal_status."""

from __future__ import annotations

from unittest.mock import patch

from archagent.agents.spatial_critic import critic_rank_key, run_spatial_critic
from archagent.graph import determine_terminal_status, run_workflow
from archagent.rag.rules_engine import compute_buildable_bounds, compute_setbacks
from archagent.schemas import (
    ArchAgentState,
    BuildableBounds,
    ComplianceReport,
    CostBreakdown,
    CriticIssue,
    CriticResult,
    FloorPlanLayout,
    SetbackEvaluation,
    Setbacks,
    UIParameters,
)


def _dummy_layout(note: str) -> FloorPlanLayout:
    sb = compute_setbacks(30.0, 40.0)
    bb = compute_buildable_bounds(30.0, 40.0, sb)
    return FloorPlanLayout(
        plot_width_ft=30.0,
        plot_length_ft=40.0,
        facing="N",
        setbacks=sb,
        buildable=bb,
        notes=[note],
    )


def test_critic_rank_key_orders_passed_over_failed_high_score():
    passed_low = CriticResult(passed=True, score=72.0, hard_errors=0, warnings=2)
    failed_high = CriticResult(passed=False, score=95.0, hard_errors=1, warnings=0)
    failed_zero_err = CriticResult(passed=False, score=99.0, hard_errors=0, warnings=3)
    failed_two_err = CriticResult(passed=False, score=99.0, hard_errors=2, warnings=0)

    assert critic_rank_key(passed_low) > critic_rank_key(failed_high)
    assert critic_rank_key(passed_low) > critic_rank_key(failed_zero_err)
    assert critic_rank_key(failed_zero_err) > critic_rank_key(failed_high)
    assert critic_rank_key(failed_high) > critic_rank_key(failed_two_err)


def test_spatial_critic_keeps_matched_pair_atomically():
    layout_a = _dummy_layout("layout_a")
    layout_b = _dummy_layout("layout_b")
    layout_c = _dummy_layout("layout_c")

    passed_low = CriticResult(passed=True, score=74.0, hard_errors=0, warnings=2, summary="A passed")
    failed_high = CriticResult(passed=False, score=96.0, hard_errors=1, warnings=0, summary="B failed")
    passed_higher = CriticResult(passed=True, score=81.0, hard_errors=0, warnings=1, summary="C passed")

    state: ArchAgentState = {
        "layout": layout_a,
        "iteration": 1,
        "critic_history": [],
        "agent_logs": [],
        "best_critic_score": -1.0,
    }

    with patch("archagent.agents.spatial_critic.validate_layout", return_value=passed_low):
        upd1 = run_spatial_critic(state)
    state.update(upd1)
    assert state["best_layout"].notes == ["layout_a"]
    assert state["best_critic_result"] == passed_low
    assert state["best_critic_score"] == 74.0

    # Higher raw score with hard error MUST NOT replace passed lower-score pair.
    state["layout"] = layout_b
    state["iteration"] = 2
    with patch("archagent.agents.spatial_critic.validate_layout", return_value=failed_high):
        upd2 = run_spatial_critic(state)
    state.update(upd2)
    assert state["best_layout"].notes == ["layout_a"]
    assert state["best_critic_result"] == passed_low
    assert state["best_critic_score"] == 74.0

    # Passed layout with higher score atomically replaces ALL three fields.
    state["layout"] = layout_c
    state["iteration"] = 3
    with patch("archagent.agents.spatial_critic.validate_layout", return_value=passed_higher):
        upd3 = run_spatial_critic(state)
    state.update(upd3)
    assert state["best_layout"].notes == ["layout_c"]
    assert state["best_critic_result"] == passed_higher
    assert state["best_critic_score"] == 81.0


def test_determine_terminal_status_variants():
    assert determine_terminal_status({}) == "UNVERIFIED"

    ok_res = CriticResult(passed=True, score=85.0, hard_errors=0)
    assert determine_terminal_status({"best_critic_result": ok_res}) == "PASSED"

    fail_res = CriticResult(passed=False, score=90.0, hard_errors=2)
    assert determine_terminal_status({"best_critic_result": fail_res}) == "FAILED"

    sb = Setbacks(front_ft=20.0, rear_ft=20.0, left_ft=15.0, right_ft=15.0)
    comp = ComplianceReport(
        setbacks=sb,
        buildable=BuildableBounds(x=0.0, y=0.0, width=1.0, height=1.0),
        plot_area_sqft=100.0,
        buildable_area_sqft=0.0,
        ground_coverage_pct=0.0,
        estimated_far=0.0,
        requested_program_area_sqft=100.0,
        cost=CostBreakdown(finish_tier="standard", built_up_area_sqft=0.0),
        setback_evaluation=SetbackEvaluation(
            setbacks=sb,
            source_mode="user_supplied",
            provenance="user_supplied",
            status="FAIL",
            is_feasible=False,
            infeasible_reason="Setbacks consume plot.",
        ),
    )
    assert determine_terminal_status({"compliance": comp, "best_critic_result": ok_res}) == "INFEASIBLE"


def test_graph_sets_terminal_failed_at_max_iterations():
    always_fail = CriticResult(passed=False, score=88.0, hard_errors=1, warnings=0, summary="hard error")

    class _DummyStructured:
        def invoke(self, _messages):
            return None

    class _DummyLLM:
        def with_structured_output(self, _schema):
            return _DummyStructured()

        def invoke(self, _messages):
            return type("Msg", (), {"content": "Offline summary."})()

    class _DummyStore:
        def query(self, _category, _query_text, k=2):
            return []

    ui = UIParameters(plot_width_ft=30.0, plot_length_ft=40.0, facing="N", max_iterations=2)
    with patch("archagent.agents.spatial_critic.validate_layout", return_value=always_fail):
        final_state = run_workflow(
            "2BHK north-facing house",
            ui,
            llm_override=_DummyLLM(),
            store_override=_DummyStore(),
        )
    assert final_state["iteration"] == 2
    assert final_state["terminal_status"] == "FAILED"
    assert final_state["best_critic_result"].hard_errors == 1
    assert any("FAILED" in line for line in final_state["agent_logs"])


def test_graph_routes_infeasible_plot_straight_to_finalize():
    class _DummyStructured:
        def invoke(self, _messages):
            return None

    class _DummyLLM:
        def with_structured_output(self, _schema):
            return _DummyStructured()

        def invoke(self, _messages):
            return type("Msg", (), {"content": "Offline summary."})()

    class _DummyStore:
        def query(self, _category, _query_text, k=2):
            return []

    ui = UIParameters(
        plot_width_ft=30.0,
        plot_length_ft=40.0,
        facing="N",
        max_iterations=2,
        user_setbacks=Setbacks(front_ft=25.0, rear_ft=20.0, left_ft=15.0, right_ft=16.0),
    )
    events: list[str] = []
    final_state = run_workflow(
        "2BHK north-facing house",
        ui,
        progress_callback=lambda node, _st: events.append(node),
        llm_override=_DummyLLM(),
        store_override=_DummyStore(),
    )
    assert final_state["terminal_status"] == "INFEASIBLE"
    assert final_state["compliance"] is not None
    assert final_state["compliance"].buildable is None
    assert final_state["compliance"].setback_evaluation is not None
    assert final_state["compliance"].setback_evaluation.is_feasible is False
    assert "layout_generator" not in events
    assert "spatial_critic" not in events
    assert "finalize_status" in events


def test_graph_stops_early_on_duplicate_hard_error_loop():
    repeated_fail = CriticResult(
        passed=False,
        score=50.0,
        hard_errors=1,
        warnings=0,
        issues=[
            CriticIssue(
                code="UNREACHABLE_ROOM",
                severity="error",
                room_ids=["bedroom_2"],
                message="Bedroom 2 unreachable",
            )
        ],
    )

    class _DummyStructured:
        def invoke(self, _messages):
            return None

    class _DummyLLM:
        def with_structured_output(self, _schema):
            return _DummyStructured()

        def invoke(self, _messages):
            return type("Msg", (), {"content": "Offline summary."})()

    class _DummyStore:
        def query(self, _category, _query_text, k=2):
            return []

    ui = UIParameters(plot_width_ft=30.0, plot_length_ft=40.0, facing="N", max_iterations=5)
    with patch("archagent.agents.spatial_critic.validate_layout", return_value=repeated_fail):
        final_state = run_workflow(
            "2BHK north-facing house",
            ui,
            llm_override=_DummyLLM(),
            store_override=_DummyStore(),
        )
    assert final_state["iteration"] == 2
    assert final_state["terminal_status"] == "FAILED"
    assert any("identical hard error signature" in line for line in final_state["agent_logs"])
