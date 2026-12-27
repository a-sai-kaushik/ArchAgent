"""Agent 2: Compliance & Cost Estimator — local ChromaDB RAG + deterministic rules engine."""

from __future__ import annotations

from langchain_core.messages import HumanMessage, SystemMessage

from archagent.llm import create_chat_llm
from archagent.rag.rules_engine import evaluate_compliance_baseline
from archagent.rag.store import LocalKnowledgeStore
from archagent.schemas import ArchAgentState, ComplianceCitation, ComplianceReport
from archagent.standards import check_ceiling_height_standard, select_zoning_template_key

_SYSTEM_PROMPT = """You are Agent 2 (Compliance & Cost Estimator) for Indian residential architecture.
Summarize the local building-code setback rules, orientation guidance, and INR cost range concisely in 3-4 sentences.
Do NOT invent numbers — rely strictly on the verified calculations and excerpts provided."""


def run_compliance_cost(
    state: ArchAgentState,
    store_override: LocalKnowledgeStore | None = None,
    llm_override=None,
) -> dict:
    """LangGraph node for Agent 2: Compliance & Cost Estimation."""
    brief = state.get("brief")
    if brief is None:
        raise ValueError("Agent 2 requires `brief` from Agent 1.")

    ui = state.get("ui_params")
    errors = list(state.get("errors") or [])
    logs = list(state.get("agent_logs") or [])

    baseline = evaluate_compliance_baseline(brief)
    if ui is not None:
        ceil_warn = check_ceiling_height_standard(ui.ceiling_height_ft)
        if ceil_warn:
            baseline["compliance_flags"].append(ceil_warn)
    if brief.intent is not None:
        for note in brief.intent.assumptions:
            if "not according to standards" in note or "exceeds standard service room norms" in note:
                baseline["compliance_flags"].append(note)

    store = store_override or LocalKnowledgeStore()
    target_template = select_zoning_template_key(baseline["plot_area_sqft"])

    citations: list[ComplianceCitation] = []
    rag_queries = [
        ("building_byelaws", f"setbacks minimum room dimensions plot area {baseline['plot_area_sqft']:.0f} sqft"),
        ("vastu_orientation", f"{brief.facing}-facing entrance kitchen master bedroom orientation"),
        ("cost_sheets", f"{brief.finish_tier} construction rate INR per sqft residential breakdown"),
        ("zoning_templates", f"{target_template} plot area {baseline['plot_area_sqft']:.0f} sqft {brief.bedrooms_count}BHK"),
    ]

    zoning_template_name = target_template
    zoning_template_excerpt = ""

    for category, query in rag_queries:
        try:
            docs = store.query(category, query, k=4 if category == "zoning_templates" else 2)
            if category == "zoning_templates" and docs:
                # Deterministic tier match guarantees large plots pick Large Villa Garden-Buffer, not Compact Spine.
                matched = next(
                    (
                        d
                        for d in docs
                        if target_template.lower() in str(d.metadata.get("section", "")).lower()
                        or target_template.lower() in d.page_content.lower()
                    ),
                    docs[0],
                )
                zoning_template_name = str(matched.metadata.get("section", "")) or target_template
                zoning_template_excerpt = matched.page_content[:500].strip()
                docs = [matched]
            for d in docs:
                section = str(d.metadata.get("section", ""))
                citations.append(
                    ComplianceCitation(
                        category=category,
                        source_file=str(d.metadata.get("source_file", category)),
                        section=section,
                        excerpt=d.page_content[:260].strip().replace("\n", " "),
                        source_kind=str(d.metadata.get("source_kind", "indicative")),
                    )
                )
        except Exception as exc:
            errors.append(f"Agent 2 RAG query warning ({category}): {str(exc)[:140]}")

    summary_text = (
        f"Buildable footprint is {baseline['buildable'].width:.1f} x {baseline['buildable'].height:.1f} ft "
        f"({baseline['buildable_area_sqft']:.0f} sq.ft, {baseline['ground_coverage_pct']:.1f}% ground coverage). "
        f"Indicative {brief.finish_tier} turnkey cost is INR {baseline['cost'].total_low_inr:,.0f} – "
        f"{baseline['cost'].total_high_inr:,.0f} (avg INR {baseline['cost'].midpoint_inr:,.0f})."
    )

    try:
        llm = llm_override or create_chat_llm(model_override=ui.llm_model if ui else None)
        excerpt_block = "\n".join(
            f"- [{c.source_file} / {c.section}]: {c.excerpt[:180]}" for c in citations[:4]
        )
        msg = llm.invoke(
            [
                SystemMessage(content=_SYSTEM_PROMPT),
                HumanMessage(
                    content=(
                        f"Brief: {brief.summary}\n"
                        f"Verified math: Plot {baseline['plot_area_sqft']:.0f} sq.ft, "
                        f"Setbacks F={baseline['setbacks'].front_ft}ft R={baseline['setbacks'].rear_ft}ft "
                        f"L={baseline['setbacks'].left_ft}ft R={baseline['setbacks'].right_ft}ft, "
                        f"Buildable {baseline['buildable'].width:.1f}x{baseline['buildable'].height:.1f} ft "
                        f"({baseline['buildable_area_sqft']:.0f} sq.ft, {baseline['ground_coverage_pct']:.1f}% coverage), "
                        f"Cost {brief.finish_tier}: INR {baseline['cost'].total_low_inr:,.0f} to {baseline['cost'].total_high_inr:,.0f}.\n"
                        f"Flags: {baseline['compliance_flags']}\n"
                        f"KB excerpts:\n{excerpt_block}"
                    )
                ),
            ]
        )
        content = getattr(msg, "content", "")
        if isinstance(content, str) and len(content.strip()) > 25:
            summary_text = content.strip()
    except Exception as exc:
        errors.append(f"Agent 2 summary fallback used: {str(exc)[:140]}")

    report = ComplianceReport(
        setbacks=baseline["setbacks"],
        buildable=baseline["buildable"],
        plot_area_sqft=baseline["plot_area_sqft"],
        buildable_area_sqft=baseline["buildable_area_sqft"],
        ground_coverage_pct=baseline["ground_coverage_pct"],
        estimated_far=baseline["estimated_far"],
        requested_program_area_sqft=baseline["requested_program_area_sqft"],
        area_scale_factor=baseline["area_scale_factor"],
        cost=baseline["cost"],
        compliance_flags=baseline["compliance_flags"],
        orientation_tips=baseline["orientation_tips"],
        citations=citations,
        zoning_template_name=zoning_template_name,
        zoning_template_excerpt=zoning_template_excerpt,
        summary=summary_text,
    )

    logs.append(
        f"Agent 2 (Compliance & Cost): Buildable {report.buildable.width:.1f}x{report.buildable.height:.1f} ft "
        f"({report.buildable_area_sqft:.0f} sq.ft), {len(report.citations)} KB citation(s), "
        f"Est. INR {report.cost.total_low_inr:,.0f}–{report.cost.total_high_inr:,.0f}."
    )
    return {
        "compliance": report,
        "errors": errors,
        "agent_logs": logs,
    }
