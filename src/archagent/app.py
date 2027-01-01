"""ArchAgent — 100% offline multi-agent architectural floor plan studio (Streamlit 1.69)."""

from __future__ import annotations

import base64
import html
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

import ollama  # noqa: E402
import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

from archagent.agents.intent_parser import detect_clarification_questions, parse_spatial_intent  # noqa: E402
from archagent.config import get_settings  # noqa: E402
from archagent.export_bundle import export_run_bundle  # noqa: E402
from archagent.graph import determine_terminal_status, run_workflow  # noqa: E402
from archagent.rag.rules_engine import compute_buildable_bounds, compute_setbacks  # noqa: E402
from archagent.rag.store import LocalKnowledgeStore  # noqa: E402
from archagent.schemas import Direction, FinishTier, Setbacks, SolverEngine, UIParameters  # noqa: E402
from archagent.standards import check_ceiling_height_standard  # noqa: E402
from archagent.viz.dxf_exporter import render_blueprint_dxf  # noqa: E402
from archagent.viz.model_3d import ASSETS_DIR, render_threejs_html  # noqa: E402
from archagent.viz.pdf_exporter import render_blueprint_pdf  # noqa: E402
from archagent.viz.png_exporter import render_blueprint_png  # noqa: E402
from archagent.viz.svg_renderer import render_blueprint_svg  # noqa: E402

st.set_page_config(
    page_title="ArchAgent — Offline floor plan studio",
    page_icon=":material/home_work:",
    layout="wide",
    initial_sidebar_state="expanded",
)

PRESETS = [
    {
        "label": "1. 2BHK 30×40 N (Pooja + Open Kitchen)",
        "prompt": "2BHK single-floor north-facing house on a 30x40 plot with open kitchen and pooja room",
        "w": 30.0,
        "l": 40.0,
        "facing": "N",
        "tier": "standard",
        "floors": 1,
        "ceiling_ht": 10.0,
        "cap_scale": True,
        "sb": (4.0, 3.0, 2.5, 2.5),
        "rates": (1850.0, 2350.0),
    },
    {
        "label": "2. 3BHK 40×50 W (Parking + Utility)",
        "prompt": "3BHK single-floor west-facing house on a 40x50 plot with car parking, open kitchen, and utility area",
        "w": 40.0,
        "l": 50.0,
        "facing": "W",
        "tier": "standard",
        "floors": 1,
        "ceiling_ht": 10.5,
        "cap_scale": True,
        "sb": (5.0, 3.0, 3.0, 3.0),
        "rates": (1850.0, 2350.0),
    },
    {
        "label": "3. Strict Lock 50×60 E (Garden Buffer)",
        "prompt": "only living, kitchen, 2 bedrooms, and 1 common bathroom on a 50x60 east-facing plot",
        "w": 50.0,
        "l": 60.0,
        "facing": "E",
        "tier": "luxury",
        "floors": 1,
        "ceiling_ht": 10.0,
        "cap_scale": True,
        "sb": (6.0, 4.0, 4.0, 4.0),
        "rates": (2400.0, 3200.0),
    },
    {
        "label": "4. 2BHK 35×45 N (Open Terrace)",
        "prompt": "2BHK single-floor north-facing house on a 35x45 plot with open terrace and pooja room",
        "w": 35.0,
        "l": 45.0,
        "facing": "N",
        "tier": "standard",
        "floors": 1,
        "ceiling_ht": 10.0,
        "cap_scale": True,
        "sb": (5.0, 3.0, 3.0, 3.0),
        "rates": (1850.0, 2350.0),
    },
    {
        "label": "5. G+2 Triplex 40×50 E (2F Terrace)",
        "prompt": (
            "for ground floor build a living area, kitchen, dining, and common bathroom\n"
            "in first floor build 2 bedrooms with one bedroom having attached bathroom\n"
            "in second floor build 1 bedroom and an open terrace"
        ),
        "w": 40.0,
        "l": 50.0,
        "facing": "E",
        "tier": "standard",
        "floors": 3,
        "ceiling_ht": 10.5,
        "cap_scale": False,
        "sb": (6.0, 4.0, 3.0, 3.0),
        "rates": (2000.0, 2600.0),
    },
    {
        "label": "6. G+1 Duplex 30×40 N (3BHK)",
        "prompt": "3BHK duplex house on a 30x40 north-facing plot",
        "w": 30.0,
        "l": 40.0,
        "facing": "N",
        "tier": "standard",
        "floors": 2,
        "ceiling_ht": 10.0,
        "cap_scale": True,
        "sb": (4.0, 3.0, 2.5, 2.5),
        "rates": (1900.0, 2450.0),
    },
]


@st.cache_resource
def get_knowledge_store() -> LocalKnowledgeStore:
    """Cache ChromaDB wrapper once per server process so widget edits never re-open disk DB."""
    return LocalKnowledgeStore(get_settings())


@st.cache_data(ttl=120)
def get_cached_kb_counts() -> dict[str, int]:
    """Cache KB collection counts so sidebar renders instantaneously."""
    return get_knowledge_store().collection_counts()


@st.cache_data(ttl=30)
def check_local_ollama(base_url: str) -> tuple[bool, list[str], str]:
    try:
        client = ollama.Client(host=base_url)
        listed = client.list()
        models = [m.model for m in listed.models]
        return True, models, ""
    except Exception as exc:
        return False, [], str(exc)


def _apply_preset(preset: dict) -> None:
    st.session_state["prompt_text"] = preset["prompt"]
    st.session_state["plot_w"] = preset["w"]
    st.session_state["plot_l"] = preset["l"]
    st.session_state["facing"] = preset["facing"]
    st.session_state["tier"] = preset["tier"]
    st.session_state["budget_lakhs"] = 0.0
    st.session_state["ceiling_ht"] = preset["ceiling_ht"]
    st.session_state["max_iter"] = 4
    st.session_state["strict_room_lock"] = True
    st.session_state["cap_human_scale"] = preset["cap_scale"]
    st.session_state["layout_variant"] = 0
    st.session_state["solver_engine"] = "auto"
    st.session_state["floors_count"] = preset["floors"]
    sb_f, sb_r, sb_l, sb_rt = preset["sb"]
    st.session_state["use_user_setbacks"] = True
    st.session_state["sb_front"] = sb_f
    st.session_state["sb_rear"] = sb_r
    st.session_state["sb_left"] = sb_l
    st.session_state["sb_right"] = sb_rt
    r_lo, r_hi = preset["rates"]
    st.session_state["use_user_rates"] = True
    st.session_state["user_rate_low"] = r_lo
    st.session_state["user_rate_high"] = r_hi
    st.session_state["pending_clarify_prompt"] = None
    st.session_state["pending_area_conflict"] = None


def _is_llm_degraded(state: dict) -> bool:
    fallback_info = state.get("fallback_info") or []
    if any(bool(getattr(item, "is_degraded", False)) for item in fallback_info):
        return True
    errors = state.get("errors") or []
    return any("fallback" in str(e).lower() or "offline" in str(e).lower() or "degraded" in str(e).lower() for e in errors)


def _render_status_badges(state: dict) -> None:
    """Display unmistakable, honest status badges for geometry, compliance, LLM, and cost."""
    critic = state.get("best_critic_result") or state.get("critic_result")
    comp = state.get("compliance")
    term = str(state.get("terminal_status") or determine_terminal_status(state))
    badges: list[str] = []

    if term == "INFEASIBLE":
        badges.append(":red-badge[:material/block: INFEASIBLE]")
    elif term == "FAILED" or (critic is not None and (not critic.passed or critic.hard_errors > 0)):
        badges.append(":red-badge[:material/error: FAILED]")
    elif term == "PASSED" and critic is not None and critic.passed and critic.hard_errors == 0:
        badges.append(":green-badge[:material/verified: VALIDATED (geometry only)]")
    else:
        badges.append(":gray-badge[:material/help: UNVERIFIED]")

    sb_eval = getattr(comp, "setback_evaluation", None) if comp is not None else None
    comp_status = str(getattr(comp, "compliance_status", "UNVERIFIED") or "UNVERIFIED") if comp is not None else "UNVERIFIED"
    if sb_eval is None or getattr(sb_eval, "source_mode", "") == "conceptual_default":
        badges.append(":orange-badge[:material/science: CONCEPTUAL (ASSUMPTIONS)]")
    elif getattr(sb_eval, "source_mode", "") == "missing":
        badges.append(":gray-badge[:material/help: UNVERIFIED]")
    elif getattr(sb_eval, "source_mode", "") == "user_supplied":
        badges.append(":blue-badge[:material/edit: USER_SUPPLIED SETBACKS]")

    if comp_status == "HUMAN_REVIEW_REQUIRED":
        badges.append(":orange-badge[:material/person_check: HUMAN_REVIEW_REQUIRED]")
    elif comp_status == "UNVERIFIED":
        badges.append(":gray-badge[:material/policy: UNVERIFIED]")
    elif comp_status == "FAIL":
        badges.append(":red-badge[:material/gpp_bad: COMPLIANCE FAIL]")

    if _is_llm_degraded(state):
        badges.append(":orange-badge[:material/warning: LLM FALLBACK / DEGRADED]")

    cost = getattr(comp, "cost", None) if comp is not None else None
    cost_status = str(getattr(cost, "status", "INSUFFICIENT_COST_DATA") or "INSUFFICIENT_COST_DATA")
    if cost_status == "USER_SUPPLIED":
        badges.append(":blue-badge[:material/edit: USER_SUPPLIED COST]")
    elif cost_status == "INSUFFICIENT_COST_DATA":
        badges.append(":red-badge[:material/money_off: INSUFFICIENT_COST_DATA]")
    elif cost_status == "VERIFIED":
        badges.append(":green-badge[:material/payments: VERIFIED COST SOURCE]")

    st.markdown(" ".join(badges))
    st.caption(
        "Conceptual spatial planning aid only — requires licensed architect/engineer review and "
        "local statutory verification before any permit submission or construction."
    )


settings = get_settings()
store = get_knowledge_store()
if not isinstance(store, LocalKnowledgeStore):
    # Streamlit hot-reloaded rag/store.py while @st.cache_resource kept an older instance
    get_knowledge_store.clear()
    store = get_knowledge_store()

# Session defaults initialized once in one place
st.session_state.setdefault("prompt_text", PRESETS[0]["prompt"])
st.session_state.setdefault("plot_w", 30.0)
st.session_state.setdefault("plot_l", 40.0)
st.session_state.setdefault("facing", "N")
st.session_state.setdefault("tier", "standard")
st.session_state.setdefault("budget_lakhs", 0.0)
st.session_state.setdefault("ceiling_ht", 10.0)
st.session_state.setdefault("max_iter", 4)
st.session_state.setdefault("strict_room_lock", True)
st.session_state.setdefault("cap_human_scale", True)
st.session_state.setdefault("layout_variant", 0)
st.session_state.setdefault("solver_engine", "auto")
st.session_state.setdefault("floors_count", 1)
st.session_state.setdefault("use_user_setbacks", False)
st.session_state.setdefault("sb_front", 5.0)
st.session_state.setdefault("sb_rear", 3.0)
st.session_state.setdefault("sb_left", 2.5)
st.session_state.setdefault("sb_right", 2.5)
st.session_state.setdefault("jurisdiction_label", "")
st.session_state.setdefault("use_user_rates", False)
st.session_state.setdefault("user_rate_low", 1850.0)
st.session_state.setdefault("user_rate_high", 2350.0)

st.title("ArchAgent — Offline floor plan studio")
st.caption(
    "100% local & offline (Ollama + LangGraph + ChromaDB + OR-Tools CP-SAT / Spine-BSP + SVG/PNG/DXF/PDF + Three.js 3D)  •  "
    "Indian residential conceptual norms (Single-floor, G+1 Duplex & G+2 Triplex)"
)

with st.sidebar:
    st.header("Offline environment")
    ollama_ok, installed_models, ollama_err = check_local_ollama(settings.ollama_base_url)
    kb_counts = get_cached_kb_counts()
    kb_total = sum(kb_counts.values())
    three_ok = (ASSETS_DIR / "three.min.js").exists() and (ASSETS_DIR / "OrbitControls.js").exists()

    if ollama_ok:
        st.success(f"Ollama online ({settings.ollama_base_url})", icon=":material/check_circle:")
    else:
        st.error(f"Ollama offline: {ollama_err[:80]}", icon=":material/error:")

    col_s1, col_s2 = st.columns(2)
    col_s1.metric("KB chunks", kb_total)
    col_s2.metric("Three.js", "Bundled" if three_ok else "Missing")

    st.divider()
    st.header("Plot & architect rules")
    st.caption("Adjusting these updates smoothly in the browser — click Generate to rebuild.")

    # on_change="ignore" eliminates UI freezing, ChromaDB reloads & WebGL teardowns while typing/adjusting!
    plot_w = st.number_input(
        "Plot width (ft)",
        min_value=15.0,
        max_value=120.0,
        step=1.0,
        key="plot_w",
        on_change="ignore",
    )
    plot_l = st.number_input(
        "Plot length (ft)",
        min_value=20.0,
        max_value=150.0,
        step=1.0,
        key="plot_l",
        on_change="ignore",
    )
    facing: Direction = st.selectbox(  # type: ignore[assignment]
        "Facing direction",
        options=["N", "E", "W", "S", "NE", "NW", "SE", "SW"],
        key="facing",
        on_change="ignore",
    )
    tier: FinishTier = st.selectbox(  # type: ignore[assignment]
        "Finish tier (INR/sq.ft)",
        options=["basic", "standard", "luxury"],
        key="tier",
        on_change="ignore",
    )
    budget_lakhs = st.number_input(
        "Target budget (INR lakhs, 0 = none)",
        min_value=0.0,
        max_value=500.0,
        step=1.0,
        key="budget_lakhs",
        on_change="ignore",
    )
    ceiling_ht = st.slider(
        "Ceiling height (ft)",
        min_value=8.0,
        max_value=14.0,
        step=0.5,
        key="ceiling_ht",
        on_change="ignore",
        help="Indicative engineering reference range is 9.0–12.0 ft (verify against local bye-laws).",
    )
    ceil_std_warn = check_ceiling_height_standard(float(ceiling_ht))
    if ceil_std_warn:
        st.warning(ceil_std_warn, icon=":material/warning:")
    max_iter = st.slider(
        "Max critic retries",
        min_value=1,
        max_value=6,
        key="max_iter",
        on_change="ignore",
    )
    strict_lock = st.toggle(
        "Strict room lock (no unrequested rooms)",
        key="strict_room_lock",
        on_change="ignore",
        help="Blocks optional rooms like pooja, study, balcony, foyer, or courtyard unless mentioned in your prompt.",
    )
    cap_scale = st.toggle(
        "Human-scale cap (open garden on large plots)",
        key="cap_human_scale",
        on_change="ignore",
        help="Caps room sizes realistically on big plots and leaves excess buildable area as Open Lawn / Garden.",
    )
    variant_labels = {
        0: "Auto (varies by prompt)",
        1: "Variant 1 — Mirrored wings",
        2: "Variant 2 — Centered garden hub",
        3: "Variant 3 — Lateral day/night wings",
    }
    selected_variant = st.selectbox(
        "Layout topology variant",
        options=[0, 1, 2, 3],
        format_func=lambda v: variant_labels[v],
        key="layout_variant",
        on_change="ignore",
    )

    solver_labels = {
        "auto": "Auto (OR-Tools CP-SAT + Spine-BSP fallback)",
        "ortools": "OR-Tools CP-SAT (exact constraints)",
        "spine_bsp": "Staggered Spine-BSP (classic fast)",
    }
    selected_solver: SolverEngine = st.selectbox(  # type: ignore[assignment]
        "Layout solver engine",
        options=["auto", "ortools", "spine_bsp"],
        format_func=lambda s: solver_labels[s],
        key="solver_engine",
        on_change="ignore",
    )

    chat_models = [m for m in installed_models if "embed" not in m.lower()] or [settings.llm_model]
    default_idx = next((i for i, m in enumerate(chat_models) if m.startswith(settings.llm_model)), 0)
    selected_model = st.selectbox(
        "Local Ollama LLM",
        options=chat_models,
        index=default_idx,
        on_change="ignore",
    )
    floors_count = st.selectbox(
        "Floors (single / duplex / triplex)",
        options=[1, 2, 3],
        format_func=lambda n: "1 (Single Floor)" if n == 1 else ("2 (G+1 Duplex)" if n == 2 else "3 (G+2 Triplex)"),
        key="floors_count",
        on_change="ignore",
    )
    with st.expander("Conceptual setback overrides (ft)", expanded=False):
        st.caption(
            "By default ArchAgent uses conceptual setback assumptions. "
            "Enable below to pass your own local-authority setbacks into Agent 2 and feasibility checks."
        )
        use_user_setbacks = st.toggle(
            "Use custom user-supplied setbacks",
            key="use_user_setbacks",
            on_change="ignore",
        )
        sb_c1, sb_c2 = st.columns(2)
        sb_front = sb_c1.number_input("Front (ft)", min_value=0.0, max_value=40.0, step=0.5, key="sb_front", on_change="ignore")
        sb_rear = sb_c2.number_input("Rear (ft)", min_value=0.0, max_value=40.0, step=0.5, key="sb_rear", on_change="ignore")
        sb_left = sb_c1.number_input("Left (ft)", min_value=0.0, max_value=30.0, step=0.5, key="sb_left", on_change="ignore")
        sb_right = sb_c2.number_input("Right (ft)", min_value=0.0, max_value=30.0, step=0.5, key="sb_right", on_change="ignore")
    with st.expander("Jurisdiction & custom cost rates", expanded=False):
        st.caption(
            "Optional manual metadata filter (no auto-detection) and user-supplied turnkey INR/sq.ft rates."
        )
        jurisdiction_label = st.text_input(
            "Jurisdiction / city filter (optional)",
            key="jurisdiction_label",
            on_change="ignore",
            placeholder="e.g., Karnataka, Bengaluru, India",
        )
        use_user_rates = st.toggle(
            "Override cost with custom INR/sq.ft range",
            key="use_user_rates",
            on_change="ignore",
        )
        rc1, rc2 = st.columns(2)
        user_rate_low = rc1.number_input("Min rate", min_value=0.0, max_value=20000.0, step=50.0, key="user_rate_low", on_change="ignore")
        user_rate_high = rc2.number_input("Max rate", min_value=0.0, max_value=20000.0, step=50.0, key="user_rate_high", on_change="ignore")

st.subheader("Describe your home")
for row_start in range(0, len(PRESETS), 3):
    row_items = PRESETS[row_start : row_start + 3]
    pcols = st.columns(len(row_items))
    for col, preset in zip(pcols, row_items, strict=False):
        col.button(
            preset["label"],
            width="stretch",
            on_click=_apply_preset,
            args=(preset,),
        )

raw_prompt = st.text_area(
    "Plain-language architectural prompt",
    height=90,
    key="prompt_text",
    on_change="ignore",
    placeholder="e.g., only living, kitchen, 2 bedrooms, and 1 bathroom on a 30x40 north-facing plot",
)

gen_clicked = st.button(
    "Generate floor plan",
    type="primary",
    icon=":material/architecture:",
)


def _execute_generation(prompt_to_run: str) -> None:
    budget_inr = float(budget_lakhs) * 100_000.0 if float(budget_lakhs) > 0 else None
    custom_sb = (
        Setbacks(
            front_ft=float(sb_front),
            rear_ft=float(sb_rear),
            left_ft=float(sb_left),
            right_ft=float(sb_right),
        )
        if use_user_setbacks
        else None
    )
    ui_params = UIParameters(
        plot_width_ft=float(plot_w),
        plot_length_ft=float(plot_l),
        facing=facing,
        floors=int(floors_count),
        finish_tier=tier,
        budget_inr=budget_inr,
        ceiling_height_ft=float(ceiling_ht),
        max_iterations=int(max_iter),
        llm_model=selected_model,
        strict_room_lock=bool(strict_lock),
        cap_human_scale=bool(cap_scale),
        layout_variant=int(selected_variant),
        solver_engine=selected_solver,
        user_setbacks=custom_sb,
        jurisdiction=str(jurisdiction_label or "").strip(),
        user_rate_low=float(user_rate_low) if use_user_rates and float(user_rate_high) >= float(user_rate_low) > 0 else None,
        user_rate_high=float(user_rate_high) if use_user_rates and float(user_rate_high) >= float(user_rate_low) > 0 else None,
    )

    status_box = st.status("Running 4-agent LangGraph workflow locally...", expanded=True)
    node_labels = {
        "requirement_analyst": "Agent 1: Intent parser — extracting hard & soft constraints",
        "compliance_cost": "Agent 2: Compliance & cost — querying local ChromaDB + zoning template",
        "layout_generator": "Agent 3: Architect & Spine-BSP solver — staggered non-grid layout",
        "spatial_critic": "Agent 4: Rule engine — door caps, privacy BFS & constraint audit",
    }

    def _on_node(node_name: str, wf_state: dict) -> None:
        label = node_labels.get(node_name, node_name)
        if node_name in {"layout_generator", "spatial_critic"}:
            label = f"[Attempt {wf_state.get('iteration', 1)}] {label}"
        if node_name == "spatial_critic" and wf_state.get("critic_result"):
            cr = wf_state["critic_result"]
            status_box.write(f"{label} → **{cr.score:.0f}/100** ({'PASS' if cr.passed else 'RETRY'})")
        else:
            status_box.write(f"{label} ✓")

    final_state = run_workflow(prompt_to_run, ui_params, progress_callback=_on_node, store_override=store)
    layout = final_state.get("best_layout") or final_state.get("layout")
    critic = final_state.get("best_critic_result") or final_state.get("critic_result")
    compliance = final_state.get("compliance")

    if layout:
        status_box.write("Rendering 2D SVG/PNG/DXF/PDF blueprint & offline Three.js 3D scene...")
        floor_svgs: list[tuple[int, str]] = [
            (f, render_blueprint_svg(layout, compliance=compliance, critic=critic, floor=f))
            for f in range(layout.floors)
        ]
        floor_pngs: list[tuple[int, bytes]] = [
            (f, render_blueprint_png(layout, critic=critic, floor=f))
            for f in range(layout.floors)
        ]
        svg_str = floor_svgs[0][1]
        png_bytes = floor_pngs[0][1]
        dxf_bytes = render_blueprint_dxf(layout)
        pdf_bytes = render_blueprint_pdf(
            layout,
            png_bytes,
            floor_pngs=floor_pngs,
            compliance=compliance,
            critic=critic,
            prompt_summary=prompt_to_run,
        )
        three_html = render_threejs_html(layout, height_px=620)
        layout_json = layout.model_dump_json(indent=2)
        kb_fp = (store.read_manifest() or {}).get("fingerprint", "")
        term_status = str(final_state.get("terminal_status") or determine_terminal_status(final_state))
        fallback_info = final_state.get("fallback_info") or []
        saved_dir = export_run_bundle(
            settings.output_dir,
            raw_prompt=prompt_to_run,
            ui_params=ui_params,
            layout=layout,
            svg_str=svg_str,
            png_bytes=png_bytes,
            three_html=three_html,
            dxf_bytes=dxf_bytes,
            pdf_bytes=pdf_bytes,
            brief=final_state.get("brief"),
            compliance=compliance,
            critic=critic,
            critic_history=final_state.get("critic_history"),
            kb_fingerprint=str(kb_fp),
            terminal_status=term_status,
            compliance_status=getattr(compliance, "compliance_status", None) if compliance else None,
            llm_degraded=_is_llm_degraded(final_state),
            cost_status=getattr(compliance.cost, "status", None) if (compliance and getattr(compliance, "cost", None)) else None,
            fallback_info=fallback_info,
        )

        st.session_state["last_state"] = final_state
        st.session_state["last_svg"] = svg_str
        st.session_state["last_b64_svg"] = base64.b64encode(svg_str.encode("utf-8")).decode("ascii")
        st.session_state["last_floor_b64_svgs"] = [
            (f, base64.b64encode(s.encode("utf-8")).decode("ascii")) for f, s in floor_svgs
        ]
        st.session_state["last_png"] = png_bytes
        st.session_state["last_dxf"] = dxf_bytes
        st.session_state["last_pdf"] = pdf_bytes
        st.session_state["last_3d_html"] = three_html
        st.session_state["last_json"] = layout_json
        st.session_state["last_saved_dir"] = str(saved_dir)

        if term_status == "INFEASIBLE":
            status_box.update(
                label=f"INFEASIBLE — plot cannot satisfy constraints — saved to {saved_dir.name}",
                state="error",
                expanded=True,
            )
        elif term_status == "FAILED" or (critic is not None and (not critic.passed or critic.hard_errors > 0)):
            err_ct = critic.hard_errors if critic is not None else 0
            sc_txt = f"{critic.score:.0f}/100" if critic is not None else "—"
            status_box.update(
                label=f"FAILED ({err_ct} hard error(s), score {sc_txt}) — saved to {saved_dir.name}",
                state="error",
                expanded=True,
            )
        elif term_status == "PASSED" and critic is not None:
            status_box.update(
                label=f"VALIDATED (geometry only): {critic.score:.0f}/100 — saved to {saved_dir.name}",
                state="complete",
                expanded=False,
            )
        else:
            status_box.update(
                label=f"UNVERIFIED — saved to {saved_dir.name}",
                state="complete",
                expanded=False,
            )
    else:
        status_box.update(label="Generation failed — see warnings.", state="error")


if gen_clicked:
    st.session_state["pending_clarify_prompt"] = None
    st.session_state["pending_area_conflict"] = None
    if not raw_prompt.strip():
        st.warning("Enter a short description of your house before generating.")
    else:
        preview_sb = (
            Setbacks(
                front_ft=float(sb_front),
                rear_ft=float(sb_rear),
                left_ft=float(sb_left),
                right_ft=float(sb_right),
            )
            if use_user_setbacks
            else compute_setbacks(float(plot_w), float(plot_l))
        )
        raw_bw = float(plot_w) - preview_sb.left_ft - preview_sb.right_ft
        raw_bh = float(plot_l) - preview_sb.front_ft - preview_sb.rear_ft
        if raw_bw <= 0.0 or raw_bh <= 0.0:
            st.error(
                f"INFEASIBLE: Setbacks consume the plot (remaining {raw_bw:.1f} × {raw_bh:.1f} ft). "
                "Reduce setbacks or enlarge the plot before generating.",
                icon=":material/block:",
            )
        else:
            max_conceptual = compute_buildable_bounds(float(plot_w), float(plot_l), preview_sb).area_sqft
            preview_intent = parse_spatial_intent(raw_prompt, facing=facing, max_legal_buildable_sqft=max_conceptual)
            clar_qs = detect_clarification_questions(raw_prompt)
            if clar_qs:
                st.session_state["pending_clarify_prompt"] = raw_prompt
                st.session_state["pending_clarify_qs"] = [q.model_dump() for q in clar_qs]
            elif preview_intent.total_area_exceeds_buildable:
                st.session_state["pending_area_conflict"] = preview_intent.area_conflict_message
                st.session_state["pending_area_prompt"] = raw_prompt
            else:
                _execute_generation(raw_prompt)

# Inline Clarifying Questions card when prompt is vague/under-specified
if st.session_state.get("pending_clarify_prompt") and st.session_state.get("pending_clarify_qs"):
    with st.container(border=True):
        st.subheader("Quick clarifying questions before generating")
        st.caption("Your prompt is short/general — answer these so ArchAgent plans your exact layout:")
        answers: dict[str, str] = {}
        for qd in st.session_state["pending_clarify_qs"]:
            answers[qd["key"]] = st.selectbox(
                qd["question"],
                options=qd["options"],
                index=qd["options"].index(qd["default"]) if qd["default"] in qd["options"] else 0,
                key=f"ui_{qd['key']}",
                on_change="ignore",
            )
        c_go, c_skip = st.columns([2, 1])
        if c_go.button("Apply answers & generate floor plan", type="primary", width="stretch"):
            base_p = st.session_state["pending_clarify_prompt"]
            parts = [base_p]
            if answers.get("clarify_bhk"):
                parts.append(answers["clarify_bhk"])
            bath_ans = answers.get("clarify_bath", "")
            if "no attached" in bath_ans.lower():
                parts.append("no bathroom in the master bedroom, 1 common bathroom")
            elif "2 common" in bath_ans.lower():
                parts.append("no bathroom in the master bedroom, 2 common bathrooms")
            flow_ans = answers.get("clarify_flow", "")
            if "no hallway" in flow_ans.lower():
                parts.append("no hallway, open feel")
            elif "privacy" in flow_ans.lower():
                parts.append("high privacy")
            din_ans = answers.get("clarify_dining", "")
            if "no dining" in din_ans.lower():
                parts.append("no dining")
            enriched = ", ".join(parts)
            st.session_state["pending_clarify_prompt"] = None
            _execute_generation(enriched)
        if c_skip.button("Cancel", width="stretch"):
            st.session_state["pending_clarify_prompt"] = None
            st.rerun()

# Clear blocking alert when requested total built-up area exceeds setback-adjusted buildable limit
if st.session_state.get("pending_area_conflict"):
    st.error(
        html.escape(str(st.session_state["pending_area_conflict"])),
        title="Exceeds setback-adjusted buildable area",
        icon=":material/warning:",
    )
    col_fix1, col_fix2 = st.columns([2, 1])
    if col_fix1.button("Generate at maximum setback-adjusted buildable area instead", type="primary", width="stretch"):
        p_run = st.session_state.get("pending_area_prompt", raw_prompt)
        st.session_state["pending_area_conflict"] = None
        _execute_generation(p_run)
    if col_fix2.button("Dismiss and resize plot", width="stretch"):
        st.session_state["pending_area_conflict"] = None
        st.rerun()

# Dynamic tabs with on_change="rerun" so the heavy Three.js iframe ONLY renders when its tab is active!
state = st.session_state.get("last_state")
if state:
    _render_status_badges(state)

tab_2d, tab_3d, tab_comp, tab_brief, tab_critic, tab_kb = st.tabs(
    [
        "2D blueprint",
        "3D model (Three.js)",
        "Compliance & cost",
        "Architectural brief",
        "Critic diagnostics",
        "Knowledge base",
    ],
    on_change="rerun",
    key="active_view_tab",
)

if tab_2d.open:
    with tab_2d:
        if state and "last_b64_svg" in st.session_state:
            layout = state.get("best_layout") or state.get("layout")
            critic = state.get("best_critic_result") or state.get("critic_result")
            requested_count = sum(1 for r in layout.rooms if not r.is_circulation)

            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Plot area", f"{layout.plot_width_ft * layout.plot_length_ft:.0f} sq.ft")
            m2.metric("Enclosed house", f"{layout.active_envelope.area_sqft:.0f} sq.ft")
            m3.metric("User rooms", requested_count)
            m4.metric("Critic score", f"{critic.score:.0f}/100" if critic else "—")

            floor_svgs_b64 = st.session_state.get("last_floor_b64_svgs") or [(0, st.session_state["last_b64_svg"])]
            if len(floor_svgs_b64) > 1:
                ftabs = st.tabs(["Ground Floor (G)" if f == 0 else f"Floor {f} ({f}F)" for f, _ in floor_svgs_b64])
                for ftab, (_f, b64s) in zip(ftabs, floor_svgs_b64, strict=False):
                    with ftab:
                        st.markdown(
                            f'<img src="data:image/svg+xml;base64,{b64s}" '
                            f'alt="Generated 2D architectural floor plan blueprint" '
                            f'style="width:100%;height:auto;border:1px solid #cbd5e1;border-radius:8px;background:#fff;" />',
                            unsafe_allow_html=True,
                        )
            else:
                st.markdown(
                    f'<img src="data:image/svg+xml;base64,{st.session_state["last_b64_svg"]}" '
                    f'alt="Generated 2D architectural floor plan blueprint" '
                    f'style="width:100%;height:auto;border:1px solid #cbd5e1;border-radius:8px;background:#fff;" />',
                    unsafe_allow_html=True,
                )

            d1, d2, d3, d4, d5 = st.columns(5)
            d1.download_button(
                "Download SVG",
                data=st.session_state["last_svg"],
                file_name="archagent_blueprint.svg",
                mime="image/svg+xml",
                width="stretch",
            )
            d2.download_button(
                "Download PNG",
                data=st.session_state["last_png"],
                file_name="archagent_blueprint.png",
                mime="image/png",
                width="stretch",
            )
            d3.download_button(
                "Download DXF (CAD)",
                data=st.session_state["last_dxf"],
                file_name="archagent_blueprint.dxf",
                mime="application/dxf",
                width="stretch",
            )
            d4.download_button(
                "Download PDF sheet",
                data=st.session_state["last_pdf"],
                file_name="archagent_presentation_sheet.pdf",
                mime="application/pdf",
                width="stretch",
            )
            d5.download_button(
                "Download JSON",
                data=st.session_state["last_json"],
                file_name="archagent_layout.json",
                mime="application/json",
                width="stretch",
            )
            if st.session_state.get("last_saved_dir"):
                st.caption(f"Auto-saved locally under: `{st.session_state['last_saved_dir']}`")
        else:
            st.info("Click **Generate floor plan** above to run the 4-agent workflow and view your 2D blueprint.")

if tab_3d.open:
    with tab_3d:
        if state and "last_3d_html" in st.session_state:
            three_html = st.session_state["last_3d_html"]
            st.iframe(
                three_html,
                height=640,
                width="stretch",
                alt="Interactive offline Three.js 3D extrusion of the floor plan",
            )
            st.download_button(
                "Download standalone offline 3D HTML",
                data=three_html,
                file_name="archagent_model_3d.html",
                mime="text/html",
            )
            st.caption("Built from the exact same room/wall/door/arch JSON as the 2D blueprint — zero CDN dependencies.")
        else:
            st.info("Generate a floor plan first to inspect the interactive offline Three.js 3D extrusion.")

if tab_comp.open:
    with tab_comp:
        if state and state.get("compliance"):
            comp = state["compliance"]
            st.markdown(f"**Summary:** {comp.summary}")
            cost_status = str(getattr(comp.cost, "status", "INSUFFICIENT_COST_DATA") or "INSUFFICIENT_COST_DATA")
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Ground coverage", f"{comp.ground_coverage_pct:.1f}%")
            c2.metric("Estimated FAR", f"{comp.estimated_far:.2f}")
            if cost_status == "INSUFFICIENT_COST_DATA":
                c3.metric("Cost low (INR)", "N/A")
                c4.metric("Cost high (INR)", "N/A")
                st.warning(
                    "**INSUFFICIENT_COST_DATA:** No valid local rate table or user-supplied rate was available.",
                    icon=":material/money_off:",
                )
            else:
                c3.metric("Cost low (INR)", f"{comp.cost.total_low_inr / 1e5:.1f} L")
                c4.metric("Cost high (INR)", f"{comp.cost.total_high_inr / 1e5:.1f} L")

            sb = comp.setbacks
            sb_eval = getattr(comp, "setback_evaluation", None)
            sb_mode = getattr(sb_eval, "source_mode", "conceptual_default") if sb_eval else "conceptual_default"
            sb_heading = (
                "User-supplied setbacks (ft)"
                if sb_mode == "user_supplied"
                else "Conceptual / unverified setback assumptions (ft)"
            )
            st.subheader(sb_heading)
            if sb_eval and not sb_eval.is_feasible:
                st.error(f"INFEASIBLE: {sb_eval.infeasible_reason}", icon=":material/block:")
            st.table(
                pd.DataFrame(
                    [
                        {
                            "Front (Road)": sb.front_ft,
                            "Rear": sb.rear_ft,
                            "Left": sb.left_ft,
                            "Right": sb.right_ft,
                            "Buildable Width": comp.buildable.width if comp.buildable is not None else "INFEASIBLE (≤ 0)",
                            "Buildable Length": comp.buildable.height if comp.buildable is not None else "INFEASIBLE (≤ 0)",
                        }
                    ]
                )
            )

            rule_evals = getattr(comp, "rule_evaluations", None) or []
            if rule_evals:
                st.subheader("Per-rule evaluation audit")
                st.dataframe(
                    pd.DataFrame(
                        [
                            {
                                "Rule": re_item.rule_id,
                                "Category": re_item.category,
                                "Status": re_item.status,
                                "Provenance": re_item.provenance,
                                "Measured": re_item.measured_value if re_item.measured_value is not None else "—",
                                "Required": re_item.required_value if re_item.required_value is not None else "—",
                                "Source": re_item.source_file or "—",
                                "Page": re_item.page_number if re_item.page_number is not None else "—",
                                "Notes": re_item.notes,
                            }
                            for re_item in rule_evals
                        ]
                    ),
                    alt="Per-rule compliance evaluation and provenance",
                    width="stretch",
                    hide_index=True,
                )

            st.subheader("Indicative INR cost allocation")
            if comp.cost.categories_inr and cost_status != "INSUFFICIENT_COST_DATA":
                st.dataframe(
                    pd.DataFrame(
                        [
                            {"Category": k, "Estimated amount (INR)": f"₹ {v:,.0f}"}
                            for k, v in comp.cost.categories_inr.items()
                        ]
                    ),
                    alt="Indicative construction cost breakdown in INR",
                    width="stretch",
                    hide_index=True,
                )
            else:
                st.caption("No itemized breakdown shown because verified/user-supplied cost rates are unavailable.")

            st.subheader("Compliance flags & orientation tips")
            for flag in comp.compliance_flags:
                st.warning(flag)
            for tip in comp.orientation_tips:
                st.write(f"- {tip}")

            if store.is_index_stale():
                st.warning(
                    "Local `knowledge_base/` changed since the last ChromaDB index build. "
                    "Open the **Knowledge base** tab and click **Rebuild ChromaDB Index Offline** to index new PDFs.",
                    icon=":material/sync_problem:",
                )
            ret_diags = getattr(comp, "retrieval_diagnostics", None) or []
            if ret_diags:
                st.subheader("RAG retrieval diagnostics")
                st.dataframe(
                    pd.DataFrame(
                        [
                            {
                                "Category": d.category,
                                "Mode": d.mode,
                                "Hits": d.hit_count,
                                "Top score": round(d.top_score, 4) if d.top_score is not None else "—",
                                "Notes": d.notes or d.error,
                            }
                            for d in ret_diags
                        ]
                    ),
                    alt="Local RAG retrieval mode diagnostics",
                    width="stretch",
                    hide_index=True,
                )
            st.subheader("Local RAG citations (ChromaDB)")
            for cit in comp.citations:
                badge = "Registry-verified official PDF" if cit.source_kind == "official" else "Indicative / unverified"
                with st.expander(f"[{badge}] [{cit.category}] {cit.source_file} — {cit.section}"):
                    st.write(cit.excerpt)
        else:
            st.info("No compliance report yet. Generate a floor plan to evaluate setbacks, zoning template, and INR cost.")

if tab_brief.open:
    with tab_brief:
        if state and state.get("brief"):
            brief = state["brief"]
            lock_badge = "Strict lock ON" if brief.strict_room_lock else "Open mode"
            excl_txt = ", ".join(brief.excluded_features) if brief.excluded_features else "None"
            st.markdown(
                f"**Summary:** {brief.summary}  •  `{lock_badge}`  •  "
                f"**Variant:** `{brief.layout_variant}`  •  **Excluded:** `{excl_txt}`"
            )
            room_rows = [
                {
                    "ID": r.id,
                    "Name": r.name,
                    "Type": r.room_type,
                    "Target (sq.ft)": r.target_area_sqft,
                    "Max cap (sq.ft)": r.max_area_sqft or "—",
                    "Min width (ft)": r.min_width_ft,
                    "Attached to": r.is_attached_to or "—",
                }
                for r in brief.rooms
            ]
            st.dataframe(
                pd.DataFrame(room_rows),
                alt="Locked room program extracted by Requirement Analyst",
                width="stretch",
                hide_index=True,
            )
            if brief.intent:
                st.subheader("Parsed intent & extracted constraints")
                if brief.intent.area_conflict_message:
                    st.error(brief.intent.area_conflict_message, icon=":material/warning:")
                col_hc, col_sc = st.columns(2)
                with col_hc:
                    st.markdown("**Hard constraints (exact rules)**")
                    if brief.intent.hard_constraints:
                        st.dataframe(
                            pd.DataFrame(
                                [
                                    {"ID": c.id, "Category": c.category, "Rule": c.value, "From prompt": c.source_phrase}
                                    for c in brief.intent.hard_constraints
                                ]
                            ),
                            alt="Hard spatial constraints parsed from prompt",
                            width="stretch",
                            hide_index=True,
                        )
                    else:
                        st.caption("None explicitly stated.")
                with col_sc:
                    st.markdown("**Soft preferences (style, light, flow)**")
                    if brief.intent.soft_constraints:
                        st.dataframe(
                            pd.DataFrame(
                                [
                                    {"ID": c.id, "Category": c.category, "Action": c.value, "From prompt": c.source_phrase}
                                    for c in brief.intent.soft_constraints
                                ]
                            ),
                            alt="Soft architectural preferences parsed from prompt",
                            width="stretch",
                            hide_index=True,
                        )
                    else:
                        st.caption("None explicitly stated.")
            with st.expander("Raw ArchitecturalBrief JSON"):
                st.code(brief.model_dump_json(indent=2), language="json")
        else:
            st.info("Generate a floor plan to inspect the structured ArchitecturalBrief extracted by Agent 1.")

if tab_critic.open:
    with tab_critic:
        if state:
            layout = state.get("best_layout") or state.get("layout")
            critic = state.get("best_critic_result") or state.get("critic_result")
            if layout and critic:
                h_ok, h_tot = critic.hard_constraints_satisfied
                s_ok, s_tot = critic.soft_constraints_satisfied
                cm1, cm2, cm3 = st.columns(3)
                cm1.metric("Hard constraints", f"{h_ok}/{h_tot}" if h_tot else "—")
                cm2.metric("Soft preferences", f"{s_ok}/{s_tot}" if s_tot else "—")
                cm3.metric("1-entry bedrooms", "PASS" if critic.single_entry_bedrooms_ok else "FAIL")

                if critic.constraint_audit:
                    st.subheader("Constraint satisfaction audit")
                    st.dataframe(
                        pd.DataFrame(
                            [
                                {
                                    "ID": c.id,
                                    "Type": c.kind.upper(),
                                    "Category": c.category,
                                    "Rule": c.value,
                                    "Status": "PASS" if c.satisfied else "MISS",
                                    "Detail": c.status_note,
                                }
                                for c in critic.constraint_audit
                            ]
                        ),
                        alt="Hard and soft constraint verification audit",
                        width="stretch",
                        hide_index=True,
                    )

                st.subheader("Door count verification")
                door_rows = [
                    {
                        "Room": r.name,
                        "Type": "Circulation" if r.is_circulation else r.room_type,
                        "Size (ft)": f"{r.width:.1f} × {r.height:.1f}",
                        "Area (sq.ft)": round(r.area_sqft),
                        "Doors (excl. open arches)": critic.door_counts.get(r.id, 0),
                    }
                    for r in layout.rooms
                ]
                st.dataframe(
                    pd.DataFrame(door_rows),
                    alt="Room dimensions and door counts per room",
                    width="stretch",
                    hide_index=True,
                )

                if layout.connections:
                    st.subheader("Planned circulation & connection graph")
                    by_id = {r.id: r.name for r in layout.rooms}
                    conn_rows = [
                        {
                            "From": "Exterior (Road)" if c.from_room == "EXTERIOR" else by_id.get(c.from_room, c.from_room),
                            "To": by_id.get(c.to_room, c.to_room),
                            "Type": c.connection_type,
                        }
                        for c in layout.connections
                    ]
                    st.dataframe(
                        pd.DataFrame(conn_rows),
                        alt="Validated circulation graph connections",
                        width="stretch",
                        hide_index=True,
                    )

            history = state.get("critic_history") or []
            if history:
                st.subheader("Iteration history")
                st.dataframe(
                    pd.DataFrame(
                        [
                            {
                                "Attempt": h.iteration,
                                "Score": h.score,
                                "Passed": "YES" if h.passed else "NO",
                                "Hard errors": h.hard_errors,
                                "Warnings": h.warnings,
                            }
                            for h in history
                        ]
                    ),
                    alt="Spatial Critic attempt scores and errors",
                    width="stretch",
                    hide_index=True,
                )
                for h in history:
                    with st.expander(f"Attempt {h.iteration} — score {h.score:.0f}/100 ({len(h.issues)} issue(s))"):
                        if not h.issues:
                            st.success("Zero geometry, door-limit, room-lock, or privacy issues found.")
                        for iss in h.issues:
                            st.write(f"**[{iss.severity.upper()}] `{iss.code}`** — {iss.message}")
                            if iss.suggested_fix:
                                st.caption(f"Suggested fix: {iss.suggested_fix}")
            fallback_info = state.get("fallback_info") or []
            if fallback_info:
                st.subheader("Agent LLM fallback diagnostics")
                st.dataframe(
                    pd.DataFrame(
                        [
                            {
                                "Agent": f.agent_name,
                                "Model": f.model_attempted,
                                "Available": "YES" if f.available else "NO",
                                "Structured OK": "YES" if f.structured_ok else "NO",
                                "Degraded": "YES" if f.is_degraded else "NO",
                                "Fallback path": f.fallback_path or "—",
                                "Reason": f.fallback_reason or "—",
                            }
                            for f in fallback_info
                        ]
                    ),
                    alt="Structured LLM fallback diagnostics per agent",
                    width="stretch",
                    hide_index=True,
                )
            if state.get("errors"):
                st.subheader("Fallback / warning notes")
                for e in state["errors"]:
                    st.warning(e)
            if state.get("agent_logs"):
                st.subheader("Workflow execution log")
                for line in state["agent_logs"]:
                    st.text(line)
        else:
            st.info("Generate a floor plan to inspect door counts, connection graph, and Spatial Critic history.")

if tab_kb.open:
    with tab_kb:
        st.subheader("Local offline knowledge base")
        st.write(f"Directory: `{settings.kb_dir}`  •  ChromaDB: `{settings.chroma_dir}`")
        kb_files = sorted(
            p for p in settings.kb_dir.rglob("*") if p.is_file() and p.suffix.lower() in {".md", ".txt", ".pdf"}
        )
        if kb_files:
            st.dataframe(
                pd.DataFrame(
                    [
                        {
                            "File": p.relative_to(settings.kb_dir).as_posix(),
                            "Size (KB)": round(p.stat().st_size / 1024, 1),
                        }
                        for p in kb_files
                    ]
                ),
                alt="Local knowledge base files",
                width="stretch",
                hide_index=True,
            )
        st.write("**Indexed chunks per collection:**", kb_counts)
        if st.button("Rebuild ChromaDB index offline", icon=":material/refresh:"):
            with st.spinner("Embedding local documents via Ollama nomic-embed-text..."):
                try:
                    new_counts = store.ingest(rebuild=True)
                    get_cached_kb_counts.clear()
                    st.success(f"Re-indexed {sum(new_counts.values())} chunks: {new_counts}")
                except Exception as exc:
                    st.error(f"Indexing failed: {exc}")
