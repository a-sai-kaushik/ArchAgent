---
description: Core architectural, offline, residential layout, UI, and verification invariants for ArchAgent
---

# ArchAgent Workspace Rules

## 1. Offline & Local-Inference Constraints
- **100% offline execution**: zero cloud LLM APIs, zero external CDN URLs (`unpkg`, `jsdelivr`, `cdnjs`, Google Fonts, etc.), and ChromaDB telemetry disabled.
- **Ollama-only local inference**: `http://localhost:11434` (`llama3.1:8b` for reasoning, `nomic-embed-text:latest` 768-dim for embeddings).
- **Vendored 3D assets**: keep Three.js r147 (`three.min.js`, `OrbitControls.js`) bundled locally under `src/archagent/viz/assets/`.
- **Indian residential scope**: single-floor (G), G+1 duplex, and G+2 triplex in feet and INR/sq.ft; conceptual NBC/BBMP-style planning aids and advisory Vastu orientation.
- **Removed scope (DO NOT implement)**: Dynamic Jurisdiction Engine and Regulatory Change Intelligence / automated monitoring.

## 2. Hybrid Neuro-Symbolic Pipeline
- **Separate reasoning from geometry**: never ask an 8B local LLM for raw `(x, y)` room coordinates. Keep the pipeline split:
  1. Intent Parsing (`intent_parser.py`) — hard vs. soft constraints, compass quadrant mapping, conflict alerts, and clarifying questions on vague prompts.
  2. Strict Room Lock & Brief (`requirement_analyst.py`) — honor explicit room lists and negative exclusions using word-boundary regex (`\b...\b`), never raw substring matching.
  3. RAG & Compliance (`compliance_cost.py`, `rag/`) — registry-backed provenance (`knowledge_base/source_registry.json`), staged atomic ChromaDB rebuild (`store.py`), safe PDF loader (`loader.py`, 50 MB + corrupt PDF guards, `page_number`), optional manual `jurisdiction`/`source_kinds` metadata filter, zero-score keyword fallback returning `[]`, and untrusted `<untrusted_kb_data>` prompt delimiters.
  4. Deterministic Packing (`bsp_packer.py` → `cpsat_solver.py` / `spine_solver.py` / `multifloor.py`) — OR-Tools CP-SAT with Staggered Spine-BSP & Open-Hub fallback, explicit `ConnectionEdge` graph, topology variants (`0..3`), and aligned staircases across floors.
  5. Rule-Based Critic Loop (`validator.py`, `spatial_critic.py`, `graph.py`) — Shapely + per-floor BFS reachability/privacy validation, strict lexicographic best-pair ranking `(hard_errors == 0, passed, -hard_errors, score)`, duplicate hard-error loop exit, and explicit `terminal_status` (`PASSED` | `FAILED` | `INFEASIBLE` | `UNVERIFIED`).

## 3. Honesty & Provenance Invariants
- **Never fabricate regulatory or cost facts**: default setbacks/dimensions/allocations are `CONCEPTUAL (ASSUMPTIONS)` / `UNVERIFIED`; missing/invalid cost files return `INSUFFICIENT_COST_DATA` unless user-supplied (`USER_SUPPLIED`). Never claim `"approved"`, `"legally compliant"`, or `"construction-ready"`.
- **Buildable bounds**: never enlarge `plot - setbacks` with artificial minimum clamping; report `INFEASIBLE` when remaining width or height is `<= 0`.
- **Source authenticity**: only `knowledge_base/source_registry.json` entries marked verified may carry `source_kind="official"` — never infer authenticity from a `.pdf` extension.
- **LLM fallback transparency**: enforce `ZoningPlan.assignments` `min_length=1` for retries and record structured `AgentFallbackInfo` on any degradation.

## 4. Residential Spatial Invariants
- **Common/shared/guest/powder toilets**: `is_attached_to` must always be `None`; never access a common toilet through a bedroom (`COMMON_TOILET_PRIVATE_ACCESS`).
- **Privacy & door limits**: bedrooms allow max 1 entry door (+1 optional attached bathroom door) and must never act as pass-through corridors on ground **or upper floors**.
- **Inward door swings**: doors swing inward into the private room (`swing_sign`), never into a hallway, dining, or living space.
- **Hierarchy & scale**: Living ≥ Bedroom; cap rooms at human-scale dimensions and render remaining large-plot area as `OPEN LAWN / GARDEN` buffer.
- **Coordinate convention**: plot `[0, W] × [0, L]`, `y=0` is front/road edge (bottom), `y=L` is rear (top).

## 5. UI, Exports & 3D Rendering Standards
- **Streamlit 1.69 smoothness**: cache `LocalKnowledgeStore` with `@st.cache_resource`, cache KB counts/Ollama models with `@st.cache_data`, set `on_change="ignore"` on non-dependent sidebar/prompt inputs, use dynamic `st.tabs(..., on_change="rerun")`, `st.iframe`, and `width="stretch"` (avoid deprecated `st.components.v1.html` and `use_container_width`).
- **Canonical geometry & atomic exports**: SVG, PNG, DXF, PDF, and Three.js all render `FloorPlanLayout`; `export_bundle.py` writes atomically with manifest schema `v1.2` (`run_id`, `resolved_floors`, SHA-256 hashes, sizes, honest statuses).
- **Three.js 3D viewer**: keep the compass synced every frame to `controls.getAzimuthalAngle()` with upright `N/E/S/W` labels, per-floor clip planes so `Wall Ht` cuts all floors simultaneously, balanced lighting, and collapsible perimeter compound fence/gate controls outside the building footprint.

## 6. Verification Before "Done"
- Run `.\.venv\Scripts\python.exe scripts/verify.py` (Ruff + pytest + offline/web-asset audit + AST security scan).
- Visually inspect generated 2D blueprints (`read_file` on exported PNGs) after geometry, door-swing, or renderer edits.
