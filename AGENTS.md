---
description: Core architectural, offline, residential layout, UI, and verification invariants for ArchAgent
---

# ArchAgent Workspace Rules

## 1. Offline & Local-Inference Constraints
- **100% offline execution**: zero cloud LLM APIs, zero external CDN URLs (`unpkg`, `jsdelivr`, `cdnjs`, Google Fonts, etc.), and ChromaDB telemetry disabled.
- **Ollama-only local inference**: `http://localhost:11434` (`llama3.1:8b` for reasoning, `nomic-embed-text:latest` 768-dim for embeddings).
- **Vendored 3D assets**: keep Three.js r147 (`three.min.js`, `OrbitControls.js`) bundled locally under `src/archagent/viz/assets/`.
- **Single-floor Indian residential scope**: feet and INR/sq.ft, NBC 2016 / BBMP-style norms and Vastu orientation (duplex deferred).

## 2. Hybrid Neuro-Symbolic Pipeline
- **Separate reasoning from geometry**: never ask an 8B local LLM for raw `(x, y)` room coordinates. Keep the pipeline split:
  1. Intent Parsing (`intent_parser.py`) — hard vs. soft constraints, compass quadrant mapping, conflict alerts, and clarifying questions on vague prompts.
  2. Strict Room Lock & Brief (`requirement_analyst.py`) — honor explicit room lists and negative exclusions using word-boundary regex (`\b...\b`), never raw substring matching.
  3. RAG & Compliance (`compliance_cost.py`, `rag/`) — ground setbacks, minimums, Vastu, cost rates, and zoning templates in ChromaDB (`knowledge_base/`).
  4. Deterministic Packing (`spine_solver.py` / `bsp_packer.py`) — pure-Python Staggered Spine-BSP & Open-Hub solver with explicit `ConnectionEdge` graph and topology variants (`0..3`).
  5. Rule-Based Critic Loop (`validator.py`, `spatial_critic.py`) — LangGraph cyclic validation & best-layout tracking.

## 3. Residential Spatial Invariants
- **Common/shared/guest/powder toilets**: `is_attached_to` must always be `None`; never access a common toilet through a bedroom (`COMMON_TOILET_PRIVATE_ACCESS`).
- **Privacy & door limits**: bedrooms allow max 1 entry door (+1 optional attached bathroom door) and must never act as pass-through corridors.
- **Inward door swings**: doors swing inward into the private room (`swing_sign`), never into a hallway, dining, or living space.
- **Hierarchy & scale**: Living ≥ Bedroom; cap rooms at human-scale dimensions and render remaining large-plot area as `OPEN LAWN / GARDEN` buffer.
- **Hard plot conflicts**: if requested built-up area exceeds legal buildable area, report the exact maximum legal buildable area rather than silently violating setbacks.
- **Coordinate convention**: plot `[0, W] × [0, L]`, `y=0` is front/road edge (bottom), `y=L` is rear (top).

## 4. UI & 3D Rendering Standards
- **Streamlit 1.69 smoothness**: cache `LocalKnowledgeStore` with `@st.cache_resource`, cache KB counts/Ollama models with `@st.cache_data`, set `on_change="ignore"` on non-dependent sidebar/prompt inputs, use dynamic `st.tabs(..., on_change="rerun")`, `st.iframe`, and `width="stretch"` (avoid deprecated `st.components.v1.html` and `use_container_width`).
- **Three.js 3D viewer**: keep the compass synced every frame to `controls.getAzimuthalAngle()` with upright `N/E/S/W` labels, keep balanced lighting (avoid white overexposure), and preserve collapsible/emerging perimeter compound fence/gate controls and garden landscaping strictly outside the building footprint.

## 5. Verification Before "Done"
- Run `ruff check src tests scripts` and `pytest -q` inside `.venv`.
- Visually inspect generated 2D blueprints (`read_file` on exported PNGs) after geometry, door-swing, or renderer edits.
