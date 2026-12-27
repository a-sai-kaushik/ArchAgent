# ArchAgent — Detailed Implementation & Build Plan

> **Source Spec:** [archagent_project_context_for_antigravity.md](file:///e:/KAUSHIK/ArchAgent/archagent_project_context_for_antigravity.md)
> **Status:** Planning & Architecture Review (no code, directories, or packages created yet)
> **Related Document:** [ARCHAGENT_REQUIREMENTS.md](file:///e:/KAUSHIK/ArchAgent/ARCHAGENT_REQUIREMENTS.md)

---

## 1. Current Workspace Audit

Before designing the build, the existing workspace (`e:\KAUSHIK\ArchAgent`, renamed from `Gen-AI-with-Ollama`) and environment were inspected:

| Path | What It Contains | Relevance to ArchAgent |
|------|------------------|------------------------|
| `archagent_project_context_for_antigravity.md` | Full specification, hard constraints, 4-agent architecture, tech stack | **Canonical spec** for this plan |
| `E:\OllamaModels` (`blobs/`, `manifests/`, `manifests-v2/`, `metadata/`) | Local Ollama model store relocated outside the repo, containing **`llama3.1:8b`** (~4.69 GB) and **`nomic-embed-text:latest`** (~274 MB) | **Reuse** — both models downloaded and verified |
| `langchain_test.py` | 8-line smoke test calling `OllamaLLM(model="llama3.1:8b")` | Reference only; confirms prior LangChain + Ollama test |
| `notebook.ipynb` | Scratch notebook used to run `ollama.pull("llama3.1:8b", stream=True)` | Reference only |
| `groq/main.py` *(removed)* | Previously held a cloud `groq` SDK snippet | Removed from workspace — 100% offline constraint is clean |

**Key Environment Findings:**
- **GPU:** NVIDIA GeForce RTX 4060 Laptop GPU (8 GB VRAM, Driver 621.47) — well-suited for `llama3.1:8b` (~4.7 GB) and optional `qwen3.5:9b`, plus `nomic-embed-text` (~274 MB).
- **`OLLAMA_MODELS` Standardized:** User, Machine, and Process variables all point to `E:\OllamaModels` (cleanly separated from this repo).
- **Ollama Server:** Client `0.40.16` installed and server is running on `http://localhost:11434` with both `llama3.1:8b` and `nomic-embed-text:latest` (768-dim embedding test passed).
- **Python Version Ready:** `Python 3.12.10` (64-bit) is installed per-user via `py -3.12` (alongside `3.13.0`, default `3.14.5`, and Store `3.11`), ready for the project `.venv`.
- **Git Repository:** Initialized on branch `main` (no commits yet).

---

## 2. Non-Negotiable Design Principles

1. **100% Offline Execution:** Zero cloud LLM APIs (no OpenAI, Gemini, Anthropic, or Groq), zero cloud embeddings, zero CDN-loaded JS/CSS assets (important if Three.js is ever added).
2. **Ollama-Only Inference & Embeddings:** All LLM calls and embedding generation talk strictly to `http://localhost:11434` (configurable via env var for local port overrides, never external URLs).
3. **True Stateful Multi-Agent Workflow:** Built with **LangGraph** as a cyclic state graph with four specialist agents and a conditional validation/refinement loop.
4. **Hybrid AI + Deterministic Math:**
   - LLMs excel at *intent extraction*, *qualitative guidance*, and *high-level zoning*.
   - Python excels at *setback arithmetic*, *cost calculations*, *non-overlapping rectangle packing*, and *geometric validation*.
   - Never ask an 8B local model to invent raw `(x, y, width, height)` pixel coordinates or add up square footage itself.
5. **Single Source of Truth for 2D & 3D:** Every wall, room polygon, door opening, label, and 3D extruded wall is generated from the **exact same validated `FloorPlanLayout` JSON** (in real-world feet).
6. **Consumer Hardware Friendly:** Runs comfortably on 16 GB RAM + RTX 4060 8 GB VRAM (and degrades gracefully to CPU if needed). No diffusion models.

---

## 3. Proposed Target Directory Structure

> **Note:** Ollama's 5 GB model store is already separated at `E:\OllamaModels`. `.gitignore` still excludes `blobs/`, `manifests/`, `manifests-v2/`, and `metadata/` as a safety net.

```text
ArchAgent/
├── archagent_project_context_for_antigravity.md
├── ARCHAGENT_BUILD_PLAN.md
├── ARCHAGENT_REQUIREMENTS.md
├── pyproject.toml                   # Project metadata & tool config (ruff, pytest)
├── requirements.txt                 # Pinned Python dependencies
├── .env.example                     # OLLAMA_BASE_URL, LLM_MODEL, EMBED_MODEL, CHROMA_DIR
├── .gitignore                       # Ignores .venv, blobs/, manifests/, chroma_db/, outputs/
├── README.md                        # Setup & offline run instructions
│
├── knowledge_base/                  # Offline RAG source documents (local text/MD/PDF)
│   ├── building_byelaws/            # NBC / BBMP-style setbacks, min room dims, corridor widths
│   ├── vastu_orientation/           # Facing direction, sun-path, room-zone guidelines
│   └── cost_sheets/                 # Basic / Standard / Luxury per-sq-ft cost rates
│
├── data/
│   └── chroma_db/                   # Persisted local ChromaDB vector store (gitignored)
│
├── outputs/                         # Generated JSON briefs, SVGs, PNGs, HTML/reports (gitignored)
│
├── scripts/
│   ├── check_offline_env.py         # Verifies Ollama running, models pulled, ChromaDB readable
│   └── ingest_kb.py                 # Chunks & embeds knowledge_base/ into ChromaDB
│
├── src/
│   └── archagent/
│       ├── __init__.py
│       ├── config.py                # Settings (Pydantic BaseSettings, defaults, retry limits)
│       ├── schemas.py               # All Pydantic data contracts & LangGraph state schema
│       ├── llm.py                   # Centralized ChatOllama & OllamaEmbeddings factories
│       │
│       ├── rag/
│       │   ├── __init__.py
│       │   ├── loader.py            # Reads .md, .txt, .pdf files with metadata tagging
│       │   ├── store.py             # ChromaDB persistence & retrieval wrapper
│       │   └── rules_engine.py      # Deterministic setback, buildable box & cost calculator
│       │
│       ├── agents/
│       │   ├── __init__.py
│       │   ├── requirement_analyst.py   # Agent 1: Prompt -> ArchitecturalBrief JSON
│       │   ├── compliance_cost.py       # Agent 2: Brief + RAG -> ComplianceReport
│       │   ├── layout_generator.py      # Agent 3: Zoning LLM + BSP packer -> FloorPlanLayout
│       │   └── spatial_critic.py        # Agent 4: Shapely validator -> CriticResult + feedback
│       │
│       ├── geometry/
│       │   ├── __init__.py
│       │   ├── bsp_packer.py        # Deterministic BSP / grid-slice rectangle packer
│       │   ├── connectivity.py      # Shared-wall adjacency graph & BFS reachability checks
│       │   └── validator.py         # Shapely overlap, bounds, min-width/area, aspect checks
│       │
│       ├── viz/
│       │   ├── __init__.py
│       │   ├── svg_renderer.py      # 2D blueprint SVG (walls, doors, labels, dims, compass, table)
│       │   ├── png_exporter.py      # Pure-Python PNG export via Matplotlib (no GTK/Cairo needed)
│       │   └── model_3d.py          # Plotly 3D wall extrusion (floor slabs, openings, toggles)
│       │
│       ├── graph.py                 # LangGraph StateGraph wiring + conditional retry loop
│       └── app.py                   # Streamlit web UI
│
└── tests/
    ├── test_schemas.py
    ├── test_rules_engine.py
    ├── test_bsp_packer.py
    ├── test_validator.py
    ├── test_renderers.py
    └── test_graph_mocked.py         # Deterministic graph tests without requiring live Ollama
```

---

## 4. Multi-Agent Architecture (LangGraph)

```mermaid
flowchart TD
    UI["Streamlit UI Input (Prompt + Sidebar Params)"] --> A1["Agent 1: Requirement Analyst (Ollama Structured JSON)"]
    A1 --> A2["Agent 2: Compliance & Cost Agent (ChromaDB RAG + Rules Engine)"]
    KB[("Local ChromaDB + nomic-embed-text")] --> A2
    A2 --> A3["Agent 3: Layout Generator (Ollama Zoning + BSP Packer)"]
    A3 --> A4["Agent 4: Spatial Critic (Shapely Geometry Validator)"]
    A4 -->|"Pass OR Max Retries Reached"| VIZ["Visualization Pipeline (Single Coordinate JSON)"]
    A4 -->|"Fail & Retries Remaining (Critic Feedback)"| A3
    VIZ --> SVG["2D Blueprint (SVG / PNG)"]
    VIZ --> M3D["3D Interactive Model (Plotly 3D)"]
```

### Shared LangGraph State (`ArchAgentState`)
Every node reads/updates a typed state object containing:
- `raw_prompt: str` and `ui_params: UIParameters` (plot width, length, facing, floors, budget, finish tier, model choice).
- `brief: ArchitecturalBrief | None`
- `compliance: ComplianceReport | None`
- `zoning_plan: ZoningPlan | None`
- `layout: FloorPlanLayout | None`
- `critic_result: CriticResult | None`
- `best_layout: FloorPlanLayout | None` and `best_critic_score: float` (so if max retries are hit, the UI returns the highest-scoring attempt instead of crashing or returning the worst last retry).
- `iteration: int`, `max_iterations: int` (default: `4`).
- `critic_history: list[CriticAttempt]` (full audit trail shown in the UI).
- `errors: list[str]` (non-fatal warnings/fallbacks).

---

## 5. Detailed Design of Each Agent

### Agent 1: Requirement Analyst
- **Goal:** Convert messy natural language + structured sidebar inputs into a strict `ArchitecturalBrief` Pydantic model.
- **Fields Extracted:**
  - Plot dimensions (`plot_width_ft`, `plot_length_ft`, `unit="ft"`), `facing` (`N | S | E | W | NE | NW | SE | SW`), `floors` (1 = single floor, 2 = duplex, etc.).
  - Room list (`RoomSpec`: `id`, `name`, `room_type`, `floor`, `preferred_zone`, `target_area_sqft`, `min_width_ft`, `priority`, `is_attached_to`).
  - Adjacency preferences (`AdjacencyRule`: `room_a`, `room_b`, `relation`: `"adjacent" | "attached" | "near" | "separate"`).
  - Special features (`courtyard`, `open_kitchen`, `parking`, `pooja_room`, `balcony`, `utility`, `staircase`).
  - Budget & finish tier (`basic | standard | luxury`).
- **Precedence Rule:** Explicit sidebar parameters **override** ambiguous numbers guessed by the LLM.
- **Reliability Safeguard:** Use `ChatOllama(...).with_structured_output(ArchitecturalBrief)` with `temperature=0`, wrapped in a 1–2 attempt JSON-repair prompt + deterministic room-default filler (e.g., if user asks for "3BHK" without listing bathrooms or kitchen, ensure living, kitchen, dining, 3 bedrooms, and toilets/circulation are populated).

### Agent 2: Compliance & Cost Estimator (Offline RAG)
- **Goal:** Ground the design in local building bye-laws, orientation rules, and cost rates.
- **Offline RAG Retrieval (ChromaDB + `nomic-embed-text`):**
  1. Query `collection="building_byelaws"` for setback rules matching plot area/width and minimum room dimensions.
  2. Query `collection="vastu_orientation"` for the plot's facing direction (e.g., north-facing main entrance, SE kitchen, SW master bedroom, NE pooja/courtyard).
  3. Query `collection="cost_sheets"` for construction rate ranges matching the chosen tier (`basic` / `standard` / `luxury`).
- **Deterministic Rules Engine (`rag/rules_engine.py`):**
  - Computes **mandatory setbacks** (`front_ft`, `rear_ft`, `left_ft`, `right_ft`) from structured baseline tables aligned with the KB docs.
  - Computes the exact **buildable rectangle** `(x0, y0, width, height)` inside the plot.
  - Checks if requested total room area exceeds the buildable footprint × floor count; emits explicit **compliance warnings** (e.g., ground coverage %, estimated FAR, undersized plot vs requested program).
  - Computes **cost estimate range** (`built_up_area_sqft * rate_low` to `rate_high`, with itemized civil/finishing/miscellaneous breakdown).
- **LLM Role:** Synthesize retrieved KB passages into human-readable compliance flags, orientation tips, and design citations (referencing exact KB document names/sections).

### Agent 3: Layout Generator (Hybrid LLM + Deterministic Geometry)
- **Goal:** Generate clean, realistic, non-overlapping room coordinates inside the buildable footprint.
- **Step 3A — LLM Zoning Decision:**
  - Prompt Ollama with the `ArchitecturalBrief`, buildable dimensions, orientation guidelines, and (on retry iterations) structured **Critic feedback** (e.g., *"Bedroom 2 width is 7.2 ft < 9.5 ft minimum; move Utility from SW to Back-Left"*).
  - Ollama outputs a `ZoningPlan` JSON assigning every room on each floor to:
    - A semantic zone band (`front_left`, `front_center`, `front_right`, `mid_left`, `mid_center`, `mid_right`, `back_left`, `back_center`, `back_right`, or compass `N/S/E/W/NE/NW/SE/SW`).
    - A relative area weight (normalized automatically in Python).
    - Grouping/split hints (e.g., attach Master Toilet to Master Bedroom, pair Kitchen + Dining).
  - For retry iterations, preserve working room assignments and nudge only failing zones/weights.
- **Step 3B — Deterministic BSP / Band-Slicing Packer (`geometry/bsp_packer.py`):**
  - Maps zones onto the buildable rectangle respecting the plot's **facing direction** (e.g., if `facing=N`, "front" aligns with the north edge; compass labels rotate consistently).
  - Uses recursive **Binary Space Partitioning (BSP)** / strip-slicing (public front band: living/foyer/parking; semi-private middle band: dining/kitchen/courtyard/staircase; private rear band: bedrooms/attached toilets).
  - Enforces **exact partition invariant**: sum of room rectangles fills the buildable footprint with zero overlap and zero floating-point drift (rounded cleanly to 0.25 ft / 3 in increments, adjusting sibling edges identically).
  - Inserts **corridor/passage strips** where rooms would otherwise be trapped, and **aligns staircases** vertically across floors for duplexes (same `(x, y, w, h)` footprint on Ground & First Floor).
  - Generates **wall segments and door placements** along shared internal walls (and main entrance on the front exterior wall) based on the adjacency graph.

### Agent 4: Spatial Critic (Validation & Refinement Loop)
- **Goal:** Objectively verify every geometric and code constraint using **Shapely** and return actionable repair instructions.
- **Automated Checks:**
  1. **Zero Overlaps:** Pairwise `poly_a.intersection(poly_b).area <= 1e-4` for all rooms on the same floor.
  2. **Within Buildable Bounds:** Every room polygon satisfies `buildable_poly.buffer(1e-4).covers(room_poly)`.
  3. **Minimum Dimensions & Area:** Each room meets bye-law minimums (e.g., Bedroom ≥ 9.5 ft width & ≥ 100 sq.ft; Kitchen ≥ 6 ft & ≥ 50 sq.ft; Toilet ≥ 4 ft & ≥ 18 sq.ft; Living ≥ 10 ft).
  4. **Aspect Ratio Sanity:** Flags awkward skinny slivers (e.g., `max(w, h) / min(w, h) > 2.8` except corridors/passages/balconies).
  5. **Connectivity / No Trapped Spaces:** Builds a shared-edge adjacency graph (`geometry/connectivity.py`, min shared wall ≥ 2.5 ft for door placement) and runs **BFS from the main entrance / living room** to confirm every habitable room is reachable without passing through a private bathroom or unrelated bedroom.
  6. **Adjacency Preferences:** Scores how many user-requested adjacencies (e.g., Kitchen–Dining, Master Bedroom–Master Toilet) are actually realized as shared edges.
  7. **Multi-Floor Alignment (Duplex):** Confirms staircase footprint aligns between floors and wet areas stack sensibly where feasible.
- **Feedback & Loop Control:**
  - Produces a weighted `score` (0–100), `passed: bool` (zero hard errors), list of `CriticIssue(severity, code, room_ids, message, suggested_fix)`.
  - Hard failures route state back to **Agent 3** with `suggested_fix` strings.
  - Loop stops when `passed == True` OR `iteration >= max_iterations`. Tracks `best_layout` across attempts.

---

## 6. Offline RAG Knowledge Base Design

Because ArchAgent must run 100% offline, the knowledge base is stored locally under `knowledge_base/` as clean, versioned Markdown/text/PDF files:

1. **`building_byelaws/`**
   - `residential_setbacks_sample.md` — Plot-size-tiered front/rear/side setbacks (clearly labeled as indicative sample rules derived from typical NBC/BBMP residential norms, easily replaceable with the user's official municipal PDF).
   - `minimum_room_dimensions.md` — Minimum widths, areas, ceiling heights, corridor widths, staircase widths, and ventilation/opening guidance.
2. **`vastu_orientation/`**
   - `facing_and_zones.md` — North/South/East/West facing entrance guidance, NE/SE/SW/NW room placement, and passive sun-path / cross-ventilation tips (morning sun, heat buffer placement).
3. **`cost_sheets/`**
   - `construction_rates_indicative.md` — Basic, Standard, and Luxury per-sq-ft cost ranges (with percentage split: structure, masonry, plumbing/electrical, flooring/finishes, contingency, and date/disclaimer so users can edit rates locally).

**Ingestion Pipeline (`scripts/ingest_kb.py`):**
- Splits documents by heading/chunk (~500–800 tokens, 100 overlap) with metadata (`category`, `source_file`, `section`).
- Embeds using Ollama's local `nomic-embed-text` (768-dim vectors).
- Writes idempotently to `data/chroma_db/` (supports `--rebuild` flag when user drops in new PDFs).

---

## 7. Visualization Pipeline (2D & 3D Consistency)

Both renderers consume **only `FloorPlanLayout`** (real-world feet):

### 2D Architectural Blueprint (`viz/svg_renderer.py` + `viz/png_exporter.py`)
- **SVG (`svgwrite`):**
  - Outer plot boundary (dashed light line) + setback dimension arrows + buildable footprint outline.
  - Thickened exterior walls (e.g., 9 in / 0.75 ft) and interior partitions (4.5 in / 0.375 ft).
  - Door swing arcs & window ticks on exterior walls.
  - Color-tinted subtle room fills by zone (Public, Semi-Private, Private, Service, Open/Courtyard).
  - Room labels, exact `W × H ft` dimensions, and computed area (`sq.ft`).
  - North arrow / compass rose rotated accurately to plot `facing`.
  - Clean footer/side panel containing a **Room Area Schedule table**, plot summary, compliance status badge, and scale bar.
  - Multi-floor support: one SVG per floor + optional side-by-side sheet.
- **PNG Export (`matplotlib`):**
  - Renders the same layout geometry to a crisp 300-DPI PNG directly via `matplotlib` (pure Python, **avoids `cairosvg` GTK DLL pain on Windows**).

### 3D Interactive Model (`viz/model_3d.py`)
- **Phase 1 Default — Plotly 3D (`go.Mesh3d`):**
  - Completely offline, native to Streamlit (`st.plotly_chart`), smooth mouse orbit/zoom/pan, zero GPU overhead.
  - Extrudes floor slab, interior & exterior walls (10 ft default ceiling height, with wall thickness and door/window cutouts or translucent openings), color-coded rooms, room name labels, optional cutaway view / floor selector (`Ground`, `First`, `All Floors`), and optional wireframe/roof toggle.
- **Phase 2 Optional — Bundled Three.js Component:**
  - Only if richer realism/lighting is desired later; JS bundle MUST be committed/stored locally (zero CDN URLs) to preserve the 100% offline rule.

---

## 8. Streamlit Local Web UI (`src/archagent/app.py`)

- **Sidebar Controls:**
  - Plot Width (ft) & Length (ft)
  - Facing Direction (`N / S / E / W / NE / NW / SE / SW`)
  - Number of Floors (`1`, `2`, `3`)
  - Finish Tier (`Basic`, `Standard`, `Luxury`) + Optional Target Budget
  - Local Ollama Model selector (auto-discovers installed models via `ollama.list()`), Max Critic Retries slider, Ceiling Height (ft)
  - Offline Health Badge (shows Ollama status, active LLM, `nomic-embed-text`, ChromaDB doc count)
- **Main Workspace:**
  - Prompt text area + quick example preset buttons (*"3BHK duplex 30×40 north-facing..."*, *"2BHK compact 25×35 east-facing..."*, *"4BHK villa 40×60 west-facing..."*).
  - **Generate Floor Plan** button with live per-agent progress status (`Requirement Analyst → Compliance & Cost → Layout Generator (Attempt 1..N) → Spatial Critic → Rendering`).
  - **Results Tabs:**
    1. **2D Blueprint** — Rendered SVG viewer + Floor toggle + Download SVG / Download PNG / Download Layout JSON.
    2. **3D Model** — Interactive Plotly 3D viewer with floor cutaway & opacity toggles.
    3. **Compliance & Cost** — Setback breakdown, buildable area metrics, RAG citations, compliance warnings, budget table.
    4. **Architectural Brief** — Structured extracted JSON + room schedule table.
    5. **Critic Diagnostics** — Iteration-by-iteration pass/fail table, geometry scores, issues found, and fixes applied.
    6. **Knowledge Base** — Browse local KB files and trigger offline ChromaDB re-indexing.

---

## 9. Phased Implementation Roadmap

| Phase | Milestone | Key Deliverables | Verification Gate |
|-------|-----------|------------------|-------------------|
| **Phase 0** | Environment & Repo Setup | Standardize `OLLAMA_MODELS`, pull `nomic-embed-text`, Python 3.12 `.venv`, `.gitignore`, `requirements.txt`, `pyproject.toml`, `scripts/check_offline_env.py` | Script confirms Ollama reachable, both models present, ChromaDB imports cleanly |
| **Phase 1** | Schemas & Core Geometry Engine | `schemas.py`, `bsp_packer.py`, `connectivity.py`, `validator.py` | `pytest` passes on 5+ plot sizes (20×30 to 50×80), zero overlaps, 100% bounds, connectivity checks pass |
| **Phase 2** | Offline RAG & Rules Engine | Starter `knowledge_base/` docs, `loader.py`, `store.py`, `scripts/ingest_kb.py`, `rules_engine.py` | Ingestion completes offline; queries return relevant setback/vastu/cost chunks; math tests pass |
| **Phase 3** | 4-Agent LangGraph Workflow | `llm.py`, all 4 agents, `graph.py` with retry loop + `best_layout` tracking | Mocked graph test passes; live Ollama run completes 3BHK prompt with valid layout & critic trace |
| **Phase 4** | 2D & 3D Visualization | `svg_renderer.py`, `png_exporter.py`, `model_3d.py` | Valid SVG/PNG generated; Plotly 3D builds from identical JSON coordinates; multi-floor test passes |
| **Phase 5** | Streamlit UI & Exports | `app.py` with sidebar, live progress, 6 tabs, download buttons, presets | End-to-end UI flow works locally via browser; downloads valid SVG/PNG/JSON |
| **Phase 6** | Verification & Polish | Offline audit (no external HTTP calls), benchmark suite (3–5 prompts), edge-case fixes, `README.md` | All tests green; full offline run documented with sample outputs & timings |

---

## 10. Key Risks & Mitigations

| Risk | Impact | Mitigation |
|------|--------|------------|
| **Python 3.14 + ChromaDB/ONNX incompatibility on Windows** | Blocks RAG setup | Create `.venv` using **Python 3.12 (64-bit)** (or 3.11) |
| **Small local LLM (8B) produces invalid/drifting JSON** | Agent crashes | Use Pydantic `with_structured_output`, `temperature=0`, repair prompt retry, and deterministic fallback defaults |
| **`OLLAMA_MODELS` env mismatch** *(Resolved)* | `llama3.1:8b` appears "missing" or redownloads 5 GB | Resolved — User, Machine, and Process all set to `E:\OllamaModels` |
| **Unusable BSP rooms (skinny slivers or trapped rooms)** | Poor floor plans | Zone-band packing + corridor insertion + Shapely aspect/connectivity critic + iterative feedback loop |
| **Multi-floor duplex misalignment** | Unrealistic stairs/plumbing | Lock staircase `(x, y, w, h)` across floors in Python; align wet stacks when feasible |
| **`cairosvg` native DLL failures on Windows** | PNG export breaks | Use `matplotlib` pure-Python PNG export from the shared layout coordinates |
| **Hidden online dependencies (e.g., CDNs, telemetry)** | Breaks 100% offline rule | Disable ChromaDB anonymized telemetry (`ANONYMIZED_TELEMETRY=False`), avoid external CDNs, test with network off |
| **Model store mixed inside code directory** | Accidental 5 GB commits/backups | Ignore `blobs/`, `manifests/`, `manifests-v2/`, `metadata/` in `.gitignore` (ideally move models out) |
| **Cloud `groq/main.py` accidentally used** *(Resolved)* | Violates hard constraint | Folder has been removed from the workspace |

---

## 11. Confirmed Decisions (FINALIZED)

1. **Python version:** **Python 3.12.10** (64-bit) in `e:\KAUSHIK\ArchAgent\.venv`.
2. **Primary model:** **`llama3.1:8b`** (with **`nomic-embed-text`** for embeddings; UI supports switching to other installed Ollama models later).
3. **3D engine:** **Three.js** bundled locally inside `src/archagent/viz/assets/` (zero CDN calls, 100% offline interactive orbit/zoom/cutaway + standalone HTML export).
4. **Building-code & cost region:** **Indian residential norms** (NBC / BBMP-style setbacks in feet, Vastu/sun-path orientation, INR/sq.ft rate sheets).
5. **Scope priority:** **Single-floor MVP first** (schemas keep `floors` / `floor` fields ready so 2-floor duplex plugs in cleanly later).
6. **Ollama model store location:** *(Resolved — unified at `E:\OllamaModels` across User, Machine, and Process env vars.)*
