# ArchAgent — Offline Multi-Agent Architectural Floor Plan Studio

A **100% offline, local-LLM-powered multi-agent application** that turns a plain-language description of an Indian single-floor residential house into:

1. A structured, validated **`ArchitecturalBrief` JSON** (Agent 1: Requirement Analyst)
2. **Building-code compliance checks**, Vastu/sun-path orientation tips, and an **INR construction cost estimate** via offline **ChromaDB RAG** (Agent 2: Compliance & Cost Estimator)
3. A mathematically valid, non-overlapping **2D floor plan layout** using hybrid **Ollama zoning + deterministic BSP packing** (Agent 3: Layout Generator)
4. **Shapely geometric & BFS connectivity validation** with iterative refinement feedback (Agent 4: Spatial Critic)
5. Synchronized **2D SVG / PNG blueprints** and an **interactive 100% offline Three.js 3D extruded model** (zero CDN links)

---

## Quick Start

### 1. Run Offline Environment Check
```powershell
.venv\Scripts\python.exe scripts\check_offline_env.py
```

### 2. Index Local Knowledge Base into ChromaDB
```powershell
.venv\Scripts\python.exe scripts\ingest_kb.py --rebuild
```
Add your own municipal building bye-law PDFs, Markdown, or TXT files under `knowledge_base/` (`building_byelaws/`, `vastu_orientation/`, `cost_sheets/`), then re-run ingestion (or click **Rebuild ChromaDB Index Offline** inside the app's **Knowledge Base** tab).

### 3. Launch the Local Web Studio
Double-click **`run.bat`**, or run:
```powershell
.venv\Scripts\streamlit.exe run src\archagent\app.py
```
Opens locally at `http://localhost:8501`.

---

## Stack & Hard Constraints
- **100% Offline:** Zero cloud LLM APIs, zero external CDNs, ChromaDB telemetry disabled.
- **Local LLM:** Ollama (`http://localhost:11434`) — default `llama3.1:8b` + `nomic-embed-text` embeddings.
- **Multi-Agent Graph:** LangGraph cyclic `StateGraph` (4 specialist agents + conditional retry loop tracking `best_layout`).
- **Geometry:** Shapely + deterministic 3-band BSP packer with attached toilet carving and automatic passage insertion.
- **2D / 3D Consistency:** SVG (`svgwrite`), PNG (`matplotlib` 300 DPI), and Three.js r147 (vendored locally in `src/archagent/viz/assets/`) all consume the exact same `FloorPlanLayout` JSON.
- **MVP Scope:** Single-floor Indian residential layouts first (schemas include `floor` / `floors` fields so duplex stacking plugs in next).

## Run Automated Verification Gate
```powershell
.venv\Scripts\python.exe scripts\verify.py --check-kb
```
Runs `ruff check src tests scripts`, `pytest -q`, the offline/no-CDN audit, and checks `data/chroma_db/kb_manifest.json` freshness against `knowledge_base/`.

### Standardized Export Bundle (`outputs/plan_YYYYMMDD_HHMMSS/`)
Each generated plan writes up to 10 files (schema v1.1):
- `manifest.json` (schema version, prompt, UI params, solver, score, KB fingerprint)
- `brief.json`, `compliance.json`, `layout.json`, `critic.json`
- `blueprint.svg`, `blueprint.png`, `blueprint.dxf` (AutoCAD R2018 CAD layers via `ezdxf`), `presentation_sheet.pdf` (A3 printable sheet via `reportlab`), `model_3d.html`

### Offline Dependency Reproducibility
- `pyproject.toml` is the dependency source of truth (`requires-python = ">=3.12"`).
- `requirements.lock` holds the pinned snapshot from `pip freeze` for exact offline reinstalls.

## Notes on Sample Norms
Starter documents in `knowledge_base/` are **indicative** Indian residential guidelines (NBC 2016 / BBMP-style setbacks in feet, minimum room dimensions, Vastu/sun-path rules, and Basic/Standard/Luxury INR/sq.ft rates). Always verify final construction drawings with a licensed architect and your local municipal authority.
