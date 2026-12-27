# ArchAgent — Offline Multi-Agent Architectural Floor Plan Studio

A **100% offline, local-LLM-powered multi-agent application** that turns a plain-language description of an Indian residential house (single-floor, G+1 duplex, or G+2 triplex) into:

1. A structured, validated **`ArchitecturalBrief` JSON** (Agent 1: Requirement Analyst with strict room lock & intent parsing)
2. **Conceptual compliance checks, rule-level provenance (`RuleEvaluation`), Vastu/sun-path advisory notes, and transparent INR cost estimates** via offline **ChromaDB RAG** (Agent 2: Compliance & Cost Estimator)
3. A mathematically valid, non-overlapping **2D floor plan layout** using **OR-Tools CP-SAT or Staggered Spine-BSP / Open-Hub solvers** (Agent 3: Layout Generator with structured `AgentFallbackInfo`)
4. **Shapely geometric & per-floor BFS connectivity/privacy validation** with strict lexicographic best-layout tracking and explicit `terminal_status` (`PASSED` | `FAILED` | `INFEASIBLE` | `UNVERIFIED`) (Agent 4: Spatial Critic)
5. Synchronized **2D SVG / PNG / AutoCAD DXF / A3 PDF blueprints** and an **interactive 100% offline Three.js r147 3D model** (zero CDN links)

> [!IMPORTANT]
> **Important Scope & Legal Notice:**
> - ArchAgent produces **conceptual design aids only**. It does **not** cover all Indian building regulations and does **not** certify legal approval, statutory compliance, or structural/MEP adequacy. Always verify final drawings with a licensed architect, structural engineer, and the applicable local authority.
> - **Removed Scope (NOT Implemented):** **Dynamic Jurisdiction Engine** and **Regulatory Change Intelligence** were explicitly removed by the owner and are **not** implemented in this repository.

---

## Conceptual vs. Verified Modes

ArchAgent explicitly distinguishes provenance and validation status in the UI and export manifests (never labeling outputs `"approved"`, `"legally compliant"`, or `"construction-ready"`):

- **`VALIDATED (geometry only)`** vs **`FAILED`** / **`INFEASIBLE`**: Geometric overlap, bounds, room-lock, door-cap, and BFS reachability/privacy checks only — **not** statutory code approval.
- **`CONCEPTUAL (ASSUMPTIONS)`** / **`UNVERIFIED`** / **`HUMAN_REVIEW_REQUIRED`**: Default setback tiers, room planning heuristics, and allocation percentages are assumptions unless backed by explicit user inputs or verified registry sources.
- **`USER_SUPPLIED`** vs **`INSUFFICIENT_COST_DATA`**: If `knowledge_base/cost_sheets/local_rates.json` is missing/invalid and no user rate is provided, ArchAgent reports `INSUFFICIENT_COST_DATA` instead of silently falling back to hardcoded INR/sq.ft rates.
- **`LLM FALLBACK / DEGRADED`**: Surfaced explicitly via `AgentFallbackInfo` when Ollama is unavailable or structured output parsing falls back to baseline zoning.

---

## Quick Start (100% Offline)

### 1. Run Offline Environment Check
```powershell
.venv\Scripts\python.exe scripts\check_offline_env.py
```

### 2. Index Local Knowledge Base into ChromaDB (Staged Atomic Rebuild)
```powershell
.venv\Scripts\python.exe scripts\ingest_kb.py --rebuild
```
Uses a **staged atomic rebuild** (ingests into a temporary directory, validates manifest/counts/embedding model/chunking + runs a live smoke query, then swaps atomically and rolls back on failure so a previous valid index is never destroyed).

> [!TIP]
> Re-run `scripts\ingest_kb.py --rebuild` whenever files under `knowledge_base/` or `knowledge_base/source_registry.json` change while local Ollama (`nomic-embed-text`) is running.

### 3. Launch the Local Web Studio
Double-click **`run.bat`**, or run:
```powershell
.venv\Scripts\streamlit.exe run src\archagent\app.py
```
Opens locally at `http://localhost:8501`. You can inspect conceptual defaults or expand optional sidebar controls to supply custom setbacks (`user_supplied`), a manual **jurisdiction metadata filter** (no auto-detection), and custom **INR/sq.ft cost rate ranges** (`USER_SUPPLIED`).

---

## Knowledge Base & `source_registry.json` Guide

Local files live under `knowledge_base/` (`building_byelaws/`, `vastu_orientation/`, `cost_sheets/`, `zoning_templates/`, and gitignored `official_pdfs/`).

- **Registry-backed provenance (`knowledge_base/source_registry.json`):** A file is classified as `"official"` **only** when explicitly listed as verified in `source_registry.json`. Unregistered files (including unregistered `.pdf` drops) automatically default to `source_kind="indicative"` and `verification_status="unverified"`.
- **Current local PDFs registered:**
  - `official_pdfs/MBBL_2016.pdf` — `official` (national model reference, advisory template)
  - `official_pdfs/karnataka-csr-vol2-buildings-2023.pdf` — `official` (historical Karnataka PWD 2023–24 SoR)
  - Three Bengaluru/Karnataka 2026 draft notifications are flagged **`indicative`** pending verified final gazette enactment (one also flagged `draft_filename_mismatch`).
- **Starter `.md` files:** Marked `indicative` (or `advisory` for `vastu_orientation/facing_and_zones.md`).
- **Adding a new source:** Place the file under `knowledge_base/`, add an accurate entry to `knowledge_base/source_registry.json` (do not fabricate effective dates or clauses), and re-run `scripts\ingest_kb.py --rebuild`. `compute_kb_fingerprint()` hashes both KB files and `source_registry.json`.
- **Local cost rates:** Edit `knowledge_base/cost_sheets/local_rates.json` with your city/contractor INR/sq.ft quotes (until verified, runs honestly tag cost status as `USER_SUPPLIED`).

---

## Run Automated Verification Gate

```powershell
.venv\Scripts\python.exe scripts\verify.py
```
Runs:
1. `ruff check src tests scripts`
2. `pytest -q` (91 tests across 14 modules)
3. **Offline & Asset Audit** (scans `.py`, `.html`, `.htm`, `.js`, `.mjs`, `.css` across `src/` and `scripts/` for disallowed cloud/CDN URLs and runtime network APIs)
4. **AST Security Scan** (checks `src/` and `scripts/` Python files for `shell=True`, `eval`/`exec`, `os.system`, `pickle.load(s)`, unvalidated `extractall`, and literal path traversal)

Add `--check-kb` to also enforce `data/chroma_db/kb_manifest.json` freshness against `knowledge_base/`.

---

## Stack & Hard Constraints
- **100% Offline:** Zero cloud LLM APIs, zero external CDNs, ChromaDB telemetry disabled.
- **Local LLM:** Ollama (`http://localhost:11434`) — default `llama3.1:8b` + `nomic-embed-text` embeddings.
- **Multi-Agent Graph:** LangGraph cyclic `StateGraph` (4 specialist agents + `finalize_status` node + strict lexicographic best-layout tracking + duplicate hard-error loop exit + `ZoningPlan.assignments` `min_length=1` retry guard).
- **KB & RAG Safety:** `source_registry.json` provenance, 50 MB / corrupt-PDF safety guards, page-level metadata, keyword-prioritized chunking, optional manual `jurisdiction`/`source_kinds` filters, staged atomic ChromaDB rebuild (`manifest v1.1`).
- **Geometry:** Shapely + Google OR-Tools CP-SAT & Staggered Spine-BSP / Open-Hub solvers + G+1/G+2 aligned staircase multi-floor splitting + per-floor pass-through privacy BFS.
- **2D / 3D Consistency:** SVG (`svgwrite`), PNG (`matplotlib` 300 DPI), AutoCAD R2018 DXF (`ezdxf`), A3 PDF (`reportlab`), and Three.js r147 (vendored in `src/archagent/viz/assets/`) all consume the same `FloorPlanLayout` JSON.

### Standardized Export Bundle (`outputs/plan_YYYYMMDD_HHMMSS_<6hex>/`)
Written atomically via temp staging + rename (`manifest.json` schema v1.2 with `resolved_floors`, per-file `sha256`, `size_bytes`, `git_commit`, `terminal_status`, `compliance_status`, `llm_degraded`, `cost_status`, `geometry_validation_status`):
- `manifest.json`, `brief.json`, `compliance.json`, `layout.json`, `critic.json`
- `blueprint.svg`, `blueprint.png`, `blueprint.dxf`, `presentation_sheet.pdf`, `model_3d.html`

### Offline Dependency Reproducibility
- `pyproject.toml` is the dependency source of truth (`requires-python = ">=3.12"`).
- `requirements.lock` holds the pinned snapshot from `pip freeze` for exact offline reinstalls.

---

## Audit & Verification Documentation (Local `docs/audit_reports/`, gitignored)
- [NOT_IMPLEMENTED.md](file:///e:/KAUSHIK/ArchAgent/docs/audit_reports/NOT_IMPLEMENTED.md) — Complete inventory of unimplemented & partial items
- [AUDIT_REPORT.md](file:///e:/KAUSHIK/ArchAgent/docs/audit_reports/AUDIT_REPORT.md) — Baseline audit findings (`c7b80fa`)
- [BUG_REGISTER.md](file:///e:/KAUSHIK/ArchAgent/docs/audit_reports/BUG_REGISTER.md) — Defect register (`AUD-001` – `AUD-013`)
- [ARCHITECTURE_MAP.md](file:///e:/KAUSHIK/ArchAgent/docs/audit_reports/ARCHITECTURE_MAP.md) — System & dataflow architecture map
- [IMPLEMENTATION_PLAN.md](file:///e:/KAUSHIK/ArchAgent/docs/audit_reports/IMPLEMENTATION_PLAN.md) — Phases A–G repair plan
- [BASELINE_TEST_RESULTS.md](file:///e:/KAUSHIK/ArchAgent/docs/audit_reports/BASELINE_TEST_RESULTS.md) — Pre-fix baseline results (`c7b80fa`)
- [FIXES_IMPLEMENTED.md](file:///e:/KAUSHIK/ArchAgent/docs/audit_reports/FIXES_IMPLEMENTED.md) — Summary of applied fixes
- [REMAINING_LIMITATIONS.md](file:///e:/KAUSHIK/ArchAgent/docs/audit_reports/REMAINING_LIMITATIONS.md) — Honest limitations, exclusions & legal notices
- [TEST_RESULTS.md](file:///e:/KAUSHIK/ArchAgent/docs/audit_reports/TEST_RESULTS.md) — Verified post-fix test results
