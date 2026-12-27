# ArchAgent — Requirements & Installation Breakdown

> **Purpose:** Clear split between what **you (the user)** need to install/configure manually and what **I (Antigravity)** will install and create once you approve building.
> **Related Document:** [ARCHAGENT_BUILD_PLAN.md](file:///e:/KAUSHIK/ArchAgent/ARCHAGENT_BUILD_PLAN.md)
> **Status:** Audit complete — **nothing has been installed or modified yet.**

---

## 1. Current System Audit (Verified on This Machine)

| Component | Detected Status | Notes |
|-----------|-----------------|-------|
| **GPU** | `NVIDIA GeForce RTX 4060 Laptop GPU` (8,188 MiB VRAM, Driver `621.47`) | Ready for local 8B–9B models via Ollama |
| **Ollama CLI & Server** | Installed (`0.40.16`) & **running** | Reachable at `http://localhost:11434` |
| **Ollama Model: `llama3.1:8b`** | **Already downloaded** (~4.69 GB) | Stored inside `E:\OllamaModels` |
| **Ollama Model: `nomic-embed-text`** | **Downloaded & verified** (~274 MB) | Stored inside `E:\OllamaModels` (768-dim embedding test passed) |
| **`OLLAMA_MODELS` env var** | **Unified** | User, Machine, and Process all set to `E:\OllamaModels` |
| **Python** | **`3.12.10` (64-bit) installed** (plus `3.13.0`, `3.14.5` default, Store `3.11`) | Ready for `.venv` via `py -3.12` |
| **pip** | `26.3` (global Python 3.14) | Present |
| **Git** | `2.44.0.windows.1` | Present |
| **VS Code** | `1.148.0` | Present |
| **Node / npm / pnpm** | `v24.15.0` / `11.12.1` / `9.12.2` | Present (not required for Streamlit + Plotly 3D stack) |
| **Docker / uv / winget / choco** | Not installed | Not required for core build |

### Global Python 3.14 Packages Already Present (For Reference)
- **Already installed globally:** `langchain` (`1.5.0`), `langchain-core` (`1.8.0`), `langchain-ollama` (`1.1.0`), `langgraph` (`1.2.21`), `ollama` (`0.6.3`), `pydantic` (`2.14.1`), `matplotlib` (`3.11.1`), `numpy` (`2.5.2`), `pandas` (`3.0.5`), `pillow` (`12.3.0`), `requests` (`2.34.2`), `httpx` (`0.28.1`), `PyYAML` (`6.0.3`), `lxml` (`6.1.2`), `beautifulsoup4` (`4.15.0`), `tqdm` (`4.70.1`).
- **Missing globally:** `chromadb`, `langchain-chroma`, `langchain-community`, `langchain-text-splitters`, `shapely`, `svgwrite`, `plotly`, `streamlit`, `pypdf`, `pydantic-settings`, `pytest`, `ruff`.

> **Important:** Even though several LangChain/LangGraph packages exist in global Python 3.14, I will create a **fresh isolated `.venv`** (ideally on **Python 3.12**) so the project stays reproducible and ChromaDB works reliably on Windows.

---

## 2. Requirements YOU Need to Install / Configure (Manual Actions)

These require system-level installers, Windows environment settings, GUI actions, or personal domain documents that should be handled by you before building:

### Required

| # | Item | Why You Need To Do It | How To Do It |
|---|------|-----------------------|--------------|
| **1** | **Python 3.12 (64-bit)** *(Done)* | Installed `Python 3.12.10` (64-bit, per-user, default `3.14` unchanged) to avoid Windows `chromadb` + `onnxruntime` wheel issues on 3.14. | Verified with `py -0p` and `py -3.12 --version`. |
| **2** | **Resolve `OLLAMA_MODELS` env var mismatch** *(Done)* | Resolved — User, Machine, and Process all point to `E:\OllamaModels` outside the repo. | Verified with `[Environment]::GetEnvironmentVariable("OLLAMA_MODELS", ...)`. |
| **3** | **Start the Ollama Desktop App / Service** *(Done)* | Ollama server is running on `localhost:11434`. | Verified via `ollama list` and `http://localhost:11434/api/tags`. |
| **4** | **Pull `nomic-embed-text` model (~274 MB)** *(Done)* | Present in `E:\OllamaModels` and verified with a 768-dim embedding smoke test. | Verified via `ollama list` and `/api/embeddings`. |

### Optional / Recommended

| # | Item | When You Need It | Notes |
|---|------|------------------|-------|
| **5** | **`qwen3.5:9b` Ollama model** *(optional alternative LLM)* | Only if you want to compare structured JSON quality against `llama3.1:8b` (which is already downloaded!). | Run `ollama pull qwen3.5:9b` (confirm exact tag on Ollama library first). Fits in your 8 GB VRAM quantized. |
| **6** | **Official Municipal Building Bye-Law PDFs / Rate Sheets** *(optional)* | Only if you want real local authority documents (e.g., official NBC 2016 / BBMP PDFs or contractor rates) instead of starter sample docs. | Drop PDFs/Markdown/TXT files into `knowledge_base/` once created — our ingestion script will index them offline. |
| **7** | **Microsoft Visual C++ Redistributable (x64)** | Only if a Python binary wheel (`shapely`, `onnxruntime`, `chromadb`) fails at import complaining about missing `vcruntime140.dll`. | Most machines already have this; install from Microsoft only if an error appears. |
| **8** | **Git repo setup / GitHub remote** | Only if you want version control & backups. | Git `2.44.0` is already installed; let me know if you want `git init` done. |

### What You Do **NOT** Need to Install
- **No cloud API keys** (OpenAI, Gemini, Anthropic, or Groq — ArchAgent is 100% offline).
- **No Docker** (ChromaDB runs embedded locally in Python 3.12 via `PersistentClient`).
- **No CUDA Toolkit / PyTorch** (Ollama ships its own GPU runtime and detects your RTX 4060 automatically).
- **No Node.js / npm packages** (for the recommended Streamlit + Plotly 3D stack).
- **No GTK / Cairo binaries** (we will export PNGs with pure-Python `matplotlib` instead of `cairosvg`).
- **No Stable Diffusion / Flux** (intentionally excluded by spec).

---

## 3. Requirements I (Antigravity) Will Install Inside the Project `.venv`

Once you finish the manual steps above and give the green light, I will create a **project-local virtual environment** (`e:\KAUSHIK\ArchAgent\.venv` using Python 3.12) and install the following packages via `pip` (nothing will touch your global Python):

### A. Core LLM & Multi-Agent Orchestration
| Package | Role |
|---------|------|
| `ollama` | Official Python client for local Ollama (`list()`, health checks, model discovery) |
| `langgraph` | Stateful cyclic multi-agent workflow engine (4 agents + critic retry loop) |
| `langchain` | Core LangChain utilities & integrations |
| `langchain-core` | Prompt templates, runnable interfaces, structured output abstractions |
| `langchain-ollama` | `ChatOllama` & `OllamaEmbeddings` connectors (`localhost:11434`) |
| `pydantic` | Strict JSON schemas for briefs, compliance reports, zoning, layouts, and critic output |
| `pydantic-settings` | Clean `.env`/environment config loader |

### B. Offline RAG & Document Processing
| Package | Role |
|---------|------|
| `chromadb` | Local disk-persisted vector store (`PersistentClient`, telemetry disabled) |
| `langchain-chroma` | LangChain wrapper for ChromaDB vector retrieval |
| `langchain-community` | Document loaders (PDF/Text/Directory) |
| `langchain-text-splitters` | Recursive/markdown-aware document chunking for bye-laws & rate sheets |
| `pypdf` | Pure-Python PDF text extraction for local municipal bye-law PDFs |

### C. Geometry, Spatial Validation & 2D Blueprint Rendering
| Package | Role |
|---------|------|
| `shapely` | Polygon math: overlap detection, bounds checks, shared-wall adjacency, buffering |
| `svgwrite` | Clean vector 2D architectural blueprint SVG generation |
| `matplotlib` | Pure-Python 300-DPI PNG blueprint export (zero native Windows DLL dependencies) |
| `numpy` | Coordinate rounding, area normalization, and geometry calculations |
| `pillow` | Image handling/preview utilities for PNG export checks |

### D. 3D Interactive Visualization & Local Web UI
| Package | Role |
|---------|------|
| `plotly` | Offline interactive 3D wall extrusion (`go.Mesh3d`) embedded natively in Streamlit |
| `streamlit` | Local browser UI (`http://localhost:8501`) with sidebar, tabs, progress, and downloads |
| `pandas` | Room-area schedules, cost breakdown tables, and critic attempt diagnostics |

### E. Development, Testing & Code Quality
| Package | Role |
|---------|------|
| `pytest` | Automated unit, geometry-invariant, RAG, and mocked LangGraph workflow tests |
| `ruff` | Fast linting and formatting check |

---

## 4. Non-Package Project Files I Will Create (When Approved)

Alongside installing the `.venv` packages above, I will also create:
- `requirements.txt` & `pyproject.toml` (pinned dependencies + `pytest`/`ruff` config)
- `.env.example` (local-only Ollama URL, model names, ChromaDB path, telemetry off)
- `.gitignore` (excludes `.venv/`, `blobs/`, `manifests/`, `manifests-v2/`, `metadata/`, `data/chroma_db/`, `outputs/`, `__pycache__/`)
- Starter `knowledge_base/` Markdown reference files (indicative NBC/BBMP-style setbacks & min room dims, Vastu/sun-path orientation rules, Basic/Standard/Luxury rate sheet)
- `scripts/check_offline_env.py` & `scripts/ingest_kb.py`
- Full `src/archagent/` package (schemas, rules engine, geometry packer/validator, 4 agents, LangGraph graph, 2D SVG/PNG & 3D Plotly renderers, Streamlit app)
- `tests/` suite + `README.md`

---

## 5. Pre-Flight Checklist Before Saying "Go"

- [x] Python 3.12 (64-bit) installed (`py -0p` shows `-V:3.12` → `Python 3.12.10`)
- [x] `OLLAMA_MODELS` standardized to `E:\OllamaModels` (User, Machine, and Process)
- [x] Ollama desktop app / server running (`ollama list` shows `llama3.1:8b` and `nomic-embed-text:latest`)
- [x] `nomic-embed-text` pulled and verified (768-dim embedding smoke test passed)
- [ ] Decisions confirmed from Section 11 of [ARCHAGENT_BUILD_PLAN.md](file:///e:/KAUSHIK/ArchAgent/ARCHAGENT_BUILD_PLAN.md)
