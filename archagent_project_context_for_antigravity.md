# Project Context: ArchAgent — Offline Multi-Agent Architectural Floor Plan Generator

> **IMPORTANT INSTRUCTION FOR ANTIGRAVITY:**
> This document is strictly for **context and understanding**. **DO NOT generate code, create files, install packages, or start building anything yet.** Please read and acknowledge this specification, and wait for my explicit instructions before taking any action.

---

## 1. Project Title & Overview
**Title:** ArchAgent — An Offline Multi-Agent GenAI System for Automated 2D Floor Plan Generation, Building-Code Compliance, and 3D Visualization.

**Summary:**
ArchAgent is a **100% offline, local-LLM-powered multi-agent application** that takes a homeowner's plain-language description of a residential house (e.g., *"3BHK duplex on a 30×40 north-facing plot with a courtyard and open kitchen"*) and converts it into:
1. A structured, validated architectural brief (JSON).
2. Local building-code compliance checks and a rough construction cost estimate (via offline RAG).
3. A mathematically valid, non-overlapping **2D SVG floor plan**.
4. An interactive **3D extruded model** generated directly from the exact same 2D coordinates.

---

## 2. Hard Constraints (Non-Negotiable)
1. **100% Offline Execution:** Zero cloud LLM APIs (no OpenAI, Gemini, or Anthropic API calls) and zero cloud image-generation APIs. Everything must run locally on the user's machine.
2. **Local LLM Engine (Ollama):** All reasoning, structured JSON generation, and embeddings must run through **Ollama** (`localhost:11434`).
3. **True Multi-Agent Architecture:** The system must be built as a coordinated multi-agent workflow (using **LangGraph**) with distinct specialist roles and a validation/refinement loop—not a single monolithic prompt.
4. **Consumer Hardware Friendly:** Must run on a standard laptop (16 GB RAM, optional 6–8 GB VRAM GPU). Heavy local diffusion models (Stable Diffusion/Flux) are intentionally avoided in favor of deterministic 2D SVG + 3D wall extrusion.

---

## 3. Multi-Agent Architecture (LangGraph)
The system is orchestrated as a stateful cyclic graph with **four specialized agents**:

### Agent 1: Requirement Analyst Agent
* **Input:** Unstructured user prompt + sidebar parameters (plot width/length, facing direction, floor count, budget).
* **Responsibility:** Extracts a strict, schema-validated JSON architectural brief containing plot dimensions, orientation, required rooms, target areas, and adjacency preferences (e.g., kitchen near dining, attached bathroom to master bedroom).

### Agent 2: Compliance & Cost Estimation Agent (Local RAG)
* **Input:** Structured architectural brief (JSON).
* **Tool:** Local **ChromaDB** vector store indexed with `nomic-embed-text` via Ollama.
* **Knowledge Base (Local PDFs/Text):**
  * Municipal building bye-laws (e.g., NBC / BBMP setback rules, minimum room dimensions, corridor widths).
  * Orientation / Vastu and sun-path placement guidelines.
  * Local per-square-foot construction cost rate sheets (Basic, Standard, Luxury).
* **Output:** Mandatory setback deductions (defining the **buildable footprint**), compliance warnings/flags, orientation recommendations, and a ballpark budget estimate.

### Agent 3: Layout Generator Agent (Hybrid LLM + Deterministic Geometry)
* **Input:** Validated brief + buildable footprint + compliance/orientation rules (+ feedback from the Critic Agent if retrying).
* **Responsibility:** Instead of asking a small local LLM to guess raw pixel coordinates (which causes overlapping rooms), this agent uses a **hybrid approach**:
  * **Ollama** decides high-level spatial zoning (which rooms go in Front/Back/Left/Right/NE/SW zones and their target area ratios).
  * **A deterministic Python packing algorithm** (such as Binary Space Partitioning / Grid Slicing) computes exact `(x, y, width, height)` room coordinates inside the buildable rectangle.

### Agent 4: Spatial Critic Agent (Validation & Refinement Loop)
* **Input:** Generated room coordinates JSON.
* **Tool:** Python geometric validation using **Shapely**.
* **Checks Performed:**
  1. **Zero Overlaps:** No two room polygons intersect.
  2. **Within Bounds:** Every room stays strictly inside the buildable setback boundary.
  3. **Minimum Dimensions:** Rooms meet minimum width/area thresholds from building bye-laws.
  4. **Connectivity / Access:** Rooms connect logically without trapped spaces.
* **Loop Control:** If validation fails, the Critic generates specific corrective feedback and routes state back to the **Layout Generator Agent** (capped at a maximum retry limit, e.g., 3–5 iterations, to prevent infinite loops).

---

## 4. Visualization Pipeline (2D & 3D Consistency)
Both visual outputs are rendered from the **exact same validated room-coordinate JSON**, guaranteeing 100% geometric consistency:

* **2D Blueprint Rendering:**
  * Uses Python (`Shapely` + `svgwrite` or `matplotlib`) to draw walls, room labels, dimensions, directional compass, and a room-area schedule.
  * Exportable as a clean **SVG / PNG**.
* **3D Interactive Model:**
  * Extrudes the 2D room walls upward (e.g., standard 10 ft ceiling height) using **Plotly 3D** or **Three.js** embedded in Streamlit.
  * Allows the user to rotate, zoom, and inspect the 3D layout completely offline with zero GPU overhead.

---

## 5. Planned Tech Stack
* **Language:** Python 3.10+
* **Local LLM Runtime:** Ollama
  * Reasoning / JSON / Tool Calling: `llama3.1:8b` or `qwen3.5:9b`
  * Embeddings: `nomic-embed-text`
* **Multi-Agent Framework:** LangGraph + LangChain (`langchain-ollama`)
* **Local Vector Database:** ChromaDB (persisted locally on disk)
* **Geometry & 2D Rendering:** Shapely, `svgwrite` / `matplotlib`
* **3D Visualization:** Plotly 3D (or Three.js via HTML component)
* **Frontend UI:** Streamlit (local web interface)

---

## 6. Current Status & Next Steps
* **Current Phase:** Planning & Architecture Review.
* **Action Required from Antigravity:** None yet. Acknowledge that you understand the project goals, constraints, and architecture, and wait for my next prompt before creating any directories, files, or code.