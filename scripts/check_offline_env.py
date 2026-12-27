"""Verify that ArchAgent's 100% offline environment is ready."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import ollama  # noqa: E402

from archagent.config import get_settings  # noqa: E402
from archagent.rag.store import LocalKnowledgeStore  # noqa: E402


def main() -> int:
    settings = get_settings()
    ok = True
    print("=== ArchAgent Offline Environment Check ===")
    print(f"Python:          {sys.version.split()[0]}")
    print(f"Ollama URL:      {settings.ollama_base_url}")
    print(f"LLM model:       {settings.llm_model}")
    print(f"Embed model:     {settings.embed_model}")

    # Check vendored Three.js assets
    assets_dir = ROOT / "src" / "archagent" / "viz" / "assets"
    for fname in ("three.min.js", "OrbitControls.js"):
        fpath = assets_dir / fname
        if fpath.exists() and fpath.stat().st_size > 1000:
            print(f"[OK] Three.js asset: {fname} ({fpath.stat().st_size // 1024} KB)")
        else:
            print(f"[FAIL] Missing Three.js offline asset: {fpath}")
            ok = False

    # Check Ollama server + models
    try:
        client = ollama.Client(host=settings.ollama_base_url)
        listed = client.list()
        models = [m.model for m in listed.models]
        print(f"[OK] Ollama reachable — {len(models)} model(s): {', '.join(models)}")
        if not any(m.startswith(settings.llm_model) for m in models):
            print(f"[WARN] Configured LLM '{settings.llm_model}' not found in Ollama list.")
            ok = False
        if not any(m.startswith(settings.embed_model) for m in models):
            print(f"[WARN] Configured embed model '{settings.embed_model}' not found in Ollama list.")
            ok = False
    except Exception as exc:
        print(f"[FAIL] Cannot reach Ollama at {settings.ollama_base_url}: {exc}")
        ok = False

    # Check ChromaDB index
    try:
        store = LocalKnowledgeStore(settings)
        counts = store.collection_counts()
        total = sum(counts.values())
        if total > 0:
            print(f"[OK] ChromaDB ready — {total} chunk(s): {counts}")
            if store.is_index_stale():
                print("[WARN] ChromaDB manifest missing or stale vs knowledge_base/. Run: python scripts/ingest_kb.py --rebuild")
            else:
                manifest = store.read_manifest() or {}
                print(f"[OK] KB manifest current (fingerprint={str(manifest.get('fingerprint', ''))[:12]})")
        else:
            print("[WARN] ChromaDB is empty. Run: python scripts/ingest_kb.py --rebuild")
    except Exception as exc:
        print(f"[FAIL] ChromaDB check failed: {exc}")
        ok = False

    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
