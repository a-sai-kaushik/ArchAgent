"""Ingest local knowledge_base/ Markdown, TXT, and PDF files into offline ChromaDB."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from archagent.config import get_settings  # noqa: E402
from archagent.rag.store import LocalKnowledgeStore  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description="Index local knowledge_base/ into ChromaDB via Ollama.")
    parser.add_argument("--rebuild", action="store_true", help="Delete and rebuild data/chroma_db from scratch.")
    args = parser.parse_args()

    settings = get_settings()
    store = LocalKnowledgeStore(settings)
    print(f"KB directory:     {settings.kb_dir}")
    print(f"Chroma directory: {settings.chroma_dir}")
    print(f"Embedding model:  {settings.embed_model} @ {settings.ollama_base_url}")

    counts = store.ingest(rebuild=args.rebuild)
    total = sum(counts.values())
    print("\nIngestion complete:")
    for cat, cnt in counts.items():
        print(f"  - {cat}: {cnt} chunk(s)")
    print(f"Total indexed chunks: {total}")
    manifest = store.read_manifest() or {}
    if manifest.get("fingerprint"):
        print(f"KB manifest fingerprint: {str(manifest['fingerprint'])[:12]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
