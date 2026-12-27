"""Local disk-persisted ChromaDB vector store backed strictly by Ollama nomic-embed-text."""

from __future__ import annotations

import hashlib
import json
import shutil
from datetime import datetime
from pathlib import Path

from langchain_core.documents import Document

from archagent.config import Settings, get_settings
from archagent.logging_utils import get_logger
from archagent.rag.loader import load_kb_documents

logger = get_logger(__name__)

CATEGORIES = ("building_byelaws", "vastu_orientation", "cost_sheets", "zoning_templates")
MANIFEST_FILENAME = "kb_manifest.json"


def compute_kb_fingerprint(kb_dir: Path) -> str:
    """Compute a deterministic SHA-256 fingerprint over all local knowledge-base files."""
    if not kb_dir.exists():
        return ""
    hasher = hashlib.sha256()
    for path in sorted(kb_dir.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in {".md", ".txt", ".pdf"}:
            continue
        hasher.update(path.relative_to(kb_dir).as_posix().encode("utf-8"))
        hasher.update(b"\0")
        hasher.update(path.read_bytes())
        hasher.update(b"\0")
    return hasher.hexdigest()


class LocalKnowledgeStore:
    """Offline ChromaDB wrapper with telemetry disabled, staleness tracking, and safe local fallback."""

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        self.settings.disable_telemetry_env()
        self.chroma_dir: Path = self.settings.chroma_dir
        self.kb_dir: Path = self.settings.kb_dir

    @property
    def manifest_path(self) -> Path:
        return self.chroma_dir / MANIFEST_FILENAME

    def read_manifest(self) -> dict | None:
        """Read stored KB manifest metadata if present and valid."""
        if not self.manifest_path.exists():
            return None
        try:
            return json.loads(self.manifest_path.read_text(encoding="utf-8"))
        except Exception as exc:
            logger.warning("Failed to parse KB manifest %s: %s", self.manifest_path, exc)
            return None

    def current_fingerprint(self) -> str:
        """Return current SHA-256 fingerprint of files under `knowledge_base/`."""
        return compute_kb_fingerprint(self.kb_dir)

    def is_index_stale(self) -> bool:
        """Return True if the ChromaDB index is missing a manifest or KB files changed since ingest."""
        manifest = self.read_manifest()
        if not manifest:
            return True
        return manifest.get("fingerprint") != self.current_fingerprint()

    def _make_embeddings(self):
        from langchain_ollama import OllamaEmbeddings

        return OllamaEmbeddings(
            base_url=self.settings.ollama_base_url,
            model=self.settings.embed_model,
        )

    def _make_client(self):
        import chromadb
        from chromadb.config import Settings as ChromaSettings

        self.chroma_dir.mkdir(parents=True, exist_ok=True)
        return chromadb.PersistentClient(
            path=str(self.chroma_dir),
            settings=ChromaSettings(anonymized_telemetry=False, allow_reset=True),
        )

    def ingest(self, rebuild: bool = False) -> dict[str, int]:
        """Index knowledge_base/ documents into per-category Chroma collections and write manifest."""
        from langchain_chroma import Chroma

        if rebuild and self.chroma_dir.exists():
            shutil.rmtree(self.chroma_dir)
        self.chroma_dir.mkdir(parents=True, exist_ok=True)

        docs = load_kb_documents(self.kb_dir)
        by_category: dict[str, list[Document]] = {c: [] for c in CATEGORIES}
        for doc in docs:
            cat = str(doc.metadata.get("category", "general"))
            by_category.setdefault(cat, []).append(doc)

        embeddings = self._make_embeddings()
        client = self._make_client()
        counts: dict[str, int] = {}

        for cat, cat_docs in by_category.items():
            if not cat_docs:
                counts[cat] = 0
                continue
            # Reset existing collection idempotently
            try:
                client.delete_collection(name=cat)
            except Exception:
                pass
            store = Chroma(
                client=client,
                collection_name=cat,
                embedding_function=embeddings,
            )
            ids = [f"{cat}_{idx}" for idx in range(len(cat_docs))]
            store.add_documents(documents=cat_docs, ids=ids)
            counts[cat] = len(cat_docs)

        manifest = {
            "fingerprint": self.current_fingerprint(),
            "chunk_counts": counts,
            "total_chunks": sum(counts.values()),
            "embed_model": self.settings.embed_model,
            "indexed_at": datetime.now().isoformat(timespec="seconds"),
        }
        self.manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        logger.info("Indexed %d KB chunks (fingerprint=%s)", manifest["total_chunks"], manifest["fingerprint"][:12])
        return counts

    def collection_counts(self) -> dict[str, int]:
        """Return document counts per collection without calling Ollama embeddings."""
        if not self.chroma_dir.exists():
            return {c: 0 for c in CATEGORIES}
        try:
            client = self._make_client()
            existing = {col.name: col.count() for col in client.list_collections()}
            return {c: existing.get(c, 0) for c in CATEGORIES} | {
                k: v for k, v in existing.items() if k not in CATEGORIES
            }
        except Exception as exc:
            logger.warning("Failed to list ChromaDB collections: %s", exc)
            return {c: 0 for c in CATEGORIES}

    def total_documents(self) -> int:
        return sum(self.collection_counts().values())

    def query(self, category: str, query_text: str, k: int = 3) -> list[Document]:
        """Retrieve top-k chunks for a category using local Ollama embeddings."""
        from langchain_chroma import Chroma

        if not self.chroma_dir.exists():
            return self._keyword_fallback(category, query_text, k=k)
        try:
            client = self._make_client()
            collection_names = [col.name for col in client.list_collections()]
            if category not in collection_names:
                logger.info("KB category '%s' absent from ChromaDB — using keyword fallback.", category)
                return self._keyword_fallback(category, query_text, k=k)
            embeddings = self._make_embeddings()
            store = Chroma(
                client=client,
                collection_name=category,
                embedding_function=embeddings,
            )
            results = store.similarity_search(query_text, k=k)
            return results if results else self._keyword_fallback(category, query_text, k=k)
        except Exception as exc:
            logger.warning("ChromaDB query failed for '%s' (%s) — using keyword fallback.", category, exc)
            return self._keyword_fallback(category, query_text, k=k)

    def _keyword_fallback(self, category: str, query_text: str, k: int = 3) -> list[Document]:
        """Offline fallback reading local markdown directly if vector store isn't indexed yet."""
        docs = [d for d in load_kb_documents(self.kb_dir) if d.metadata.get("category") == category]
        if not docs:
            return []
        terms = {t.lower() for t in query_text.split() if len(t) >= 3}

        def score(doc: Document) -> int:
            low = doc.page_content.lower()
            return sum(1 for t in terms if t in low)

        return sorted(docs, key=score, reverse=True)[:k]
