"""Local disk-persisted ChromaDB vector store backed strictly by Ollama nomic-embed-text."""

from __future__ import annotations

import gc
import hashlib
import json
import re
import shutil
import time
import uuid
from datetime import datetime
from pathlib import Path

from langchain_core.documents import Document

from archagent.config import Settings, get_settings
from archagent.logging_utils import get_logger
from archagent.rag.loader import SOURCE_REGISTRY_FILENAME, load_kb_documents
from archagent.schemas import RetrievalDiagnostics

logger = get_logger(__name__)

CATEGORIES = ("building_byelaws", "vastu_orientation", "cost_sheets", "zoning_templates")
MANIFEST_FILENAME = "kb_manifest.json"
DEFAULT_CHUNK_SIZE = 900
DEFAULT_CHUNK_OVERLAP = 120

_STOPWORDS = frozenset(
    {
        "the",
        "and",
        "for",
        "with",
        "from",
        "are",
        "was",
        "were",
        "that",
        "this",
        "into",
        "per",
        "not",
        "can",
        "all",
        "any",
        "use",
        "used",
        "your",
        "will",
        "have",
        "has",
    }
)
_TOKEN_RE = re.compile(r"[a-z0-9]{3,}", re.IGNORECASE)


def compute_chunk_id(doc: Document) -> str:
    """Compute a deterministic SHA-256 chunk ID from (source_file, page_number, section, content_hash)."""
    meta = doc.metadata or {}
    source_file = str(meta.get("source_file", "unknown"))
    page_number = str(meta.get("page_number", 0))
    section = str(meta.get("section", ""))
    content_hash = hashlib.sha256(doc.page_content.encode("utf-8")).hexdigest()
    canonical = f"{source_file}\0{page_number}\0{section}\0{content_hash}"
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _deduplicate_ids(docs: list[Document]) -> list[str]:
    """Return deterministic, collection-unique IDs matching `docs` order."""
    seen: dict[str, int] = {}
    ids: list[str] = []
    for doc in docs:
        base_id = compute_chunk_id(doc)
        count = seen.get(base_id, 0)
        seen[base_id] = count + 1
        ids.append(base_id if count == 0 else f"{base_id}_{count}")
    return ids


def _matches_metadata_filters(
    doc: Document,
    *,
    jurisdiction: str | None = None,
    source_kinds: set[str] | None = None,
) -> bool:
    """Return True iff `doc` satisfies optional user-supplied jurisdiction and source_kind filters."""
    meta = doc.metadata or {}
    if source_kinds is not None:
        sk = str(meta.get("source_kind", "")).strip().lower()
        if sk not in {s.strip().lower() for s in source_kinds}:
            return False
    if jurisdiction and jurisdiction.strip():
        needle = jurisdiction.strip().lower()
        label = str(meta.get("jurisdiction_label", "")).strip().lower()
        if not label or needle not in label:
            return False
    return True


def _extract_query_terms(query_text: str) -> set[str]:
    """Tokenize query into lowercase alphanumeric keywords (>= 3 chars), dropping trivial stopwords."""
    return {tok.lower() for tok in _TOKEN_RE.findall(query_text) if tok.lower() not in _STOPWORDS}


def _release_chroma_handles(client=None, target_dir: Path | None = None) -> None:
    """Explicitly close/stop ChromaDB client and cached SharedSystemClient handles (fixes Windows WinError 5)."""
    if client is not None:
        close_fn = getattr(client, "close", None)
        if callable(close_fn):
            try:
                close_fn()
            except Exception as exc:
                logger.debug("ChromaDB client.close() failed: %s", exc)
        else:
            system = getattr(client, "_system", None)
            stop_fn = getattr(system, "stop", None)
            if callable(stop_fn):
                try:
                    stop_fn()
                except Exception as exc:
                    logger.debug("ChromaDB client._system.stop() failed: %s", exc)

    if target_dir is not None:
        try:
            from chromadb.api.client import SharedSystemClient

            norm_target = str(target_dir.resolve()).lower().rstrip("\\/")
            matching_keys = [
                key
                for key in list(SharedSystemClient._identifier_to_system.keys())
                if str(Path(key).resolve()).lower().rstrip("\\/") == norm_target
            ]
            for key in matching_keys:
                system = SharedSystemClient._identifier_to_system.pop(key, None)
                SharedSystemClient._identifier_to_refcount.pop(key, None)
                if system is not None:
                    stop_fn = getattr(system, "stop", None)
                    if callable(stop_fn):
                        try:
                            stop_fn()
                        except Exception as exc:
                            logger.debug("ChromaDB cached system.stop() failed for %s: %s", key, exc)
        except Exception as exc:
            logger.debug("SharedSystemClient cache cleanup skipped: %s", exc)

    gc.collect()


def _rename_with_retry(src: Path, dst: Path, attempts: int = 5, delay_s: float = 0.15) -> None:
    """Rename directory with bounded retry for transient Windows PermissionError (WinError 5)."""
    last_exc: PermissionError | None = None
    for attempt in range(1, attempts + 1):
        try:
            src.rename(dst)
            return
        except PermissionError as exc:
            last_exc = exc
            if attempt < attempts:
                gc.collect()
                time.sleep(delay_s)
    assert last_exc is not None
    raise last_exc


def compute_kb_fingerprint(kb_dir: Path) -> str:
    """Compute a deterministic SHA-256 fingerprint over local KB files and source_registry.json."""
    if not kb_dir.exists():
        return ""
    hasher = hashlib.sha256()
    for path in sorted(kb_dir.rglob("*")):
        if not path.is_file():
            continue
        is_supported_doc = path.suffix.lower() in {".md", ".txt", ".pdf"}
        is_registry = path.name == SOURCE_REGISTRY_FILENAME and path.parent == kb_dir
        if not (is_supported_doc or is_registry):
            continue
        hasher.update(path.relative_to(kb_dir).as_posix().encode("utf-8"))
        hasher.update(b"\0")
        hasher.update(path.read_bytes())
        hasher.update(b"\0")
    return hasher.hexdigest()


class LocalKnowledgeStore:
    """Offline ChromaDB wrapper with telemetry disabled, atomic staged rebuilds, and safe fallback."""

    def __init__(
        self,
        settings: Settings | None = None,
        chunk_size: int = DEFAULT_CHUNK_SIZE,
        chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
    ) -> None:
        self.settings = settings or get_settings()
        self.settings.disable_telemetry_env()
        self.chroma_dir: Path = self.settings.chroma_dir
        self.kb_dir: Path = self.settings.kb_dir
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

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
        """Return True if manifest is missing or KB files / embedding / chunking settings changed."""
        manifest = self.read_manifest()
        if not manifest:
            return True
        if manifest.get("fingerprint") != self.current_fingerprint():
            return True
        if manifest.get("embed_model") != self.settings.embed_model:
            return True
        if manifest.get("chunk_size") not in (None, self.chunk_size):
            return True
        if manifest.get("chunk_overlap") not in (None, self.chunk_overlap):
            return True
        return False

    def _make_embeddings(self):
        from langchain_ollama import OllamaEmbeddings

        return OllamaEmbeddings(
            base_url=self.settings.ollama_base_url,
            model=self.settings.embed_model,
        )

    def _make_client(self, path: Path | None = None):
        import chromadb
        from chromadb.config import Settings as ChromaSettings

        target = path or self.chroma_dir
        target.mkdir(parents=True, exist_ok=True)
        return chromadb.PersistentClient(
            path=str(target),
            settings=ChromaSettings(anonymized_telemetry=False, allow_reset=True),
        )

    def _validate_staging_index(
        self,
        staging_dir: Path,
        expected_counts: dict[str, int],
        embeddings,
    ) -> None:
        """Verify staging manifest, collection counts, and live smoke query before atomic swap."""
        from langchain_chroma import Chroma

        manifest_file = staging_dir / MANIFEST_FILENAME
        if not manifest_file.exists():
            raise RuntimeError("Staging index validation failed: kb_manifest.json missing.")
        manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
        if manifest.get("embed_model") != self.settings.embed_model:
            raise RuntimeError("Staging index validation failed: embed_model mismatch.")
        if manifest.get("chunk_size") != self.chunk_size or manifest.get("chunk_overlap") != self.chunk_overlap:
            raise RuntimeError("Staging index validation failed: chunking parameter mismatch.")
        if int(manifest.get("total_chunks", -1)) != sum(expected_counts.values()):
            raise RuntimeError("Staging index validation failed: total_chunks mismatch.")

        client = self._make_client(staging_dir)
        store = None
        try:
            existing = {col.name: col.count() for col in client.list_collections()}
            for cat, expected in expected_counts.items():
                if expected == 0:
                    continue
                actual = existing.get(cat)
                if actual != expected:
                    raise RuntimeError(
                        f"Staging index validation failed for '{cat}': expected {expected} chunks, got {actual}."
                    )

            # Live smoke query on the first populated collection to confirm embeddings/HNSW queryability.
            smoke_cat = next((c for c, cnt in expected_counts.items() if cnt > 0), None)
            if smoke_cat is not None:
                store = Chroma(
                    client=client,
                    collection_name=smoke_cat,
                    embedding_function=embeddings,
                )
                smoke_hits = store.similarity_search("residential building setback", k=1)
                if not smoke_hits:
                    raise RuntimeError(
                        f"Staging index validation failed: smoke query returned 0 results for '{smoke_cat}'."
                    )
        finally:
            del store
            _release_chroma_handles(client, staging_dir)
            del client

    def _build_into_dir(self, target_dir: Path, docs: list[Document], embeddings) -> dict[str, int]:
        """Populate per-category Chroma collections and write kb_manifest.json inside `target_dir`."""
        from langchain_chroma import Chroma

        by_category: dict[str, list[Document]] = {c: [] for c in CATEGORIES}
        for doc in docs:
            cat = str(doc.metadata.get("category", "general"))
            by_category.setdefault(cat, []).append(doc)

        counts: dict[str, int] = {}
        client = self._make_client(target_dir)
        store = None
        try:
            for cat, cat_docs in by_category.items():
                if not cat_docs:
                    counts[cat] = 0
                    continue
                store = Chroma(
                    client=client,
                    collection_name=cat,
                    embedding_function=embeddings,
                )
                ids = _deduplicate_ids(cat_docs)
                store.add_documents(documents=cat_docs, ids=ids)
                counts[cat] = len(cat_docs)
                del store
                store = None
        finally:
            del store
            _release_chroma_handles(client, target_dir)
            del client

        coverage_summary: dict[str, dict] = {}
        for doc in docs:
            src = str(doc.metadata.get("source_file", ""))
            if src and "coverage_ratio" in doc.metadata and src not in coverage_summary:
                coverage_summary[src] = {
                    "indexed_chunks": int(doc.metadata.get("indexed_chunks", 0)),
                    "total_chunks": int(doc.metadata.get("total_chunks", 0)),
                    "coverage_ratio": float(doc.metadata.get("coverage_ratio", 1.0)),
                    "selection_method": str(doc.metadata.get("selection_method", "full")),
                }

        manifest = {
            "schema_version": "1.1",
            "fingerprint": self.current_fingerprint(),
            "chunk_counts": counts,
            "total_chunks": sum(counts.values()),
            "embed_model": self.settings.embed_model,
            "chunk_size": self.chunk_size,
            "chunk_overlap": self.chunk_overlap,
            "registry_present": (self.kb_dir / SOURCE_REGISTRY_FILENAME).exists(),
            "coverage_summary": coverage_summary,
            "indexed_at": datetime.now().isoformat(timespec="seconds"),
        }
        (target_dir / MANIFEST_FILENAME).write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        return counts

    def ingest(self, rebuild: bool = False) -> dict[str, int]:
        """Atomically build KB index in a staging dir, validate, and swap over `self.chroma_dir`.

        On any failure during ingestion, validation, or swap, the previous valid `self.chroma_dir`
        is preserved (rolled back if already moved) and the exception is raised — never silently swallowed.
        """
        _ = rebuild  # Both incremental and explicit rebuilds use atomic staged replacement.
        self.chroma_dir.parent.mkdir(parents=True, exist_ok=True)
        run_uid = uuid.uuid4().hex[:8]
        staging_dir = self.chroma_dir.parent / f"{self.chroma_dir.name}_staging_{run_uid}"
        prev_dir = self.chroma_dir.parent / f"{self.chroma_dir.name}_prev_{run_uid}"

        moved_old = False
        moved_new = False
        try:
            staging_dir.mkdir(parents=True, exist_ok=False)
            docs = load_kb_documents(
                self.kb_dir,
                chunk_size=self.chunk_size,
                chunk_overlap=self.chunk_overlap,
            )
            embeddings = self._make_embeddings()
            counts = self._build_into_dir(staging_dir, docs, embeddings)
            self._validate_staging_index(staging_dir, counts, embeddings)

            # Release all ChromaDB SQLite/HNSW handles before directory renames (Windows WinError 5).
            _release_chroma_handles(None, staging_dir)
            _release_chroma_handles(None, self.chroma_dir)

            if self.chroma_dir.exists():
                _rename_with_retry(self.chroma_dir, prev_dir)
                moved_old = True
            _rename_with_retry(staging_dir, self.chroma_dir)
            moved_new = True

            if prev_dir.exists():
                try:
                    shutil.rmtree(prev_dir)
                except OSError as cleanup_exc:
                    logger.warning(
                        "New KB index swapped cleanly, but could not remove old backup %s: %s",
                        prev_dir,
                        cleanup_exc,
                    )

            logger.info(
                "Atomically indexed %d KB chunks (fingerprint=%s, embed_model=%s)",
                sum(counts.values()),
                self.current_fingerprint()[:12],
                self.settings.embed_model,
            )
            return counts
        except Exception as exc:
            logger.error("Staged KB ingest failed; preserving previous index: %s", exc)
            _release_chroma_handles(None, staging_dir)
            _release_chroma_handles(None, self.chroma_dir)
            # Roll back swap cleanly if partially performed.
            if moved_new and self.chroma_dir.exists():
                try:
                    _rename_with_retry(self.chroma_dir, staging_dir)
                except OSError as rb_exc:
                    logger.error("Failed to move failed new index aside during rollback: %s", rb_exc)
            if moved_old and prev_dir.exists() and not self.chroma_dir.exists():
                try:
                    _rename_with_retry(prev_dir, self.chroma_dir)
                except OSError as rb_exc:
                    logger.error("CRITICAL: failed to restore previous KB index from %s: %s", prev_dir, rb_exc)
            if staging_dir.exists():
                shutil.rmtree(staging_dir, ignore_errors=True)
            raise

    def collection_counts(self) -> dict[str, int]:
        """Return document counts per collection without calling Ollama embeddings."""
        if not self.chroma_dir.exists():
            return {c: 0 for c in CATEGORIES}
        client = None
        try:
            client = self._make_client()
            existing = {col.name: col.count() for col in client.list_collections()}
            return {c: existing.get(c, 0) for c in CATEGORIES} | {
                k: v for k, v in existing.items() if k not in CATEGORIES
            }
        except Exception as exc:
            logger.warning("Failed to list ChromaDB collections: %s", exc)
            return {c: 0 for c in CATEGORIES}
        finally:
            _release_chroma_handles(client, self.chroma_dir)
            del client

    def total_documents(self) -> int:
        return sum(self.collection_counts().values())

    def query_with_diagnostics(
        self,
        category: str,
        query_text: str,
        k: int = 3,
        jurisdiction: str | None = None,
        source_kinds: set[str] | None = None,
    ) -> tuple[list[Document], RetrievalDiagnostics]:
        """Retrieve top-k chunks with optional metadata filtering and structured RetrievalDiagnostics."""
        from langchain_chroma import Chroma

        filter_active = bool((jurisdiction and jurisdiction.strip()) or source_kinds is not None)
        filter_note = ""
        if jurisdiction and jurisdiction.strip():
            filter_note = f" (jurisdiction filter='{jurisdiction.strip()}')"
        if source_kinds is not None:
            filter_note += f" (source_kinds={sorted(source_kinds)})"

        if not self.chroma_dir.exists():
            docs, top_score = self._keyword_fallback_scored(
                category,
                query_text,
                k=k,
                jurisdiction=jurisdiction,
                source_kinds=source_kinds,
            )
            return docs, RetrievalDiagnostics(
                category=category,
                query=query_text,
                mode="keyword_fallback" if docs else "no_match",
                hit_count=len(docs),
                top_score=float(top_score) if docs else None,
                notes=f"ChromaDB directory does not exist; used local keyword fallback.{filter_note}",
            )

        client = None
        store = None
        try:
            client = self._make_client()
            collection_names = [col.name for col in client.list_collections()]
            if category not in collection_names:
                logger.info("KB category '%s' absent from ChromaDB — using keyword fallback.", category)
                docs, top_score = self._keyword_fallback_scored(
                    category,
                    query_text,
                    k=k,
                    jurisdiction=jurisdiction,
                    source_kinds=source_kinds,
                )
                return docs, RetrievalDiagnostics(
                    category=category,
                    query=query_text,
                    mode="keyword_fallback" if docs else "no_match",
                    hit_count=len(docs),
                    top_score=float(top_score) if docs else None,
                    notes=f"Collection '{category}' absent from ChromaDB; used local keyword fallback.{filter_note}",
                )

            embeddings = self._make_embeddings()
            store = Chroma(
                client=client,
                collection_name=category,
                embedding_function=embeddings,
            )
            chroma_where = None
            if source_kinds is not None and len(source_kinds) > 0:
                chroma_where = {"source_kind": {"$in": sorted({s.strip().lower() for s in source_kinds})}}
            fetch_k = max(k * 4, 12) if filter_active else k
            raw_results = (
                store.similarity_search(query_text, k=fetch_k, filter=chroma_where)
                if chroma_where is not None
                else store.similarity_search(query_text, k=fetch_k)
            )
            results = [
                d
                for d in raw_results
                if _matches_metadata_filters(d, jurisdiction=jurisdiction, source_kinds=source_kinds)
            ][:k]
            if results:
                return results, RetrievalDiagnostics(
                    category=category,
                    query=query_text,
                    mode="vector",
                    hit_count=len(results),
                    top_score=None,
                    notes=f"Retrieved from local ChromaDB vector index.{filter_note}",
                )

            docs, top_score = self._keyword_fallback_scored(
                category,
                query_text,
                k=k,
                jurisdiction=jurisdiction,
                source_kinds=source_kinds,
            )
            return docs, RetrievalDiagnostics(
                category=category,
                query=query_text,
                mode="keyword_fallback" if docs else "no_match",
                hit_count=len(docs),
                top_score=float(top_score) if docs else None,
                notes=(
                    f"Vector search returned 0 matching results{filter_note}; "
                    + ("used local keyword fallback." if docs else "no documents matched filter/terms.")
                ),
            )
        except Exception as exc:
            logger.warning("ChromaDB query failed for '%s' (%s) — using keyword fallback.", category, exc)
            docs, top_score = self._keyword_fallback_scored(
                category,
                query_text,
                k=k,
                jurisdiction=jurisdiction,
                source_kinds=source_kinds,
            )
            return docs, RetrievalDiagnostics(
                category=category,
                query=query_text,
                mode="keyword_fallback" if docs else "error",
                hit_count=len(docs),
                top_score=float(top_score) if docs else None,
                error=str(exc)[:240],
                notes=f"Vector query failed; fell back to local keyword scoring.{filter_note}",
            )
        finally:
            del store
            _release_chroma_handles(client, self.chroma_dir)
            del client

    def query(self, category: str, query_text: str, k: int = 3) -> list[Document]:
        """Backward-compatible wrapper returning retrieved top-k Documents only."""
        docs, _diag = self.query_with_diagnostics(category, query_text, k=k)
        return docs

    def _keyword_fallback_scored(
        self,
        category: str,
        query_text: str,
        k: int = 3,
        jurisdiction: str | None = None,
        source_kinds: set[str] | None = None,
    ) -> tuple[list[Document], int]:
        """Score local KB documents by query-term overlap; return ([], 0) when ALL docs score 0."""
        docs = [
            d
            for d in load_kb_documents(
                self.kb_dir,
                chunk_size=self.chunk_size,
                chunk_overlap=self.chunk_overlap,
            )
            if d.metadata.get("category") == category
            and _matches_metadata_filters(d, jurisdiction=jurisdiction, source_kinds=source_kinds)
        ]
        if not docs:
            return [], 0
        terms = _extract_query_terms(query_text)
        if not terms:
            return [], 0

        scored: list[tuple[int, Document]] = []
        for doc in docs:
            haystack = (doc.page_content + " " + str(doc.metadata.get("section", ""))).lower()
            s = sum(1 for t in terms if t in haystack)
            if s > 0:
                scored.append((s, doc))

        if not scored:
            return [], 0

        scored.sort(key=lambda item: item[0], reverse=True)
        top = scored[:k]
        return [doc for _, doc in top], top[0][0]

    def _keyword_fallback(self, category: str, query_text: str, k: int = 3) -> list[Document]:
        """Offline fallback reading local KB directly; returns [] when no documents match."""
        docs, _ = self._keyword_fallback_scored(category, query_text, k=k)
        return docs
