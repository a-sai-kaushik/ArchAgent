"""Load local Markdown, TXT, and PDF knowledge-base documents with category & provenance metadata."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from archagent.logging_utils import get_logger

try:
    from pypdf import PdfReader
except ImportError:  # pragma: no cover
    PdfReader = None  # type: ignore[assignment]

logger = get_logger(__name__)
_HEADING_RE = re.compile(r"^(#{1,3})\s+(.*)$", re.MULTILINE)
_KNOWN_CATEGORIES = ("building_byelaws", "vastu_orientation", "cost_sheets", "zoning_templates")
SOURCE_REGISTRY_FILENAME = "source_registry.json"
DEFAULT_MAX_PDF_CHUNKS_PER_FILE = 40
MAX_PDF_BYTES = 50 * 1024 * 1024  # 50 MB guard against oversized/malformed PDFs

# Domain-relevant terms used to prioritize informative clauses/pages when capping large PDFs.
_PRIORITY_KEYWORDS: tuple[str, ...] = (
    "setback",
    "far",
    "fsi",
    "coverage",
    "habitable",
    "kitchen",
    "bath",
    "toilet",
    "staircase",
    "residential",
    "rcc",
    "masonry",
    "plumbing",
    "rate",
    "floor area",
)
_PRIORITY_PATTERNS: tuple[re.Pattern[str], ...] = tuple(
    re.compile(r"\b" + re.escape(kw) + r"s?\b", re.IGNORECASE) for kw in _PRIORITY_KEYWORDS
)
_STRUCTURE_HINT_RE = re.compile(r"\b(chapter|clause|section|table|schedule)\b", re.IGNORECASE)

_ALLOWED_SOURCE_KINDS = {"official", "indicative", "advisory", "sample"}


def validate_safe_kb_path(path: Path, kb_dir: Path) -> Path:
    """Resolve `path` and verify it stays strictly within `kb_dir` (no traversal/symlink escape)."""
    root = kb_dir.resolve()
    resolved = path.resolve()
    if not resolved.is_relative_to(root):
        raise ValueError(f"Unsafe knowledge-base path escapes kb_dir: {path} -> {resolved}")
    return resolved


def load_source_registry(kb_dir: Path) -> dict[str, dict]:
    """Load maintainer-verified `source_registry.json` mapping relative POSIX paths to provenance metadata."""
    registry_path = kb_dir / SOURCE_REGISTRY_FILENAME
    if not registry_path.exists():
        return {}
    try:
        validate_safe_kb_path(registry_path, kb_dir)
        raw = json.loads(registry_path.read_text(encoding="utf-8"))
        sources = raw.get("sources") if isinstance(raw, dict) else None
        if not isinstance(sources, dict):
            logger.warning("source_registry.json has invalid structure (missing 'sources' mapping).")
            return {}
        normalized: dict[str, dict] = {}
        for key, entry in sources.items():
            if isinstance(key, str) and isinstance(entry, dict):
                normalized[key.replace("\\", "/").lstrip("./")] = entry
        return normalized
    except Exception as exc:
        logger.warning("Failed to read source_registry.json: %s", exc)
        return {}


def _resolve_provenance(source_file: str, registry: dict[str, dict]) -> dict[str, str]:
    """Determine provenance strictly from `source_registry.json`.

    NEVER marks a file as 'official' solely because it ends with '.pdf' or starts with 'official_'.
    Unregistered files default to source_kind='indicative' and verification_status='unverified'.
    """
    entry = registry.get(source_file)
    if not entry:
        return {
            "source_kind": "indicative",
            "verification_status": "unverified",
            "registry_matched": "false",
        }

    raw_kind = str(entry.get("source_kind", "indicative")).strip().lower()
    verification_status = str(entry.get("verification_status", "unverified")).strip() or "unverified"
    if raw_kind not in _ALLOWED_SOURCE_KINDS:
        raw_kind = "indicative"

    # Draft or explicitly unverified entries must never be elevated to 'official'.
    low_ver = verification_status.lower()
    if raw_kind == "official" and (
        low_ver.startswith("draft") or low_ver.startswith("unverified") or "mismatch" in low_ver
    ):
        logger.warning(
            "Downgrading registry entry '%s' from 'official' to 'indicative' due to verification_status=%r.",
            source_file,
            verification_status,
        )
        raw_kind = "indicative"

    meta: dict[str, str] = {
        "source_kind": raw_kind,
        "verification_status": verification_status,
        "registry_matched": "true",
    }
    for field in ("title", "issuing_authority", "jurisdiction_label", "edition"):
        val = entry.get(field)
        if isinstance(val, str) and val.strip():
            meta[field] = val.strip()
    return meta


def _infer_category_from_name(filename: str) -> str:
    low = filename.lower()
    if any(k in low for k in ("rate", "cost", "csr", "pwd", "sor", "sr-20", "schedule")):
        return "cost_sheets"
    if any(k in low for k in ("vastu", "vaastu", "orientation")):
        return "vastu_orientation"
    if any(k in low for k in ("zoning", "template")):
        return "zoning_templates"
    return "building_byelaws"


def _extract_pdf_pages(path: Path) -> tuple[list[tuple[int, str]], int]:
    """Extract PDF text page-by-page, returning (list of (1-indexed page_number, text), total_pages)."""
    if PdfReader is None:
        raise RuntimeError("pypdf is required to load PDF files from knowledge_base/.")
    try:
        reader = PdfReader(str(path))
        total_pages = len(reader.pages)
    except Exception as exc:
        logger.warning("Skipping corrupt or unreadable PDF '%s': %s", path.name, exc)
        return [], 0
    pages: list[tuple[int, str]] = []
    skipped_errors = 0
    for page_idx, page in enumerate(reader.pages, start=1):
        try:
            txt = (page.extract_text() or "").strip()
            if len(txt) >= 25:
                pages.append((page_idx, txt))
        except Exception as exc:
            skipped_errors += 1
            logger.debug("PDF page extraction failed for %s p.%d: %s", path.name, page_idx, exc)
    if skipped_errors:
        logger.warning(
            "Skipped %d page(s) in PDF '%s' due to extraction errors.", skipped_errors, path.name
        )
    return pages, total_pages


def _score_chunk_priority(doc: Document) -> tuple[int, int]:
    """Score chunk relevance for residential bye-law/cost prioritization (distinct keywords, total hits)."""
    text = doc.page_content
    distinct_hits = 0
    total_hits = 0
    for pattern in _PRIORITY_PATTERNS:
        matches = pattern.findall(text)
        if matches:
            distinct_hits += 1
            total_hits += len(matches)
    if _STRUCTURE_HINT_RE.search(text):
        total_hits += 1
    return distinct_hits, total_hits


def _select_prioritized_chunks(
    chunks: list[Document],
    max_chunks: int,
) -> tuple[list[Document], str]:
    """Select up to `max_chunks` prioritizing residential/cost keywords, keeping original page order."""
    if len(chunks) <= max_chunks:
        return chunks, "full"

    scored = []
    for idx, doc in enumerate(chunks):
        distinct_hits, total_hits = _score_chunk_priority(doc)
        # Higher distinct keyword hits first, then total hits, then earlier document order.
        scored.append((distinct_hits, total_hits, -idx, idx, doc))

    scored.sort(key=lambda item: (item[0], item[1], item[2]), reverse=True)
    selected_indices = sorted(item[3] for item in scored[:max_chunks])
    return [chunks[i] for i in selected_indices], "keyword_prioritized"


def _split_markdown_sections(text: str, base_meta: dict) -> list[Document]:
    matches = list(_HEADING_RE.finditer(text))
    if not matches:
        return [
            Document(
                page_content=text.strip(),
                metadata={**base_meta, "section": "General"},
            )
        ]

    docs: list[Document] = []
    for idx, match in enumerate(matches):
        start = match.start()
        end = matches[idx + 1].start() if idx + 1 < len(matches) else len(text)
        section_title = match.group(2).strip()
        chunk_body = text[start:end].strip()
        if len(chunk_body) >= 20:
            docs.append(
                Document(
                    page_content=chunk_body,
                    metadata={**base_meta, "section": section_title},
                )
            )
    return docs


def load_kb_documents(
    kb_dir: Path,
    chunk_size: int = 900,
    chunk_overlap: int = 120,
    max_pdf_chunks_per_file: int = DEFAULT_MAX_PDF_CHUNKS_PER_FILE,
) -> list[Document]:
    """Read all supported files under `knowledge_base/` into chunked Documents with provenance tags.

    - Validates every path stays inside `kb_dir` (rejects traversal/symlink escapes).
    - Deduplicates identical files by SHA-256 (e.g. duplicate PDF drops).
    - Classifies `source_kind` strictly via `source_registry.json` (unregistered PDFs are NOT 'official').
    - Extracts PDFs page-by-page preserving 1-indexed `page_number` metadata.
    - Uses keyword-prioritized selection when capping large PDFs and records `coverage_ratio`.
    - Gracefully skips image-only scanned PDFs with zero extractable text.
    """
    if not kb_dir.exists():
        return []

    kb_root = kb_dir.resolve()
    registry = load_source_registry(kb_dir)
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n## ", "\n### ", "\n\n", "\n", " "],
    )

    all_docs: list[Document] = []
    seen_hashes: set[str] = set()

    for path in sorted(kb_dir.rglob("*")):
        try:
            resolved_path = validate_safe_kb_path(path, kb_root)
        except ValueError as exc:
            logger.warning("Skipping unsafe KB path: %s", exc)
            continue

        if not resolved_path.is_file():
            continue
        suffix = resolved_path.suffix.lower()
        if suffix not in {".md", ".txt", ".pdf"}:
            continue

        if suffix == ".pdf":
            size_bytes = resolved_path.stat().st_size
            if size_bytes > MAX_PDF_BYTES:
                logger.warning(
                    "Skipping oversized PDF (%d bytes > %d limit): %s",
                    size_bytes,
                    MAX_PDF_BYTES,
                    resolved_path.name,
                )
                continue

        file_hash = hashlib.sha256(resolved_path.read_bytes()).hexdigest()
        if file_hash in seen_hashes:
            logger.info("Skipping duplicate KB file (same SHA-256): %s", resolved_path.name)
            continue
        seen_hashes.add(file_hash)

        rel = resolved_path.relative_to(kb_root)
        source_file = rel.as_posix()
        provenance = _resolve_provenance(source_file, registry)
        reg_entry = registry.get(source_file) or {}

        reg_category = reg_entry.get("category")
        if isinstance(reg_category, str) and reg_category in _KNOWN_CATEGORIES:
            category = reg_category
        elif len(rel.parts) > 1 and rel.parts[0] in _KNOWN_CATEGORIES:
            category = rel.parts[0]
        else:
            category = _infer_category_from_name(resolved_path.name)

        base_meta: dict = {
            "category": category,
            "source_file": source_file,
            "file_sha256": file_hash,
            **provenance,
        }

        if suffix == ".pdf":
            pages, total_pages = _extract_pdf_pages(resolved_path)
            if not pages:
                logger.warning("Skipping scanned/image-only PDF (no extractable text): %s", source_file)
                continue
            base_docs = [
                Document(
                    page_content=page_text,
                    metadata={
                        **base_meta,
                        "section": f"{resolved_path.stem} (p.{page_num})",
                        "page_number": page_num,
                        "total_pages": total_pages,
                    },
                )
                for page_num, page_text in pages
            ]
        elif suffix == ".md":
            raw_text = resolved_path.read_text(encoding="utf-8", errors="ignore")
            base_docs = _split_markdown_sections(raw_text, base_meta)
        else:
            raw_text = resolved_path.read_text(encoding="utf-8", errors="ignore")
            base_docs = [
                Document(
                    page_content=raw_text.strip(),
                    metadata={**base_meta, "section": "Text"},
                )
            ]

        file_chunks: list[Document] = []
        for doc in base_docs:
            if len(doc.page_content) > chunk_size * 1.15:
                split_chunks = splitter.split_documents([doc])
                file_chunks.extend(split_chunks)
            elif doc.page_content.strip():
                file_chunks.append(doc)

        total_file_chunks = len(file_chunks)
        selection_method = "full"
        if suffix == ".pdf" and total_file_chunks > max_pdf_chunks_per_file:
            file_chunks, selection_method = _select_prioritized_chunks(
                file_chunks, max_chunks=max_pdf_chunks_per_file
            )
            logger.info(
                "Prioritized large PDF '%s': indexed %d / %d chunks (coverage=%.2f%%, method=%s).",
                source_file,
                len(file_chunks),
                total_file_chunks,
                (len(file_chunks) / total_file_chunks) * 100.0 if total_file_chunks else 0.0,
                selection_method,
            )

        indexed_count = len(file_chunks)
        coverage_ratio = round(indexed_count / total_file_chunks, 4) if total_file_chunks else 0.0
        for chunk in file_chunks:
            chunk.metadata["indexed_chunks"] = indexed_count
            chunk.metadata["total_chunks"] = total_file_chunks
            chunk.metadata["coverage_ratio"] = coverage_ratio
            chunk.metadata["selection_method"] = selection_method

        all_docs.extend(file_chunks)

    return all_docs
