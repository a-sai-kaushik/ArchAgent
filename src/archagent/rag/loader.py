"""Load local Markdown, TXT, and PDF knowledge-base documents with category & provenance metadata."""

from __future__ import annotations

import hashlib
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
_MAX_PDF_CHUNKS_PER_FILE = 40  # Keeps local Ollama embedding fast even for 300-page CSR PDFs


def _infer_category_from_name(filename: str) -> str:
    low = filename.lower()
    if any(k in low for k in ("rate", "cost", "csr", "pwd", "sor", "sr-20", "schedule")):
        return "cost_sheets"
    if any(k in low for k in ("vastu", "vaastu", "orientation")):
        return "vastu_orientation"
    if any(k in low for k in ("zoning", "template")):
        return "zoning_templates"
    return "building_byelaws"


def _extract_pdf_text(path: Path) -> str:
    if PdfReader is None:
        raise RuntimeError("pypdf is required to load PDF files from knowledge_base/.")
    reader = PdfReader(str(path))
    pages: list[str] = []
    for page in reader.pages:
        try:
            txt = (page.extract_text() or "").strip()
            if len(txt) >= 25:
                pages.append(txt)
        except Exception:
            continue
    return "\n\n".join(pages)


def _split_markdown_sections(text: str, source_file: str, category: str, source_kind: str) -> list[Document]:
    matches = list(_HEADING_RE.finditer(text))
    if not matches:
        return [
            Document(
                page_content=text.strip(),
                metadata={
                    "category": category,
                    "source_file": source_file,
                    "section": "General",
                    "source_kind": source_kind,
                },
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
                    metadata={
                        "category": category,
                        "source_file": source_file,
                        "section": section_title,
                        "source_kind": source_kind,
                    },
                )
            )
    return docs


def load_kb_documents(kb_dir: Path, chunk_size: int = 900, chunk_overlap: int = 120) -> list[Document]:
    """Read all supported files under `knowledge_base/` into chunked Documents with provenance tags.

    - Deduplicates identical files by SHA-256 (e.g. duplicate PDF drops).
    - Auto-routes root-level PDFs into `building_byelaws` or `cost_sheets` by filename.
    - Gracefully skips image-only scanned PDFs with zero extractable text.
    """
    if not kb_dir.exists():
        return []

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n## ", "\n### ", "\n\n", "\n", " "],
    )

    all_docs: list[Document] = []
    seen_hashes: set[str] = set()

    for path in sorted(kb_dir.rglob("*")):
        if not path.is_file():
            continue
        suffix = path.suffix.lower()
        if suffix not in {".md", ".txt", ".pdf"}:
            continue

        file_hash = hashlib.sha256(path.read_bytes()).hexdigest()
        if file_hash in seen_hashes:
            logger.info("Skipping duplicate KB file (same SHA-256): %s", path.name)
            continue
        seen_hashes.add(file_hash)

        rel = path.relative_to(kb_dir)
        if len(rel.parts) > 1 and rel.parts[0] in _KNOWN_CATEGORIES:
            category = rel.parts[0]
        else:
            category = _infer_category_from_name(path.name)
        source_file = rel.as_posix()
        source_kind = "official" if (suffix == ".pdf" or path.name.lower().startswith("official_")) else "indicative"

        if suffix == ".pdf":
            raw_text = _extract_pdf_text(path)
            if len(raw_text.strip()) < 60:
                logger.warning("Skipping scanned/image-only PDF (no extractable text): %s", source_file)
                continue
            base_docs = [
                Document(
                    page_content=raw_text.strip(),
                    metadata={
                        "category": category,
                        "source_file": source_file,
                        "section": path.stem,
                        "source_kind": source_kind,
                    },
                )
            ]
        elif suffix == ".md":
            raw_text = path.read_text(encoding="utf-8", errors="ignore")
            base_docs = _split_markdown_sections(raw_text, source_file, category, source_kind)
        else:
            raw_text = path.read_text(encoding="utf-8", errors="ignore")
            base_docs = [
                Document(
                    page_content=raw_text.strip(),
                    metadata={
                        "category": category,
                        "source_file": source_file,
                        "section": "Text",
                        "source_kind": source_kind,
                    },
                )
            ]

        file_chunks: list[Document] = []
        for doc in base_docs:
            if len(doc.page_content) > chunk_size * 1.15:
                split_chunks = splitter.split_documents([doc])
                file_chunks.extend(split_chunks)
            elif doc.page_content.strip():
                file_chunks.append(doc)

        if suffix == ".pdf" and len(file_chunks) > _MAX_PDF_CHUNKS_PER_FILE:
            logger.info(
                "Capping large PDF '%s' from %d to %d chunks for responsive offline indexing.",
                source_file,
                len(file_chunks),
                _MAX_PDF_CHUNKS_PER_FILE,
            )
            file_chunks = file_chunks[:_MAX_PDF_CHUNKS_PER_FILE]

        all_docs.extend(file_chunks)

    return all_docs
