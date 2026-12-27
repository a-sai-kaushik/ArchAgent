"""Load local Markdown, TXT, and PDF knowledge-base documents with category metadata."""

from __future__ import annotations

import re
from pathlib import Path

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

try:
    from pypdf import PdfReader
except ImportError:  # pragma: no cover
    PdfReader = None  # type: ignore[assignment]


_HEADING_RE = re.compile(r"^(#{1,3})\s+(.*)$", re.MULTILINE)


def _extract_pdf_text(path: Path) -> str:
    if PdfReader is None:
        raise RuntimeError("pypdf is required to load PDF files from knowledge_base/.")
    reader = PdfReader(str(path))
    pages = [page.extract_text() or "" for page in reader.pages]
    return "\n\n".join(pages)


def _split_markdown_sections(text: str, source_file: str, category: str) -> list[Document]:
    matches = list(_HEADING_RE.finditer(text))
    if not matches:
        return [
            Document(
                page_content=text.strip(),
                metadata={"category": category, "source_file": source_file, "section": "General"},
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
                    },
                )
            )
    return docs


def load_kb_documents(kb_dir: Path, chunk_size: int = 900, chunk_overlap: int = 120) -> list[Document]:
    """Read all supported files under `knowledge_base/<category>/` into chunked Documents."""
    if not kb_dir.exists():
        return []

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n## ", "\n### ", "\n\n", "\n", " "],
    )

    all_docs: list[Document] = []
    for path in sorted(kb_dir.rglob("*")):
        if not path.is_file():
            continue
        suffix = path.suffix.lower()
        if suffix not in {".md", ".txt", ".pdf"}:
            continue

        rel = path.relative_to(kb_dir)
        category = rel.parts[0] if len(rel.parts) > 1 else "general"
        source_file = rel.as_posix()

        if suffix == ".pdf":
            raw_text = _extract_pdf_text(path)
            base_docs = [
                Document(
                    page_content=raw_text.strip(),
                    metadata={"category": category, "source_file": source_file, "section": "PDF"},
                )
            ]
        elif suffix == ".md":
            raw_text = path.read_text(encoding="utf-8", errors="ignore")
            base_docs = _split_markdown_sections(raw_text, source_file, category)
        else:
            raw_text = path.read_text(encoding="utf-8", errors="ignore")
            base_docs = [
                Document(
                    page_content=raw_text.strip(),
                    metadata={"category": category, "source_file": source_file, "section": "Text"},
                )
            ]

        for doc in base_docs:
            if len(doc.page_content) > chunk_size * 1.15:
                split_chunks = splitter.split_documents([doc])
                all_docs.extend(split_chunks)
            elif doc.page_content.strip():
                all_docs.append(doc)

    return all_docs
