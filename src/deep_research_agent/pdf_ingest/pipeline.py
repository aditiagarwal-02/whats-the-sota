from __future__ import annotations

from pathlib import Path
from typing import Iterable

from deep_research_agent.models.document import PaperMetadata
from deep_research_agent.pdf_ingest.chunker import chunk_sections
from deep_research_agent.pdf_ingest.markdown_cleaner import clean_markdown_file
from deep_research_agent.pdf_ingest.simple_pdf_extractor import batch_extract_text
from deep_research_agent.vectorstore.chroma_store import ChromaStore


def _default_metadata(paper_id: str) -> PaperMetadata:
    """
    Fallback metadata when we do not have rich info from Marker.
    """
    return PaperMetadata(
        paper_id=paper_id,
        title=paper_id,
        authors=[],
        year=None,
        venue=None,
        doi=None,
        arxiv_id=None,
    )


def ingest_pdfs_to_chroma(
    pdf_dir: Path,
    markdown_dir: Path,
    index_dir: Path,
    collection_name: str = "papers",
) -> None:
    """
    High-level ingestion: PDFs -> simple PDF text extraction -> cleaned sections -> chunks -> Chroma.

    This path does NOT depend on Marker and works on Python 3.9, but the
    fidelity (tables, formulas, layout) is lower than Marker.
    """
    # Convert PDFs to plain-text markdown files.
    md_paths: Iterable[Path] = batch_extract_text(pdf_dir=pdf_dir, markdown_dir=markdown_dir)
    store = ChromaStore(persist_directory=index_dir, collection_name=collection_name)

    for md_path in md_paths:
        paper_id = md_path.stem
        sections = clean_markdown_file(md_path)
        metadata = _default_metadata(paper_id)
        chunks = chunk_sections(paper_id=paper_id, sections=sections, metadata=metadata)
        store.upsert_chunks(chunks)

