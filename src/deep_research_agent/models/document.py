from __future__ import annotations

from typing import List, Optional

from pydantic import BaseModel


class PaperMetadata(BaseModel):
    paper_id: str
    title: str
    authors: List[str] = []
    year: Optional[int] = None
    venue: Optional[str] = None
    doi: Optional[str] = None
    arxiv_id: Optional[str] = None
    tags: List[str] = []


class PaperChunk(BaseModel):
    paper_id: str
    chunk_id: str
    section: Optional[str] = None
    text: str
    token_count: Optional[int] = None
    page_range: Optional[str] = None
    citations_in_chunk: List[str] = []
    metadata: PaperMetadata

