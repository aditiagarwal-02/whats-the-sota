from __future__ import annotations

from pathlib import Path
from typing import Dict, Iterable, List

import tiktoken

from deep_research_agent.models.document import PaperChunk, PaperMetadata


def _get_encoder() -> tiktoken.Encoding:
    # Use a common encoding; you can change this based on your LLM.
    return tiktoken.get_encoding("cl100k_base")


def count_tokens(text: str) -> int:
    enc = _get_encoder()
    return len(enc.encode(text))


def chunk_section(
    paper_id: str,
    section_name: str,
    text: str,
    metadata: PaperMetadata,
    max_tokens: int = 800,
    overlap: int = 200,
) -> List[PaperChunk]:
    enc = _get_encoder()
    tokens = enc.encode(text)
    chunks: List[PaperChunk] = []
    start = 0
    idx = 0
    while start < len(tokens):
        end = min(start + max_tokens, len(tokens))
        chunk_tokens = tokens[start:end]
        chunk_text = enc.decode(chunk_tokens)
        chunk_id = f"{paper_id}-{section_name}-{idx}"
        chunks.append(
            PaperChunk(
                paper_id=paper_id,
                chunk_id=chunk_id,
                section=section_name,
                text=chunk_text,
                token_count=len(chunk_tokens),
                page_range=None,
                citations_in_chunk=[],
                metadata=metadata,
            )
        )
        idx += 1
        if end == len(tokens):
            break
        start = max(0, end - overlap)
    return chunks


def chunk_sections(
    paper_id: str,
    sections: Dict[str, str],
    metadata: PaperMetadata,
    max_tokens: int = 800,
    overlap: int = 200,
) -> List[PaperChunk]:
    all_chunks: List[PaperChunk] = []
    for section_name, text in sections.items():
        if not text.strip():
            continue
        all_chunks.extend(
            chunk_section(
                paper_id=paper_id,
                section_name=section_name,
                text=text,
                metadata=metadata,
                max_tokens=max_tokens,
                overlap=overlap,
            )
        )
    return all_chunks


def save_chunks_jsonl(chunks: Iterable[PaperChunk], output_path: Path) -> None:
    import json

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        for ch in chunks:
            f.write(json.dumps(ch.model_dump(), ensure_ascii=False) + "\n")

