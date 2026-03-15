from __future__ import annotations

from collections import defaultdict
from typing import Dict, List

from deep_research_agent.models.document import PaperMetadata
from deep_research_agent.models.state import GraphState, PaperSummary


ANALYST_SYSTEM_PROMPT = """
You are a meticulous research analyst.

Given excerpts from one paper and the overall research question, produce a concise,
structured summary focused on:
- Main problem and contribution.
- Methods / models / algorithms.
- Datasets and evaluation setup.
- Key quantitative or qualitative findings.
- Limitations mentioned by the authors.

Keep the summary under ~250 words and use bullet points where appropriate.
""".strip()


def _summarize_paper_chunks(llm, question: str, paper_id: str, chunks: List[str]) -> str:
    joined = "\n\n".join(chunks[:8])
    prompt = (
        f"{ANALYST_SYSTEM_PROMPT}\n\n"
        f"Overall research question:\n{question}\n\n"
        f"Excerpts from paper {paper_id}:\n{joined}"
    )
    completion = llm.chat.completions.create(
        model="llama3.1",
        messages=[{"role": "user", "content": prompt}],
        temperature=0.2,
    )
    return completion.choices[0].message.content or ""


def analyst_node(state: GraphState, llm) -> GraphState:
    """
    Group retrieved chunks by paper_id and summarize each paper.
    """
    by_paper: Dict[str, List[str]] = defaultdict(list)
    meta_by_paper: Dict[str, PaperMetadata] = {}
    for item in state.retrieved_chunks:
        meta = item.get("metadata") or {}
        paper_id = meta.get("paper_id") or meta.get("id") or "unknown"
        text = item.get("document") or ""
        by_paper[paper_id].append(text)
        if paper_id not in meta_by_paper:
            meta_by_paper[paper_id] = PaperMetadata(
                paper_id=paper_id,
                title=meta.get("title") or paper_id,
                authors=(meta.get("authors") or "").split(", ") if meta.get("authors") else [],
                year=meta.get("year"),
                venue=meta.get("venue"),
            )

    summaries: List[PaperSummary] = []
    for pid, chunks in by_paper.items():
        summary_text = _summarize_paper_chunks(llm, state.query, pid, chunks)
        summaries.append(
            PaperSummary(
                paper_id=pid,
                metadata=meta_by_paper[pid],
                summary=summary_text,
            )
        )

    state.paper_summaries = summaries
    return state

