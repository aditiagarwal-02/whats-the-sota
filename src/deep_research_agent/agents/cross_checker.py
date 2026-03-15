from __future__ import annotations

from typing import List

from deep_research_agent.models.state import GraphState, PaperSummary


CROSS_CHECK_SYSTEM_PROMPT = """
You are a critical reviewer comparing research findings.

Given multiple paper summaries addressing a similar question, identify:
- Any conflicting results or conclusions.
- Possible reasons for disagreement (datasets, metrics, populations, setups).
- Whether more evidence is needed and what kind.

Output:
- A bullet list of conflicts (paper references + short description).
- A bullet list of follow-up questions / searches that would help resolve them.
""".strip()


def _format_for_cross_check(papers: List[PaperSummary]) -> str:
    parts = []
    for p in papers:
        md = p.metadata
        header = f"{md.paper_id}: {md.title} ({md.year or 'n.d.'})"
        parts.append(f"### {header}\n\n{p.summary}")
    return "\n\n".join(parts)


def cross_checker_node(state: GraphState, llm) -> GraphState:
    if not state.paper_summaries:
        return state

    block = _format_for_cross_check(state.paper_summaries)
    prompt = (
        f"{CROSS_CHECK_SYSTEM_PROMPT}\n\n"
        f"Overall research question:\n{state.query}\n\n"
        f"Paper summaries:\n{block}"
    )
    completion = llm.chat.completions.create(
        model="llama3.1",
        messages=[{"role": "user", "content": prompt}],
        temperature=0.3,
    )
    text = completion.choices[0].message.content or ""
    # For now, store raw text in gaps as a rough conflict description.
    state.gaps.append(text)
    return state

