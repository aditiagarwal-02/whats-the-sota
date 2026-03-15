from __future__ import annotations

from typing import List

from deep_research_agent.models.state import GraphState, PaperSummary


SYNTH_SYSTEM_PROMPT = """
You are an expert research synthesizer.

Given a set of paper summaries and the overall research question, write a
structured literature review that includes:
- Problem definition and scope.
- Taxonomy of methods / models / approaches.
- Datasets and evaluation metrics commonly used.
- Key findings and trends.
- Observed limitations and under-explored areas.

Explicitly highlight at least 3 concrete research gaps or open questions.
Write in clear academic prose suitable for a related work + gaps section.
""".strip()


def _format_summaries_for_prompt(summaries: List[PaperSummary]) -> str:
    parts = []
    for s in summaries:
        md = s.metadata
        header = f"{md.title} ({', '.join(md.authors) if md.authors else 'Unknown authors'}, {md.year or 'n.d.'})"
        parts.append(f"### {header}\n\n{s.summary}")
    return "\n\n".join(parts)


def synthesizer_node(state: GraphState, llm) -> GraphState:
    summaries = state.paper_summaries
    if not summaries:
        state.report_markdown = "# Literature review\n\nNo relevant papers were retrieved."
        return state

    summary_block = _format_summaries_for_prompt(summaries)
    prompt = (
        f"{SYNTH_SYSTEM_PROMPT}\n\n"
        f"Research question:\n{state.query}\n\n"
        f"Paper summaries:\n{summary_block}"
    )
    completion = llm.chat.completions.create(
        model="llama3.1",
        messages=[{"role": "user", "content": prompt}],
        temperature=0.4,
    )
    state.report_markdown = completion.choices[0].message.content or ""
    return state

