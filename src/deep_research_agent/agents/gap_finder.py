from __future__ import annotations

from deep_research_agent.models.state import GraphState


GAP_FINDER_SYSTEM_PROMPT = """
You are a research gap identification agent.

Given:
- The overall research question.
- Any descriptions of conflicts or limitations found so far.

Infer 3–7 specific, actionable research gaps or open questions.
Make each gap concrete (datasets, settings, populations, ablations, etc.).
Return a numbered list only.
""".strip()


def gap_finder_node(state: GraphState, llm) -> GraphState:
    conflicts_text = "\n\n".join(state.gaps) if state.gaps else "No conflicts explicitly detected."
    prompt = (
        f"{GAP_FINDER_SYSTEM_PROMPT}\n\n"
        f"Research question:\n{state.query}\n\n"
        f"Conflicts and limitations so far:\n{conflicts_text}"
    )
    completion = llm.chat.completions.create(
        model="llama3.1",
        messages=[{"role": "user", "content": prompt}],
        temperature=0.4,
    )
    content = completion.choices[0].message.content or ""
    state.gaps.append(content)
    return state

