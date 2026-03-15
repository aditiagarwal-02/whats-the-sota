from __future__ import annotations

from typing import List

from deep_research_agent.models.state import GraphState, SubTask


PLANNER_SYSTEM_PROMPT = """
You are a research planning agent. Given a high-level research question,
decompose it into 3–7 concrete sub-questions or tasks that a literature
review system should answer using existing papers.

Focus on:
- Clarifying the problem definition and scope.
- Identifying key axes: methods, datasets, evaluation metrics, settings.
- Surfacing where gaps or conflicts are likely (e.g., missing comparisons).

Respond with a numbered list of sub-tasks only, no prose explanation.
""".strip()


def planner_node(state: GraphState, llm) -> GraphState:
    from openai.types.chat import ChatCompletion

    prompt = f"{PLANNER_SYSTEM_PROMPT}\n\nResearch question:\n{state.query}"
    completion: ChatCompletion = llm.chat.completions.create(
        model="llama3.1",
        messages=[{"role": "user", "content": prompt}],
        temperature=0.2,
    )
    content = completion.choices[0].message.content or ""
    lines = [ln.strip() for ln in content.splitlines() if ln.strip()]
    subtasks: List[SubTask] = []
    for idx, line in enumerate(lines):
        # Strip leading numbering like "1." or "1)" if present.
        cleaned = line.lstrip("0123456789. )-")
        subtasks.append(SubTask(id=f"task-{idx}", description=cleaned, status="pending"))

    state.subtasks = subtasks
    return state

