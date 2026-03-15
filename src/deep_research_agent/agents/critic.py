from __future__ import annotations

from deep_research_agent.models.state import GraphState


CRITIC_SYSTEM_PROMPT = """
You are a supervising critic for an autonomous literature review agent.

Given the draft literature review and list of gaps, decide whether:
- The answer is sufficiently supported by the evidence, OR
- More targeted searching is needed to resolve important conflicts or fill gaps.

Respond in the following JSON format:
{"decision": "good_enough" | "needs_research", "follow_up_queries": [<strings>]}
""".strip()


def critic_node(state: GraphState, llm) -> GraphState:
    report = state.report_markdown or ""
    gaps_text = "\n\n".join(state.gaps) if state.gaps else "No explicit gaps list."
    prompt = (
        f"{CRITIC_SYSTEM_PROMPT}\n\n"
        f"Draft report:\n{report}\n\n"
        f"Current gaps:\n{gaps_text}"
    )
    completion = llm.chat.completions.create(
        model="llama3.1",
        messages=[{"role": "user", "content": prompt}],
        temperature=0.0,
    )
    content = completion.choices[0].message.content or ""

    # Very lightweight parsing to avoid strict JSON dependency here.
    decision = "good_enough"
    if "needs_research" in content:
        decision = "needs_research"

    state.iteration += 1
    if decision == "needs_research" and state.iteration < state.max_iterations:
        state.halt_reason = "needs_research"
    else:
        state.halt_reason = "good_enough"
    return state

