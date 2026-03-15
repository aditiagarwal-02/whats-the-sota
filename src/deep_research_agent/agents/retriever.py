from __future__ import annotations

from typing import List

from deep_research_agent.models.state import GraphState
from deep_research_agent.vectorstore.chroma_store import ChromaStore


def retriever_node(state: GraphState, store: ChromaStore, k: int = 20) -> GraphState:
    """
    Uses the first few subtasks plus the main query to retrieve relevant chunks.
    """
    queries: List[str] = [state.query]
    for st in state.subtasks[:3]:
        queries.append(st.description)

    gathered = []
    for q in queries:
        hits = store.similarity_search(q, k=k)
        for h in hits:
            h_with_query = {**h, "query": q}
            gathered.append(h_with_query)

    state.retrieved_chunks = gathered
    return state

