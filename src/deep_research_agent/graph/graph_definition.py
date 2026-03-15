from __future__ import annotations

from pathlib import Path

from langgraph.graph import END, StateGraph

from deep_research_agent.agents.analyst import analyst_node
from deep_research_agent.agents.critic import critic_node
from deep_research_agent.agents.cross_checker import cross_checker_node
from deep_research_agent.agents.gap_finder import gap_finder_node
from deep_research_agent.agents.planner import planner_node
from deep_research_agent.agents.retriever import retriever_node
from deep_research_agent.agents.synthesizer import synthesizer_node
from deep_research_agent.config import LLMConfig, create_llm_client
from deep_research_agent.models.state import GraphState
from deep_research_agent.vectorstore.chroma_store import ChromaStore


def build_core_graph(
    index_dir: Path,
    collection_name: str = "papers",
) -> StateGraph:
    """
    Build LangGraph with Planner -> Retriever -> Analyst -> CrossChecker -> GapFinder -> Synthesizer
    plus a simple critic-controlled self-correction loop.
    """
    llm_client = create_llm_client(LLMConfig())
    store = ChromaStore(persist_directory=index_dir, collection_name=collection_name)

    def planner_step(state: GraphState) -> GraphState:
        return planner_node(state, llm_client)

    def retriever_step(state: GraphState) -> GraphState:
        return retriever_node(state, store)

    def analyst_step(state: GraphState) -> GraphState:
        return analyst_node(state, llm_client)

    def cross_checker_step(state: GraphState) -> GraphState:
        return cross_checker_node(state, llm_client)

    def gap_finder_step(state: GraphState) -> GraphState:
        return gap_finder_node(state, llm_client)

    def synthesizer_step(state: GraphState) -> GraphState:
        return synthesizer_node(state, llm_client)

    def critic_step(state: GraphState) -> GraphState:
        return critic_node(state, llm_client)

    graph = StateGraph(GraphState)
    graph.add_node("planner", planner_step)
    graph.add_node("retriever", retriever_step)
    graph.add_node("analyst", analyst_step)
    graph.add_node("cross_checker", cross_checker_step)
    graph.add_node("gap_finder", gap_finder_step)
    graph.add_node("synthesizer", synthesizer_step)
    graph.add_node("critic", critic_step)

    graph.set_entry_point("planner")
    graph.add_edge("planner", "retriever")
    graph.add_edge("retriever", "analyst")
    graph.add_edge("analyst", "cross_checker")
    graph.add_edge("cross_checker", "gap_finder")
    graph.add_edge("gap_finder", "synthesizer")
    graph.add_edge("synthesizer", "critic")

    # Simple self-correction loop: if critic marks needs_research
    # the graph library user can inspect state.halt_reason and
    # decide whether to re-run from retriever with updated query.
    graph.add_edge("critic", END)

    return graph


