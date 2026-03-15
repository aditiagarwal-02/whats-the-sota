from __future__ import annotations

from typing import Any, Dict, List, Optional

from pydantic import BaseModel

from deep_research_agent.models.document import PaperMetadata


class SubTask(BaseModel):
    id: str
    description: str
    status: str = "pending"


class PaperSummary(BaseModel):
    paper_id: str
    metadata: PaperMetadata
    summary: str
    key_claims: List[str] = []
    methods: List[str] = []
    datasets: List[str] = []
    metrics: List[str] = []


class GraphState(BaseModel):
    query: str
    persona: str = "default"
    time_horizon: Optional[str] = None
    subtasks: List[SubTask] = []
    retrieved_chunks: List[Dict[str, Any]] = []
    paper_summaries: List[PaperSummary] = []
    gaps: List[str] = []
    report_markdown: Optional[str] = None
    iteration: int = 0
    max_iterations: int = 3
    halt_reason: Optional[str] = None

