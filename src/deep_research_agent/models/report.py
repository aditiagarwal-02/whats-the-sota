from __future__ import annotations

from typing import List, Optional

from pydantic import BaseModel


class GapItem(BaseModel):
    id: str
    description: str
    rationale: Optional[str] = None


class SoTAReport(BaseModel):
    question: str
    scope: Optional[str] = None
    methods_taxonomy: str
    datasets_and_metrics: str
    key_findings: str
    conflicts_and_resolutions: Optional[str] = None
    gaps: List[GapItem] = []
    suggested_directions: Optional[str] = None
    raw_markdown: Optional[str] = None

