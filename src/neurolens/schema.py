"""Serializable records shared by ingestion, retrieval, answering, and evaluation."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional


@dataclass
class FigureRecord:
    figure_id: str
    paper_id: str
    image_path: str
    caption: str
    context: str = ""
    ocr_text: str = ""
    ocr_blocks: List[Dict[str, Any]] = field(default_factory=list)
    panels: List[Dict[str, Any]] = field(default_factory=list)
    title: str = ""
    year: Optional[int] = None
    doi: Optional[str] = None
    source_url: Optional[str] = None
    license: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "FigureRecord":
        return cls(**data)


@dataclass
class PaperRecord:
    paper_id: str
    title: str
    year: Optional[int] = None
    doi: Optional[str] = None
    source_url: Optional[str] = None
    license: Optional[str] = None
    figures: List[FigureRecord] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class RetrievedFigure:
    figure: FigureRecord
    score: float
    source: str = "hybrid"  # image | text | hybrid | rerank

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class QARecord:
    qid: str
    question: str
    answer: str
    gold_figure_ids: List[str] = field(default_factory=list)
    answerable: bool = True
    notes: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "QARecord":
        return cls(**data)


@dataclass
class AnswerResult:
    question_id: str
    answer: str
    cited_figure_ids: List[str] = field(default_factory=list)
    evidence_ids: List[str] = field(default_factory=list)
    refused: bool = False
    model: str = ""
    prompt_version: str = ""
    guardrail_flags: List[Dict[str, Any]] = field(default_factory=list)
    latency_ms: Optional[float] = None
    raw: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)
