"""Pydantic schemas for the 13-agent LangGraph orchestrator and Nanvi AI Assistant."""
from typing import Any, Literal, Optional
from pydantic import BaseModel, Field


class Evidence(BaseModel):
    claim: str
    source: str
    # extracted = found in folder/project document | verified = checked vs approved rule
    # inferred = suggested by LLM | mock = illustrative reference provenance
    status: Literal["extracted", "verified", "inferred", "mock"] = "inferred"


class AgentResult(BaseModel):
    agent_id: str = ""
    status: Literal[
        "completed", "mock", "not_applicable", "insufficient_data",
        "needs_review", "failed", "skipped"
    ] = "completed"
    output: dict = Field(default_factory=dict)
    evidence: list[Evidence] = Field(default_factory=list)
    assumptions: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    confidence: float = Field(default=0.0, ge=0, le=1)
    requires_human_review: bool = False
    model_used: str = ""
    execution_time_ms: int = 0


class Doc(BaseModel):
    name: str
    text: str = ""
    content_base64: str = ""
    document_id: str = ""
    ingestion: dict = Field(default_factory=dict)
    pages: list[dict] = Field(default_factory=list)
    engineering_records: list[dict] = Field(default_factory=list)


class AnalyzeRequest(BaseModel):
    query: str
    folder_id: str = ""
    folder_name: str = ""
    session_id: str = ""
    project_id: str = ""
    documents: list[Doc] = Field(default_factory=list)


class QuotationRequest(AnalyzeRequest):
    customer_name: str = ""
    customer_email: str = ""
    quantity: int | None = Field(default=None, gt=0)
    drawing_reference: str = ""
    include_report: bool = False


class AssistantChatRequest(BaseModel):
    question: str = ""
    query: str = ""
    session_id: str = ""
    confirm_modification_id: str | None = None
    cancel_modification_id: str | None = None

    def effective_query(self) -> str:
        return (self.question or self.query or "").strip()


class ModificationConfirmBody(BaseModel):
    confirmed_by: str = "engineer"
