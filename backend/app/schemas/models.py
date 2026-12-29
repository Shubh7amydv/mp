"""
Pydantic schemas and data contracts for EvidenceGuard.
"""
from typing import Literal
from pydantic import BaseModel, Field


class DocumentMetadata(BaseModel):
    document_id: str
    filename: str
    file_type: str
    file_size_bytes: int
    page_count: int | None = None
    chunk_count: int = 0
    content_hash: str
    upload_timestamp: str
    status: Literal["processing", "indexed", "failed"] = "processing"
    error_message: str | None = None


class ChunkMetadata(BaseModel):
    chunk_id: str
    document_id: str
    document_name: str
    text: str
    page_number: int | None = None
    section_title: str | None = None
    chunk_index: int
    character_start: int
    character_end: int
    content_hash: str


class EvidenceRecord(BaseModel):
    evidence_id: str = Field(description="Structured reference identifier like E1, E2")
    document_id: str
    document_name: str
    chunk_id: str
    page_number: int | None = None
    section_title: str | None = None
    text: str
    retrieval_score: float = Field(description="Raw or normalized similarity score")


class ClaimItem(BaseModel):
    claim_id: str = Field(description="Structured claim identifier like C1, C2")
    claim_text: str
    label: Literal["SUPPORTED", "CONTRADICTED", "INSUFFICIENT_EVIDENCE"]
    evidence_ids: list[str] = Field(default_factory=list)
    verifier_method: str = Field(default="nli", description="nli | fallback | hybrid")
    verifier_score: float | None = None
    explanation: str
    requires_review: bool = False


class LatencyBreakdown(BaseModel):
    retrieval_ms: float = 0.0
    generation_ms: float = 0.0
    verification_ms: float = 0.0
    total_ms: float = 0.0


class AbstentionInfo(BaseModel):
    is_abstained: bool = False
    reason: str | None = None
    policy_triggered: str | None = None  # "retrieval_failure" | "contradiction_detected" | "low_support_ratio" | None


class QueryRequest(BaseModel):
    question: str = Field(min_length=2, max_length=1000)
    top_k: int = Field(default=5, ge=1, le=20)
    verification_enabled: bool = True
    abstention_enabled: bool = True
    provider: Literal["extractive", "ollama", "openai"] | None = None


class QueryResponse(BaseModel):
    question: str
    answer: str
    claims: list[ClaimItem] = Field(default_factory=list)
    evidence: list[EvidenceRecord] = Field(default_factory=list)
    abstention: AbstentionInfo = Field(default_factory=AbstentionInfo)
    warnings: list[str] = Field(default_factory=list)
    generation_mode: str
    verifier_mode: str
    latency: LatencyBreakdown = Field(default_factory=LatencyBreakdown)


class HealthResponse(BaseModel):
    status: str = "healthy"
    version: str
    environment: str
    embedding_model: str
    generation_provider: str
    verifier_mode: str
    indexed_documents_count: int
    indexed_chunks_count: int
    storage_size_bytes: int


class BaselineComparisonResponse(BaseModel):
    question: str
    baseline_answer: str
    verified_answer: str
    claims: list[ClaimItem] = Field(default_factory=list)
    evidence: list[EvidenceRecord] = Field(default_factory=list)
    abstention: AbstentionInfo
    warnings: list[str] = Field(default_factory=list)
    baseline_latency_ms: float
    verified_latency_ms: float
