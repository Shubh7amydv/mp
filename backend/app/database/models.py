"""
SQLAlchemy ORM models for EvidenceGuard persistence.
"""
from datetime import datetime, timezone
from sqlalchemy import (
    Column,
    String,
    Integer,
    Float,
    Boolean,
    Text,
    DateTime,
    ForeignKey,
    Index,
)
from sqlalchemy.orm import declarative_base, relationship

Base = declarative_base()


class DocumentModel(Base):
    __tablename__ = "documents"

    id = Column(String(64), primary_key=True)
    filename = Column(String(255), nullable=False)
    file_type = Column(String(32), nullable=False)
    file_size_bytes = Column(Integer, nullable=False)
    page_count = Column(Integer, nullable=True)
    chunk_count = Column(Integer, default=0, nullable=False)
    content_hash = Column(String(64), nullable=False, index=True)
    upload_timestamp = Column(DateTime, default=lambda: datetime.now(timezone.utc), nullable=False)
    status = Column(String(32), default="processing", nullable=False)
    error_message = Column(Text, nullable=True)

    chunks = relationship("ChunkModel", back_populates="document", cascade="all, delete-orphan")


class ChunkModel(Base):
    __tablename__ = "chunks"

    id = Column(String(128), primary_key=True)
    document_id = Column(String(64), ForeignKey("documents.id", ondelete="CASCADE"), nullable=False, index=True)
    document_name = Column(String(255), nullable=False)
    text = Column(Text, nullable=False)
    page_number = Column(Integer, nullable=True)
    section_title = Column(String(255), nullable=True)
    chunk_index = Column(Integer, nullable=False)
    character_start = Column(Integer, nullable=False)
    character_end = Column(Integer, nullable=False)
    content_hash = Column(String(64), nullable=False)

    document = relationship("DocumentModel", back_populates="chunks")


class QueryAuditModel(Base):
    __tablename__ = "query_audits"

    id = Column(String(64), primary_key=True)
    timestamp = Column(DateTime, default=lambda: datetime.now(timezone.utc), nullable=False)
    question = Column(Text, nullable=False)
    answer = Column(Text, nullable=False)
    claims_json = Column(Text, nullable=True)
    evidence_json = Column(Text, nullable=True)
    is_abstained = Column(Boolean, default=False, nullable=False)
    abstention_reason = Column(Text, nullable=True)
    generation_mode = Column(String(64), nullable=False)
    verifier_mode = Column(String(64), nullable=False)
    total_latency_ms = Column(Float, default=0.0, nullable=False)
