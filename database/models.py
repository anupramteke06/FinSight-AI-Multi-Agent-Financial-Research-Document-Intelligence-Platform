
from datetime import datetime, timezone

from sqlalchemy import (
    String,
    Integer,
    Float,
    Text,
    ForeignKey,
    DateTime,
    Index,
    UniqueConstraint,
)

from sqlalchemy.dialects.postgresql import JSONB

from sqlalchemy.orm import (
    DeclarativeBase,
    Mapped,
    mapped_column,
    relationship,
)

from pgvector.sqlalchemy import Vector


# ============================================================
# 1. BASE MODEL
# ============================================================

class Base(DeclarativeBase):
    pass


# ============================================================
# 2. COMPANY TABLE
# ============================================================

class Company(Base):

    __tablename__ = "companies"

    id: Mapped[int] = mapped_column(
        Integer,
        primary_key=True,
        index=True
    )

    ticker: Mapped[str] = mapped_column(
        String(30),
        unique=True,
        nullable=False,
        index=True
    )

    name: Mapped[str] = mapped_column(
        String(255),
        nullable=False
    )

    exchange: Mapped[str | None] = mapped_column(
        String(50),
        nullable=True
    )

    currency: Mapped[str | None] = mapped_column(
        String(10),
        nullable=True
    )

    sector: Mapped[str | None] = mapped_column(
        String(150),
        nullable=True
    )

    industry: Mapped[str | None] = mapped_column(
        String(200),
        nullable=True
    )

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
        nullable=False
    )

    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
        onupdate=lambda: datetime.now(timezone.utc),
        nullable=False
    )

    research_runs: Mapped[list["ResearchRun"]] = relationship(
        back_populates="company",
        cascade="all, delete-orphan"
    )


# ============================================================
# 3. RESEARCH RUN TABLE
# ============================================================

class ResearchRun(Base):

    __tablename__ = "research_runs"

    id: Mapped[int] = mapped_column(
        Integer,
        primary_key=True,
        index=True
    )

    company_id: Mapped[int] = mapped_column(
        ForeignKey("companies.id", ondelete="CASCADE"),
        nullable=False,
        index=True
    )

    query: Mapped[str] = mapped_column(
        String(255),
        nullable=False
    )

    status: Mapped[str] = mapped_column(
        String(30),
        default="completed",
        nullable=False
    )

    data_as_of: Mapped[str | None] = mapped_column(
        String(50),
        nullable=True
    )

    market_snapshot: Mapped[dict] = mapped_column(
        JSONB,
        default=dict,
        nullable=False
    )

    sentiment_score: Mapped[float | None] = mapped_column(
        Float,
        nullable=True
    )

    research_text: Mapped[str | None] = mapped_column(
        Text,
        nullable=True
    )

    market_analysis: Mapped[str | None] = mapped_column(
        Text,
        nullable=True
    )

    fundamental_analysis: Mapped[str | None] = mapped_column(
        Text,
        nullable=True
    )

    risk_analysis: Mapped[str | None] = mapped_column(
        Text,
        nullable=True
    )

    report_text: Mapped[str | None] = mapped_column(
        Text,
        nullable=True
    )

    critic_feedback: Mapped[str | None] = mapped_column(
        Text,
        nullable=True
    )

    duration_seconds: Mapped[float | None] = mapped_column(
        Float,
        nullable=True
    )

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
        nullable=False,
        index=True
    )

    company: Mapped["Company"] = relationship(
        back_populates="research_runs"
    )

    news_articles: Mapped[list["NewsArticle"]] = relationship(
        back_populates="research_run",
        cascade="all, delete-orphan"
    )

    agent_executions: Mapped[list["AgentExecution"]] = relationship(
        back_populates="research_run",
        cascade="all, delete-orphan"
    )


# ============================================================
# 4. NEWS ARTICLES TABLE
# ============================================================

class NewsArticle(Base):

    __tablename__ = "news_articles"

    id: Mapped[int] = mapped_column(
        Integer,
        primary_key=True
    )

    run_id: Mapped[int] = mapped_column(
        ForeignKey("research_runs.id", ondelete="CASCADE"),
        nullable=False,
        index=True
    )

    title: Mapped[str] = mapped_column(
        String(500),
        nullable=False
    )

    url: Mapped[str] = mapped_column(
        Text,
        nullable=False
    )

    published_date: Mapped[str | None] = mapped_column(
        String(100),
        nullable=True
    )

    snippet: Mapped[str | None] = mapped_column(
        Text,
        nullable=True
    )

    sentiment: Mapped[str] = mapped_column(
        String(20),
        default="neutral",
        nullable=False
    )

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
        nullable=False
    )

    research_run: Mapped["ResearchRun"] = relationship(
        back_populates="news_articles"
    )


# ============================================================
# 5. AGENT EXECUTION TABLE
# ============================================================

class AgentExecution(Base):

    __tablename__ = "agent_executions"

    id: Mapped[int] = mapped_column(
        Integer,
        primary_key=True
    )

    run_id: Mapped[int] = mapped_column(
        ForeignKey("research_runs.id", ondelete="CASCADE"),
        nullable=False,
        index=True
    )

    agent_name: Mapped[str] = mapped_column(
        String(100),
        nullable=False
    )

    status: Mapped[str] = mapped_column(
        String(30),
        default="completed",
        nullable=False
    )

    output_text: Mapped[str | None] = mapped_column(
        Text,
        nullable=True
    )

    error_message: Mapped[str | None] = mapped_column(
        Text,
        nullable=True
    )

    duration_seconds: Mapped[float | None] = mapped_column(
        Float,
        nullable=True
    )

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
        nullable=False
    )

    research_run: Mapped["ResearchRun"] = relationship(
        back_populates="agent_executions"
    )


# ============================================================
# 6. FINANCIAL DOCUMENTS TABLE
# ============================================================

class FinancialDocument(Base):

    __tablename__ = "financial_documents"

    id: Mapped[int] = mapped_column(
        Integer,
        primary_key=True
    )

    company_id: Mapped[int | None] = mapped_column(
        ForeignKey("companies.id", ondelete="SET NULL"),
        nullable=True,
        index=True
    )

    filename: Mapped[str] = mapped_column(
        String(500),
        nullable=False
    )

    document_type: Mapped[str | None] = mapped_column(
        String(100),
        nullable=True
    )

    reporting_period: Mapped[str | None] = mapped_column(
        String(100),
        nullable=True
    )

    file_path: Mapped[str | None] = mapped_column(
        Text,
        nullable=True
    )

    # NEW: SHA-256 hash for duplicate detection.
    file_hash: Mapped[str | None] = mapped_column(
        String(64),
        nullable=True
    )

    # NEW: Original PDF size in bytes.
    file_size_bytes: Mapped[int | None] = mapped_column(
        Integer,
        nullable=True
    )

    document_metadata: Mapped[dict] = mapped_column(
        JSONB,
        default=dict,
        nullable=False
    )

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
        nullable=False
    )

    chunks: Mapped[list["DocumentChunk"]] = relationship(
        back_populates="document",
        cascade="all, delete-orphan",
        passive_deletes=True
    )


# ============================================================
# 7. DOCUMENT CHUNKS AND VECTOR EMBEDDINGS
# ============================================================

class DocumentChunk(Base):

    __tablename__ = "document_chunks"

    id: Mapped[int] = mapped_column(
        Integer,
        primary_key=True
    )

    document_id: Mapped[int] = mapped_column(
        ForeignKey("financial_documents.id", ondelete="CASCADE"),
        nullable=False,
        index=True
    )

    chunk_index: Mapped[int] = mapped_column(
        Integer,
        nullable=False
    )

    content: Mapped[str] = mapped_column(
        Text,
        nullable=False
    )

    # BAAI/bge-small-en-v1.5 produces 384-dimensional embeddings.
    embedding: Mapped[list[float] | None] = mapped_column(
        Vector(384),
        nullable=True
    )

    chunk_metadata: Mapped[dict] = mapped_column(
        JSONB,
        default=dict,
        nullable=False
    )

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
        nullable=False
    )

    document: Mapped["FinancialDocument"] = relationship(
        back_populates="chunks"
    )

    __table_args__ = (
        UniqueConstraint(
            "document_id",
            "chunk_index",
            name="uq_document_chunk"
        ),
    )


# ============================================================
# 8. DATABASE INDEXES
# ============================================================

Index(
    "ix_news_run_sentiment",
    NewsArticle.run_id,
    NewsArticle.sentiment
)

Index(
    "ix_agent_run_name",
    AgentExecution.run_id,
    AgentExecution.agent_name
)
