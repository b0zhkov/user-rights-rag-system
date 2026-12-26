"""Core persistence model for documents, versions, provisions, and chunks."""

from __future__ import annotations

import uuid
from datetime import date, datetime
from typing import Any

from pgvector.sqlalchemy import Vector
from sqlalchemy import (
    Boolean,
    CheckConstraint,
    Date,
    DateTime,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    UniqueConstraint,
    func,
    text,
)
from sqlalchemy.dialects.postgresql import ARRAY, JSONB, TSVECTOR, UUID
from sqlalchemy.orm import Mapped, mapped_column, relationship

from rights_rag.constants import EMBEDDING_DIMENSIONS
from rights_rag.db.base import Base


class Document(Base):
    __tablename__ = "documents"
    __table_args__ = (
        CheckConstraint("jurisdiction IN ('EU', 'BG')", name="ck_documents_jurisdiction"),
        CheckConstraint(
            "document_type IN ('regulation', 'directive', 'law', 'code')",
            name="ck_documents_type",
        ),
    )

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    slug: Mapped[str] = mapped_column(String(80), unique=True, nullable=False)
    jurisdiction: Mapped[str] = mapped_column(String(2), nullable=False)
    document_type: Mapped[str] = mapped_column(String(32), nullable=False)
    celex: Mapped[str | None] = mapped_column(String(32), unique=True)
    title_bg: Mapped[str] = mapped_column(Text, nullable=False)
    title_en: Mapped[str | None] = mapped_column(Text)
    domains: Mapped[list[str]] = mapped_column(ARRAY(String(32)), nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )

    versions: Mapped[list[DocumentVersion]] = relationship(back_populates="document")


class DocumentVersion(Base):
    __tablename__ = "document_versions"
    __table_args__ = (
        UniqueConstraint(
            "document_id",
            "version_label",
            "language",
            name="uq_document_versions_label_lang",
        ),
        CheckConstraint("language IN ('bg', 'en')", name="ck_document_versions_language"),
        Index("ix_document_versions_in_force", "document_id", "is_in_force"),
    )

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    document_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("documents.id", ondelete="CASCADE"), nullable=False
    )
    version_label: Mapped[str] = mapped_column(String(64), nullable=False)
    language: Mapped[str] = mapped_column(String(2), nullable=False)
    valid_from: Mapped[date | None] = mapped_column(Date)
    valid_to: Mapped[date | None] = mapped_column(Date)
    is_in_force: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True)
    applies_from_note: Mapped[str | None] = mapped_column(Text)
    source_url: Mapped[str] = mapped_column(Text, nullable=False)
    retrieved_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    sha256: Mapped[str] = mapped_column(String(64), nullable=False)
    content_format: Mapped[str | None] = mapped_column(String(32))
    storage_path: Mapped[str | None] = mapped_column(Text)

    document: Mapped[Document] = relationship(back_populates="versions")
    provisions: Mapped[list[Provision]] = relationship(back_populates="version")


class Provision(Base):
    __tablename__ = "provisions"
    __table_args__ = (
        CheckConstraint("language IN ('bg', 'en')", name="ck_provisions_language"),
        CheckConstraint(
            "level IN ('chapter', 'section', 'article', 'paragraph', 'point', 'letter')",
            name="ck_provisions_level",
        ),
        CheckConstraint(
            "subdivision_kind IS NULL OR subdivision_kind IN "
            "('alineya', 'paragraph', 'point', 'letter')",
            name="ck_provisions_subdivision_kind",
        ),
        Index("ix_provisions_version_level", "version_id", "level"),
        Index("ix_provisions_parent", "parent_id"),
    )

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    version_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("document_versions.id", ondelete="CASCADE"), nullable=False
    )
    language: Mapped[str] = mapped_column(String(2), nullable=False)
    level: Mapped[str] = mapped_column(String(16), nullable=False)
    number: Mapped[str | None] = mapped_column(String(32))
    label_display: Mapped[str] = mapped_column(String(128), nullable=False)
    parent_id: Mapped[uuid.UUID | None] = mapped_column(
        UUID(as_uuid=True), ForeignKey("provisions.id", ondelete="CASCADE")
    )
    heading: Mapped[str | None] = mapped_column(Text)
    text: Mapped[str] = mapped_column(Text, nullable=False)
    amendment_notes: Mapped[str | None] = mapped_column(Text)
    subdivision_kind: Mapped[str | None] = mapped_column(String(16))
    ordinal: Mapped[int] = mapped_column(Integer, nullable=False, default=0)

    version: Mapped[DocumentVersion] = relationship(back_populates="provisions")
    parent: Mapped[Provision | None] = relationship(remote_side="Provision.id")
    chunks: Mapped[list[Chunk]] = relationship(
        back_populates="provision",
        foreign_keys="Chunk.provision_id",
    )


class ProvisionReference(Base):
    __tablename__ = "provision_references"
    __table_args__ = (Index("ix_provision_references_from", "from_provision_id"),)

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    from_provision_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("provisions.id", ondelete="CASCADE"), nullable=False
    )
    to_document_id: Mapped[uuid.UUID | None] = mapped_column(
        UUID(as_uuid=True), ForeignKey("documents.id", ondelete="SET NULL")
    )
    to_label: Mapped[str] = mapped_column(String(128), nullable=False)
    resolved_id: Mapped[uuid.UUID | None] = mapped_column(
        UUID(as_uuid=True), ForeignKey("provisions.id", ondelete="SET NULL")
    )


class EuBgMapping(Base):
    __tablename__ = "eu_bg_mappings"
    __table_args__ = (
        CheckConstraint(
            "relation IN ('transposes', 'supplements', 'designates_authority')",
            name="ck_eu_bg_mappings_relation",
        ),
        UniqueConstraint(
            "eu_provision_id",
            "bg_provision_id",
            "relation",
            name="uq_eu_bg_mappings_pair_relation",
        ),
    )

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    eu_provision_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("provisions.id", ondelete="CASCADE"), nullable=False
    )
    bg_provision_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("provisions.id", ondelete="CASCADE"), nullable=False
    )
    relation: Mapped[str] = mapped_column(String(32), nullable=False)
    notes: Mapped[str | None] = mapped_column(Text)


class Chunk(Base):
    __tablename__ = "chunks"
    __table_args__ = (
        CheckConstraint("language IN ('bg', 'en')", name="ck_chunks_language"),
        Index("ix_chunks_provision", "provision_id"),
        Index("ix_chunks_parent_article", "parent_article_id"),
        Index(
            "ix_chunks_embedding_hnsw",
            "embedding",
            postgresql_using="hnsw",
            postgresql_ops={"embedding": "vector_cosine_ops"},
            postgresql_where=text("embedding IS NOT NULL"),
        ),
        Index("ix_chunks_fts", "fts_vector", postgresql_using="gin"),
    )

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    provision_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("provisions.id", ondelete="CASCADE"), nullable=False
    )
    parent_article_id: Mapped[uuid.UUID | None] = mapped_column(
        UUID(as_uuid=True), ForeignKey("provisions.id", ondelete="SET NULL")
    )
    language: Mapped[str] = mapped_column(String(2), nullable=False)
    text_for_embedding: Mapped[str] = mapped_column(Text, nullable=False)
    text_for_lexical: Mapped[str] = mapped_column(Text, nullable=False)
    embedding: Mapped[list[float] | None] = mapped_column(Vector(EMBEDDING_DIMENSIONS))
    embedding_model: Mapped[str] = mapped_column(String(64), nullable=False, default="BAAI/bge-m3")
    fts_vector: Mapped[Any | None] = mapped_column(TSVECTOR)
    fts_metadata: Mapped[dict[str, Any]] = mapped_column(
        JSONB, nullable=False, server_default=text("'{}'::jsonb")
    )

    provision: Mapped[Provision] = relationship(
        back_populates="chunks", foreign_keys=[provision_id]
    )
