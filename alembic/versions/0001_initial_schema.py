"""Initial documents, versions, provisions, references, mappings, and chunks.

Revision ID: 0001_initial_schema
Revises:
Create Date: 2026-12-26
"""

from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op
from pgvector.sqlalchemy import Vector
from sqlalchemy.dialects import postgresql

revision: str = "0001_initial_schema"
down_revision: Union[str, None] = None
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.execute("CREATE EXTENSION IF NOT EXISTS vector")

    op.create_table(
        "documents",
        sa.Column("id", postgresql.UUID(as_uuid=True), primary_key=True),
        sa.Column("slug", sa.String(length=80), nullable=False),
        sa.Column("jurisdiction", sa.String(length=2), nullable=False),
        sa.Column("document_type", sa.String(length=32), nullable=False),
        sa.Column("celex", sa.String(length=32), nullable=True),
        sa.Column("title_bg", sa.Text(), nullable=False),
        sa.Column("title_en", sa.Text(), nullable=True),
        sa.Column("domains", postgresql.ARRAY(sa.String(length=32)), nullable=False),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.CheckConstraint("jurisdiction IN ('EU', 'BG')", name="ck_documents_jurisdiction"),
        sa.CheckConstraint(
            "document_type IN ('regulation', 'directive', 'law', 'code')",
            name="ck_documents_type",
        ),
        sa.UniqueConstraint("slug"),
        sa.UniqueConstraint("celex"),
    )

    op.create_table(
        "document_versions",
        sa.Column("id", postgresql.UUID(as_uuid=True), primary_key=True),
        sa.Column("document_id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("version_label", sa.String(length=64), nullable=False),
        sa.Column("language", sa.String(length=2), nullable=False),
        sa.Column("valid_from", sa.Date(), nullable=True),
        sa.Column("valid_to", sa.Date(), nullable=True),
        sa.Column("is_in_force", sa.Boolean(), nullable=False),
        sa.Column("applies_from_note", sa.Text(), nullable=True),
        sa.Column("source_url", sa.Text(), nullable=False),
        sa.Column("retrieved_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("sha256", sa.String(length=64), nullable=False),
        sa.Column("content_format", sa.String(length=32), nullable=True),
        sa.Column("storage_path", sa.Text(), nullable=True),
        sa.CheckConstraint("language IN ('bg', 'en')", name="ck_document_versions_language"),
        sa.ForeignKeyConstraint(["document_id"], ["documents.id"], ondelete="CASCADE"),
        sa.UniqueConstraint(
            "document_id",
            "version_label",
            "language",
            name="uq_document_versions_label_lang",
        ),
    )
    op.create_index(
        "ix_document_versions_in_force",
        "document_versions",
        ["document_id", "is_in_force"],
    )

    op.create_table(
        "provisions",
        sa.Column("id", postgresql.UUID(as_uuid=True), primary_key=True),
        sa.Column("version_id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("language", sa.String(length=2), nullable=False),
        sa.Column("level", sa.String(length=16), nullable=False),
        sa.Column("number", sa.String(length=32), nullable=True),
        sa.Column("label_display", sa.String(length=128), nullable=False),
        sa.Column("parent_id", postgresql.UUID(as_uuid=True), nullable=True),
        sa.Column("heading", sa.Text(), nullable=True),
        sa.Column("text", sa.Text(), nullable=False),
        sa.Column("amendment_notes", sa.Text(), nullable=True),
        sa.Column("subdivision_kind", sa.String(length=16), nullable=True),
        sa.Column("ordinal", sa.Integer(), nullable=False),
        sa.CheckConstraint("language IN ('bg', 'en')", name="ck_provisions_language"),
        sa.CheckConstraint(
            "level IN ('chapter', 'section', 'article', 'paragraph', 'point', 'letter')",
            name="ck_provisions_level",
        ),
        sa.CheckConstraint(
            "subdivision_kind IS NULL OR subdivision_kind IN ('alineya', 'paragraph', 'point', 'letter')",
            name="ck_provisions_subdivision_kind",
        ),
        sa.ForeignKeyConstraint(["parent_id"], ["provisions.id"], ondelete="CASCADE"),
        sa.ForeignKeyConstraint(["version_id"], ["document_versions.id"], ondelete="CASCADE"),
    )
    op.create_index("ix_provisions_version_level", "provisions", ["version_id", "level"])
    op.create_index("ix_provisions_parent", "provisions", ["parent_id"])

    op.create_table(
        "provision_references",
        sa.Column("id", postgresql.UUID(as_uuid=True), primary_key=True),
        sa.Column("from_provision_id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("to_document_id", postgresql.UUID(as_uuid=True), nullable=True),
        sa.Column("to_label", sa.String(length=128), nullable=False),
        sa.Column("resolved_id", postgresql.UUID(as_uuid=True), nullable=True),
        sa.ForeignKeyConstraint(["from_provision_id"], ["provisions.id"], ondelete="CASCADE"),
        sa.ForeignKeyConstraint(["resolved_id"], ["provisions.id"], ondelete="SET NULL"),
        sa.ForeignKeyConstraint(["to_document_id"], ["documents.id"], ondelete="SET NULL"),
    )
    op.create_index("ix_provision_references_from", "provision_references", ["from_provision_id"])

    op.create_table(
        "eu_bg_mappings",
        sa.Column("id", postgresql.UUID(as_uuid=True), primary_key=True),
        sa.Column("eu_provision_id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("bg_provision_id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("relation", sa.String(length=32), nullable=False),
        sa.Column("notes", sa.Text(), nullable=True),
        sa.CheckConstraint(
            "relation IN ('transposes', 'supplements', 'designates_authority')",
            name="ck_eu_bg_mappings_relation",
        ),
        sa.ForeignKeyConstraint(["bg_provision_id"], ["provisions.id"], ondelete="CASCADE"),
        sa.ForeignKeyConstraint(["eu_provision_id"], ["provisions.id"], ondelete="CASCADE"),
        sa.UniqueConstraint(
            "eu_provision_id",
            "bg_provision_id",
            "relation",
            name="uq_eu_bg_mappings_pair_relation",
        ),
    )

    op.create_table(
        "chunks",
        sa.Column("id", postgresql.UUID(as_uuid=True), primary_key=True),
        sa.Column("provision_id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("parent_article_id", postgresql.UUID(as_uuid=True), nullable=True),
        sa.Column("language", sa.String(length=2), nullable=False),
        sa.Column("text_for_embedding", sa.Text(), nullable=False),
        sa.Column("text_for_lexical", sa.Text(), nullable=False),
        sa.Column("embedding", Vector(1024), nullable=True),
        sa.Column("embedding_model", sa.String(length=64), nullable=False),
        sa.Column("fts_vector", postgresql.TSVECTOR(), nullable=True),
        sa.Column(
            "fts_metadata",
            postgresql.JSONB(astext_type=sa.Text()),
            server_default=sa.text("'{}'::jsonb"),
            nullable=False,
        ),
        sa.CheckConstraint("language IN ('bg', 'en')", name="ck_chunks_language"),
        sa.ForeignKeyConstraint(["parent_article_id"], ["provisions.id"], ondelete="SET NULL"),
        sa.ForeignKeyConstraint(["provision_id"], ["provisions.id"], ondelete="CASCADE"),
    )
    op.create_index("ix_chunks_provision", "chunks", ["provision_id"])
    op.create_index("ix_chunks_parent_article", "chunks", ["parent_article_id"])
    op.create_index("ix_chunks_fts", "chunks", ["fts_vector"], postgresql_using="gin")
    op.execute(
        "CREATE INDEX ix_chunks_embedding_hnsw ON chunks "
        "USING hnsw (embedding vector_cosine_ops) WHERE embedding IS NOT NULL"
    )


def downgrade() -> None:
    op.drop_index("ix_chunks_embedding_hnsw", table_name="chunks")
    op.drop_index("ix_chunks_fts", table_name="chunks")
    op.drop_index("ix_chunks_parent_article", table_name="chunks")
    op.drop_index("ix_chunks_provision", table_name="chunks")
    op.drop_table("chunks")
    op.drop_table("eu_bg_mappings")
    op.drop_index("ix_provision_references_from", table_name="provision_references")
    op.drop_table("provision_references")
    op.drop_index("ix_provisions_parent", table_name="provisions")
    op.drop_index("ix_provisions_version_level", table_name="provisions")
    op.drop_table("provisions")
    op.drop_index("ix_document_versions_in_force", table_name="document_versions")
    op.drop_table("document_versions")
    op.drop_table("documents")
