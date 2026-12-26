"""Offline checks that the ORM schema matches the Phase 0 design."""

from pgvector.sqlalchemy import Vector
from sqlalchemy.orm import configure_mappers

from rights_rag.constants import EMBEDDING_DIMENSIONS
from rights_rag.db.models import Chunk, Document, DocumentVersion, Provision, ProvisionReference


def test_core_tables_are_registered() -> None:
    assert Document.__tablename__ == "documents"
    assert DocumentVersion.__tablename__ == "document_versions"
    assert Provision.__tablename__ == "provisions"
    assert ProvisionReference.__tablename__ == "provision_references"
    assert Chunk.__tablename__ == "chunks"


def test_chunk_embedding_is_1024_dimensional() -> None:
    embedding_type = Chunk.__table__.c.embedding.type
    assert isinstance(embedding_type, Vector)
    assert embedding_type.dim == EMBEDDING_DIMENSIONS == 1024


def test_chunk_has_fts_metadata() -> None:
    columns = Chunk.__table__.c
    assert "fts_vector" in columns
    assert "fts_metadata" in columns
    assert "text_for_lexical" in columns
    assert "text_for_embedding" in columns


def test_provision_chunks_relationship_uses_provision_id() -> None:
    configure_mappers()
    foreign_keys = {column.key for column in Provision.chunks.property._calculated_foreign_keys}
    assert foreign_keys == {"provision_id"}
