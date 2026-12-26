"""Live PostgreSQL 16 + pgvector checks. Skipped unless DATABASE_URL is set."""

from __future__ import annotations

import os
import subprocess
import sys
from collections.abc import Iterator
from datetime import UTC, date, datetime
from pathlib import Path

import pytest
from sqlalchemy import create_engine, inspect, select, text
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session, sessionmaker

from rights_rag.constants import EMBEDDING_DIMENSIONS
from rights_rag.db.models import Chunk, Document, DocumentVersion, Provision
from rights_rag.retrieval.models import SearchQuery
from rights_rag.retrieval.postgres import search_dense

pytestmark = pytest.mark.postgres

REPO_ROOT = Path(__file__).resolve().parents[1]
CORE_TABLES = (
    "documents",
    "document_versions",
    "provisions",
    "provision_references",
    "eu_bg_mappings",
    "chunks",
)
AS_OF = date(2026, 12, 26)


def _database_url() -> str | None:
    url = os.environ.get("DATABASE_URL", "").strip()
    return url or None


if _database_url() is None:
    pytestmark = [
        pytest.mark.postgres,
        pytest.mark.skip(reason="DATABASE_URL is not set"),
    ]


def _unit_vector(axis: int, *, dimensions: int = EMBEDDING_DIMENSIONS) -> list[float]:
    vector = [0.0] * dimensions
    vector[axis] = 1.0
    return vector


def _reset_schema(engine: Engine) -> None:
    with engine.begin() as connection:
        connection.execute(text("DROP SCHEMA IF EXISTS public CASCADE"))
        connection.execute(text("CREATE SCHEMA public"))
        connection.execute(text("GRANT ALL ON SCHEMA public TO CURRENT_USER"))
        connection.execute(text("GRANT ALL ON SCHEMA public TO public"))


def _alembic_upgrade(database_url: str) -> None:
    completed = subprocess.run(
        [sys.executable, "-m", "alembic", "upgrade", "head"],
        cwd=REPO_ROOT,
        env={**os.environ, "DATABASE_URL": database_url},
        check=False,
        capture_output=True,
        text=True,
    )
    if completed.returncode != 0:
        raise AssertionError(
            "alembic upgrade head failed:\n"
            f"stdout:\n{completed.stdout}\n"
            f"stderr:\n{completed.stderr}"
        )


@pytest.fixture(scope="module")
def database_url() -> str:
    url = _database_url()
    if url is None:
        pytest.skip("DATABASE_URL is not set")
    return url


@pytest.fixture(scope="module")
def migrated_engine(database_url: str) -> Iterator[Engine]:
    engine = create_engine(database_url, pool_pre_ping=True)
    _reset_schema(engine)
    _alembic_upgrade(database_url)
    try:
        yield engine
    finally:
        engine.dispose()


@pytest.fixture
def session(migrated_engine: Engine) -> Iterator[Session]:
    factory = sessionmaker(bind=migrated_engine, expire_on_commit=False)
    db_session = factory()
    db_session.execute(
        text(
            "TRUNCATE chunks, eu_bg_mappings, provision_references, "
            "provisions, document_versions, documents RESTART IDENTITY CASCADE"
        )
    )
    db_session.commit()
    try:
        yield db_session
        db_session.commit()
    except Exception:
        db_session.rollback()
        raise
    finally:
        db_session.close()


def _add_document(
    session: Session,
    *,
    slug: str,
    title_en: str,
    title_bg: str,
    celex: str,
    language: str,
    version_label: str,
    valid_from: date | None,
    is_in_force: bool,
    article: str,
    paragraph: str,
    provision_text: str,
    embedding: list[float],
) -> tuple[Document, DocumentVersion, Provision, Chunk]:
    document = session.scalar(select(Document).where(Document.slug == slug))
    if document is None:
        document = Document(
            slug=slug,
            jurisdiction="EU",
            document_type="regulation",
            celex=celex,
            title_bg=title_bg,
            title_en=title_en,
            domains=["personal_data"],
        )
        session.add(document)
        session.flush()

    version = DocumentVersion(
        document_id=document.id,
        version_label=version_label,
        language=language,
        valid_from=valid_from,
        is_in_force=is_in_force,
        source_url=f"http://publications.europa.eu/resource/celex/{celex}",
        retrieved_at=datetime.now(UTC),
        sha256="a" * 64,
        content_format="formex",
    )
    session.add(version)
    session.flush()

    article_row = Provision(
        version_id=version.id,
        language=language,
        level="article",
        number=article,
        label_display=f"Article {article}",
        heading="Right to erasure",
        text=provision_text,
        ordinal=1,
    )
    session.add(article_row)
    session.flush()

    paragraph_row = Provision(
        version_id=version.id,
        language=language,
        level="paragraph",
        number=paragraph,
        label_display=f"Article {article}({paragraph})",
        parent_id=article_row.id,
        text=provision_text,
        subdivision_kind="paragraph",
        ordinal=2,
    )
    session.add(paragraph_row)
    session.flush()

    chunk = Chunk(
        provision_id=paragraph_row.id,
        parent_article_id=article_row.id,
        language=language,
        text_for_embedding=provision_text,
        text_for_lexical=provision_text,
        embedding=embedding,
        embedding_model="hash-offline-1024",
        fts_metadata={
            "article": article,
            "paragraph": paragraph,
            "language": language,
            "effective_from": valid_from.isoformat() if valid_from else None,
            "is_in_force": is_in_force,
        },
    )
    session.add(chunk)
    session.flush()
    return document, version, paragraph_row, chunk


def test_alembic_upgrade_head_creates_vector_extension_and_core_tables(
    migrated_engine: Engine,
) -> None:
    inspector = inspect(migrated_engine)
    tables = set(inspector.get_table_names())
    for table_name in CORE_TABLES:
        assert table_name in tables

    with migrated_engine.connect() as connection:
        extension = connection.execute(
            text("SELECT extname FROM pg_extension WHERE extname = 'vector'")
        ).scalar_one()
        assert extension == "vector"
        vector_type = connection.execute(
            text(
                "SELECT format_type(a.atttypid, a.atttypmod) "
                "FROM pg_attribute a "
                "JOIN pg_class c ON c.oid = a.attrelid "
                "WHERE c.relname = 'chunks' AND a.attname = 'embedding'"
            )
        ).scalar_one()
        assert vector_type == f"vector({EMBEDDING_DIMENSIONS})"
        applied = connection.execute(text("SELECT version_num FROM alembic_version")).scalar_one()
        assert applied == "0001_initial_schema"


def test_insert_legal_rows_with_pgvector_embeddings(session: Session) -> None:
    document, version, provision, chunk = _add_document(
        session,
        slug="eu-reg-gdpr",
        title_en="General Data Protection Regulation",
        title_bg="Общ регламент относно защитата на данните",
        celex="32016R0679",
        language="en",
        version_label="02016R0679-20160504",
        valid_from=date(2016, 5, 4),
        is_in_force=True,
        article="17",
        paragraph="1",
        provision_text="The data subject shall have the right to obtain erasure of personal data.",
        embedding=_unit_vector(0),
    )
    session.commit()

    stored = session.get(Chunk, chunk.id)
    assert stored is not None
    assert stored.embedding is not None
    assert len(stored.embedding) == EMBEDDING_DIMENSIONS
    assert stored.embedding[0] == pytest.approx(1.0)
    assert document.slug == "eu-reg-gdpr"
    assert version.valid_from == date(2016, 5, 4)
    assert version.is_in_force is True
    assert provision.number == "1"
    assert provision.level == "paragraph"


def test_cosine_search_filters_effective_from_status_and_language(session: Session) -> None:
    query_vector = _unit_vector(0)
    _, _, target_provision, target_chunk = _add_document(
        session,
        slug="eu-reg-gdpr",
        title_en="General Data Protection Regulation",
        title_bg="Общ регламент относно защитата на данните",
        celex="32016R0679",
        language="en",
        version_label="02016R0679-20160504",
        valid_from=date(2016, 5, 4),
        is_in_force=True,
        article="17",
        paragraph="1",
        provision_text="The data subject shall have the right to obtain erasure of personal data.",
        embedding=query_vector,
    )
    _add_document(
        session,
        slug="eu-reg-gdpr-access",
        title_en="GDPR access distractor",
        title_bg="GDPR достъп",
        celex="32016R0679A",
        language="en",
        version_label="02016R0679-20160504",
        valid_from=date(2016, 5, 4),
        is_in_force=True,
        article="15",
        paragraph="1",
        provision_text="The data subject shall have the right of access to personal data.",
        embedding=_unit_vector(1),
    )
    _add_document(
        session,
        slug="eu-reg-gdpr-bg",
        title_en="GDPR Bulgarian copy",
        title_bg="GDPR на български",
        celex="32016R0679B",
        language="bg",
        version_label="02016R0679-20160504",
        valid_from=date(2016, 5, 4),
        is_in_force=True,
        article="17",
        paragraph="1",
        provision_text="Субектът на данни има право да поиска изтриване на личните данни.",
        embedding=query_vector,
    )
    _add_document(
        session,
        slug="eu-reg-gdpr-future",
        title_en="GDPR future consolidation",
        title_bg="GDPR бъдеща версия",
        celex="32016R0679C",
        language="en",
        version_label="02016R0679-20280101",
        valid_from=date(2028, 1, 1),
        is_in_force=True,
        article="17",
        paragraph="1",
        provision_text="Future wording that is not yet applicable.",
        embedding=query_vector,
    )
    _add_document(
        session,
        slug="eu-reg-gdpr-repealed",
        title_en="GDPR repealed consolidation",
        title_bg="GDPR отменена версия",
        celex="32016R0679D",
        language="en",
        version_label="02016R0679-20100101",
        valid_from=date(2010, 1, 1),
        is_in_force=False,
        article="17",
        paragraph="1",
        provision_text="Repealed wording that is no longer in force.",
        embedding=query_vector,
    )
    session.commit()

    rows = session.execute(
        text(
            """
            SELECT provisions.number AS paragraph,
                   parent.number AS article,
                   chunks.language,
                   document_versions.valid_from AS effective_from,
                   document_versions.is_in_force AS status,
                   chunks.embedding <=> CAST(:embedding AS vector) AS distance
            FROM chunks
            JOIN provisions ON provisions.id = chunks.provision_id
            JOIN provisions AS parent ON parent.id = chunks.parent_article_id
            JOIN document_versions ON document_versions.id = provisions.version_id
            WHERE chunks.embedding IS NOT NULL
              AND chunks.language = :language
              AND document_versions.is_in_force IS TRUE
              AND (
                    document_versions.valid_from IS NULL
                    OR document_versions.valid_from <= :as_of
                  )
              AND (
                    document_versions.valid_to IS NULL
                    OR document_versions.valid_to > :as_of
                  )
            ORDER BY chunks.embedding <=> CAST(:embedding AS vector)
            LIMIT 3
            """
        ),
        {
            "embedding": "[" + ",".join(f"{value:.8f}" for value in query_vector) + "]",
            "language": "en",
            "as_of": AS_OF,
        },
    ).all()

    assert rows, "cosine search returned no in-force English provisions"
    top = rows[0]
    assert top.article == "17"
    assert top.paragraph == "1"
    assert top.language == "en"
    assert top.effective_from == date(2016, 5, 4)
    assert top.status is True
    assert float(top.distance) == pytest.approx(0.0, abs=1e-6)
    assert target_provision.number == "1"

    hits = search_dense(
        session,
        query_vector,
        SearchQuery(
            text="erase my personal data",
            language="en",
            as_of=AS_OF,
            in_force_only=True,
        ),
        top_k=5,
    )
    assert hits
    assert hits[0][0] == str(target_chunk.id)
    assert hits[0][1] == pytest.approx(1.0, abs=1e-6)
