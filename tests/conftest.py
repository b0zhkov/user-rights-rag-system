"""Shared pytest fixtures. Unit tests stay offline."""

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from rights_rag.api.app import create_app
from rights_rag.config import get_settings
from rights_rag.constants import (
    AI_TRANSPARENCY_EN,
    DISCLAIMER_EN,
)
from rights_rag.observability.traces import reset_trace_store
from rights_rag.schemas.answer import Citation, StructuredAnswer

REPO_ROOT = Path(__file__).resolve().parents[1]
SOURCES_PATH = REPO_ROOT / "data" / "sources" / "sources.yml"


@pytest.fixture(autouse=True)
def _clear_settings_cache() -> None:
    get_settings.cache_clear()
    reset_trace_store()
    yield
    get_settings.cache_clear()
    reset_trace_store()


@pytest.fixture
def client() -> TestClient:
    return TestClient(create_app())


@pytest.fixture
def sample_citation() -> Citation:
    return Citation(
        act="Regulation (EC) No 261/2004",
        article="5",
        paragraph="1",
        version="02004R0261-20050217",
        language="en",
        official_url="http://publications.europa.eu/resource/celex/02004R0261-20050217",
        provision_id="EU-261-2004|art.5|para.1",
    )


@pytest.fixture
def grounded_answer(sample_citation: Citation) -> StructuredAnswer:
    return StructuredAnswer(
        language="en",
        domain="air_passenger",
        short_answer=(
            "If the airline cancelled your flight, you may be entitled to care and compensation."
        ),
        rights=[
            {
                "text": (
                    "You may have a right to compensation when the operating carrier "
                    "cancels the flight."
                ),
                "citations": [sample_citation],
            }
        ],
        obligations_and_deadlines=[
            {
                "text": "You must usually submit the claim to the operating air carrier.",
                "deadline": (
                    "Follow the carrier complaint procedure; national limitation periods may apply."
                ),
                "citations": [sample_citation],
            }
        ],
        next_steps=["Contact the operating carrier, then DG CAA if the complaint is unresolved."],
        citations=[sample_citation],
        not_covered=["Extraordinary circumstances that the carrier can prove."],
        insufficient_basis=False,
        follow_up_questions=["Was the flight cancelled less than 14 days before departure?"],
        disclaimer=DISCLAIMER_EN,
        ai_transparency_notice=AI_TRANSPARENCY_EN,
        text_versions=["02004R0261-20050217"],
    )
