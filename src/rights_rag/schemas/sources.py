"""Pydantic models for the legal source registry."""

from datetime import date
from typing import Literal

from pydantic import BaseModel, Field, field_validator, model_validator

from rights_rag.constants import DomainId, Jurisdiction, LanguageCode

FetchMethod = Literal[
    "cellar_rest",
    "cellar_sparql",
    "manual_download",
    "monitor_only",
    "manual_verification_only",
]
DocumentType = Literal["regulation", "directive", "law", "code"]
SourceRole = Literal[
    "primary_text",
    "consolidated_text",
    "amendment_monitor",
    "institutional_guidance",
    "manual_verification",
]


class ComplianceNotes(BaseModel):
    robots_txt: str = Field(min_length=1)
    licensing: str = Field(min_length=1)
    automated_fetch_allowed: bool
    notes: str = Field(min_length=1)


class CellarConfig(BaseModel):
    rest_base: str
    sparql_endpoint: str
    accept_formex: str = "application/zip;mtype=fmx4"
    accept_xhtml: str = "application/xhtml+xml"
    accept_html: str = "text/html"
    language_headers: dict[LanguageCode, str]
    fallback_formats: list[str] = Field(min_length=1)

    @field_validator("language_headers")
    @classmethod
    def _require_bg_and_en(cls, value: dict[LanguageCode, str]) -> dict[LanguageCode, str]:
        if set(value) != {"bg", "en"}:
            raise ValueError("CELLAR language_headers must include both bg and en")
        return value


class DomainRecord(BaseModel):
    id: DomainId
    name_en: str
    name_bg: str
    summary_en: str
    example_questions_en: list[str] = Field(min_length=1)
    example_questions_bg: list[str] = Field(min_length=1)
    eu_document_ids: list[str] = Field(default_factory=list)
    bg_document_ids: list[str] = Field(default_factory=list)
    competent_authorities: list[str] = Field(min_length=1)


class DocumentVersionTarget(BaseModel):
    version_label: str
    celex: str | None = None
    valid_from: date | None = None
    applies_from: date | None = None
    in_force: bool
    notes: str | None = None


class RegistryDocument(BaseModel):
    id: str
    jurisdiction: Jurisdiction
    document_type: DocumentType
    title_en: str
    title_bg: str
    domains: list[DomainId] = Field(min_length=1)
    celex: str | None = None
    languages: list[LanguageCode] = Field(min_length=1)
    source_ids: list[str] = Field(min_length=1)
    versions: list[DocumentVersionTarget] = Field(default_factory=list)
    notes: str | None = None

    @model_validator(mode="after")
    def _eu_documents_need_celex(self) -> "RegistryDocument":
        if self.jurisdiction == "EU" and not self.celex:
            raise ValueError(f"EU document {self.id} must declare a CELEX identifier")
        if self.jurisdiction == "EU" and set(self.languages) != {"bg", "en"}:
            raise ValueError(f"EU document {self.id} must target both BG and EN")
        return self


class RegistrySource(BaseModel):
    id: str
    name: str
    jurisdiction: Jurisdiction | Literal["EU", "BG"]
    role: SourceRole
    fetch_method: FetchMethod
    homepage: str
    urls: dict[str, str] = Field(default_factory=dict)
    languages: list[LanguageCode] = Field(min_length=1)
    compliance: ComplianceNotes
    document_ids: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def _forbid_lex_bg_automation(self) -> "RegistrySource":
        homepage = self.homepage.lower()
        url_blob = " ".join(self.urls.values()).lower()
        is_lex = "lex.bg" in homepage or "lex.bg" in url_blob or self.id.startswith("lex-bg")
        if is_lex:
            if self.fetch_method != "manual_verification_only":
                raise ValueError("lex.bg must be registered as manual_verification_only")
            if self.compliance.automated_fetch_allowed:
                raise ValueError("lex.bg automated fetching is forbidden")
        if (
            self.fetch_method == "manual_verification_only"
            and self.compliance.automated_fetch_allowed
        ):
            raise ValueError(f"{self.id}: manual verification sources cannot allow automated fetch")
        return self


class SourceRegistry(BaseModel):
    schema_version: int
    verified_at: date
    cellar: CellarConfig
    domains: list[DomainRecord]
    documents: list[RegistryDocument]
    sources: list[RegistrySource]

    @model_validator(mode="after")
    def _validate_cross_references(self) -> "SourceRegistry":
        domain_ids = [domain.id for domain in self.domains]
        if len(domain_ids) != len(set(domain_ids)):
            raise ValueError("domain ids must be unique")
        if set(domain_ids) != {"consumer", "air_passenger", "personal_data", "labour"}:
            raise ValueError("registry must declare exactly the four MVP domains")

        document_ids = [document.id for document in self.documents]
        if len(document_ids) != len(set(document_ids)):
            raise ValueError("document ids must be unique")
        source_ids = [source.id for source in self.sources]
        if len(source_ids) != len(set(source_ids)):
            raise ValueError("source ids must be unique")

        documents_by_id = {document.id: document for document in self.documents}
        sources_by_id = {source.id: source for source in self.sources}

        for domain in self.domains:
            for document_id in [*domain.eu_document_ids, *domain.bg_document_ids]:
                if document_id not in documents_by_id:
                    raise ValueError(
                        f"domain {domain.id} references unknown document {document_id}"
                    )

        for document in self.documents:
            for source_id in document.source_ids:
                if source_id not in sources_by_id:
                    raise ValueError(
                        f"document {document.id} references unknown source {source_id}"
                    )
            for domain_id in document.domains:
                if domain_id not in domain_ids:
                    raise ValueError(
                        f"document {document.id} references unknown domain {domain_id}"
                    )

        for source in self.sources:
            for document_id in source.document_ids:
                if document_id not in documents_by_id:
                    raise ValueError(
                        f"source {source.id} references unknown document {document_id}"
                    )

        return self


class SourcesResponse(BaseModel):
    verified_at: date
    domains: list[DomainRecord]
    documents: list[RegistryDocument]
    sources: list[RegistrySource]
    cellar: CellarConfig
