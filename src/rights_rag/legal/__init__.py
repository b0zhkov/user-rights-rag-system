"""Curated EU ↔ Bulgarian legal cross-references and enforcement routing."""

from rights_rag.legal.cross_references import (
    NationalReference,
    attach_national_references,
    load_cross_reference_registry,
    lookup_national_references,
    match_query_aliases,
)

__all__ = [
    "NationalReference",
    "attach_national_references",
    "load_cross_reference_registry",
    "lookup_national_references",
    "match_query_aliases",
]
