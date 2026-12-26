"""Phase 3 grounded question answering: query analysis, generation, and verification."""

from rights_rag.qa.generator import generate_answer
from rights_rag.qa.query_pipeline import QueryAnalysis, analyze_query
from rights_rag.qa.service import ask
from rights_rag.qa.verifier import verify_answer

__all__ = ["QueryAnalysis", "analyze_query", "ask", "generate_answer", "verify_answer"]
