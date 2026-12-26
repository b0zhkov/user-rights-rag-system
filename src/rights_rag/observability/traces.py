"""Bounded in-memory ring buffer of privacy-safe /ask traces."""

from __future__ import annotations

import threading
import uuid
from collections import deque
from datetime import UTC, datetime

from rights_rag.observability.privacy import sanitize_trace_text
from rights_rag.schemas.ask import AskResponse
from rights_rag.schemas.traces import TraceRecord, TracesResponse

TRACE_CAPACITY = 50


class TraceStore:
    """Keep the last N traces in process memory. Oldest entries are dropped."""

    def __init__(self, capacity: int = TRACE_CAPACITY) -> None:
        if capacity < 1:
            raise ValueError("trace capacity must be at least 1")
        self.capacity = capacity
        self._items: deque[TraceRecord] = deque(maxlen=capacity)
        self._lock = threading.Lock()

    def add(self, record: TraceRecord) -> TraceRecord:
        with self._lock:
            self._items.append(record)
        return record

    def list_recent(self, *, limit: int | None = None) -> list[TraceRecord]:
        with self._lock:
            items = list(self._items)
        items.reverse()
        if limit is None:
            return items
        return items[: max(0, limit)]

    def snapshot(self, *, limit: int | None = None) -> TracesResponse:
        traces = self.list_recent(limit=limit)
        return TracesResponse(capacity=self.capacity, count=len(traces), traces=traces)

    def clear(self) -> None:
        with self._lock:
            self._items.clear()

    def __len__(self) -> int:
        with self._lock:
            return len(self._items)


_STORE = TraceStore()


def get_trace_store() -> TraceStore:
    return _STORE


def reset_trace_store(*, capacity: int = TRACE_CAPACITY) -> TraceStore:
    global _STORE
    _STORE = TraceStore(capacity=capacity)
    return _STORE


def record_ask_trace(response: AskResponse) -> TraceRecord:
    """Store anonymized metadata from a completed /ask call."""

    trace = response.trace
    rewritten_preview = (
        "[contextualized]"
        if trace.history_turns_used
        else sanitize_trace_text(trace.rewritten_query)
    )
    record = TraceRecord(
        id=uuid.uuid4().hex[:12],
        recorded_at=datetime.now(UTC),
        question_preview=sanitize_trace_text(response.question),
        rewritten_query_preview=rewritten_preview,
        language=trace.language,
        domain=trace.domain,
        retrieval_mode=trace.retrieval_mode,
        generator_mode=trace.generator_mode,
        retrieved_citation_count=trace.retrieved_citation_count,
        verified_citation_count=trace.verified_citation_count,
        fabricated_removed=trace.fabricated_removed,
        numeric_claims_checked=trace.numeric_claims_checked,
        numeric_mismatches_dropped=trace.numeric_mismatches_dropped,
        history_turns_used=trace.history_turns_used,
        national_reference_count=trace.national_reference_count,
        abstained=response.answer.abstained,
        clarifying_question_ids=list(trace.clarifying_question_ids),
        latency_ms=dict(trace.latency_ms),
    )
    return get_trace_store().add(record)
