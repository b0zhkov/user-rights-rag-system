"""Health-check response contract."""

from typing import Literal

from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    status: Literal["ok"] = "ok"
    service: str = Field(default="rights-rag")
    version: str
    phase: str = Field(default="foundation")
