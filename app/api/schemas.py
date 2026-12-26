"""
API Data Transfer Schemas (Pydantic v2) (Task 4.4 & Phase 5)
"""

from typing import List, Dict, Any, Optional
from pydantic import BaseModel, Field


class AskRequest(BaseModel):
    """Input payload for user questions."""
    query: str = Field(..., min_length=2, max_length=1000, description="The user query or question")
    tenant_id: str = Field(default="default", description="Tenant isolation identifier")
    top_k: int = Field(default=5, ge=1, le=20, description="Maximum number of context chunks to return")


class IngestResponse(BaseModel):
    """Response contract after document ingestion."""
    status: str
    filename: str
    content_hash: str
    file_type: str
    tenant_id: str
    version: int
    total_chunks: int
    message: str


class DocumentInfo(BaseModel):
    """One document in a workspace, all its versions together."""
    filename: str
    version: int = Field(description="Latest version")
    chunks: int = Field(description="Searchable chunks across all versions")


class HealthResponse(BaseModel):
    """Service health probe response."""
    status: str
    postgres_connected: bool
    qdrant_connected: bool
    service_version: str = "1.0.0"
