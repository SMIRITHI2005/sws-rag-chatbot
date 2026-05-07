from __future__ import annotations

from pydantic import BaseModel, Field


class ChatMessage(BaseModel):
    role: str
    content: str
    created_at: str | None = None


class ChatSessionSummary(BaseModel):
    session_id: str
    title: str
    created_at: str
    updated_at: str
    message_count: int


class ChatSessionDetail(BaseModel):
    session: ChatSessionSummary
    messages: list[ChatMessage]


class ChatRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    session_id: str | None = None


class ChatResponse(BaseModel):
    answer: str
    sources: list[str]
    retrieved_chunks: int
    session_id: str
    messages: list[ChatMessage] = Field(default_factory=list)


class IngestResponse(BaseModel):
    indexed_documents: int
    indexed_chunks: int
    collection_name: str
