from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class ChatRequest(BaseModel):
    question: str = Field(min_length=1, max_length=50000)
    conversation_id: str | None = None
    top_k: int | None = Field(default=20, ge=1, le=50)
    force_retrieve: bool = False
    negative_feedback: bool = False


class FeedbackRequest(BaseModel):
    message_id: str = Field(min_length=1)
    rating: Literal["good", "bad"]
    reason: str | None = Field(default=None, max_length=2000)


class RenameConversationRequest(BaseModel):
    title: str = Field(min_length=1, max_length=80)
