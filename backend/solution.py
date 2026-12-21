from __future__ import annotations

from backend.chat_schema import ChatRequest, ChatResponse
from backend.helpers.agent import run_chat
from fastapi import HTTPException


def chat(request: ChatRequest) -> ChatResponse:
    """Handle POST /chat by routing relevant tools and running the orchestration loop."""
    try:
        return run_chat(request)
    except RuntimeError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
