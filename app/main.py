"""FastAPI service exposing `GET /health` and `POST /ask`."""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from typing import Any

import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from starlette.concurrency import run_in_threadpool

from app.config import Settings, load_settings
from app.gemini_client import GeminiClient, ProviderError
from app.rag import PolicyRAGAssistant

logger = logging.getLogger(__name__)

MAX_QUESTION_LENGTH = 1000


def _error(status_code: int, message: str) -> JSONResponse:
    return JSONResponse(status_code=status_code, content={"error": message})


def _question_error(body: Any) -> JSONResponse | None:
    """Return an error response if `body` is not a valid ask request, else None."""
    if not isinstance(body, dict) or "question" not in body:
        return _error(422, "Field 'question' is required")
    question = body["question"]
    if not isinstance(question, str):
        return _error(422, "Field 'question' must be a string")
    if not question.strip():
        return _error(422, "Field 'question' must not be empty")
    if len(question) > MAX_QUESTION_LENGTH:
        return _error(422, f"Field 'question' must be at most {MAX_QUESTION_LENGTH} characters")
    return None


def create_app(
    settings: Settings | None = None,
    assistant: PolicyRAGAssistant | None = None,
) -> FastAPI:
    """Build the app. Tests pass their own `assistant` to avoid network calls."""
    app_settings = settings or load_settings()

    if assistant is None:
        client = GeminiClient(
            api_key=app_settings.gemini_api_key,
            embedding_model=app_settings.embedding_model,
            generation_model=app_settings.generation_model,
            timeout_seconds=app_settings.request_timeout_seconds,
        )
        assistant = PolicyRAGAssistant(app_settings, client)

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        # If indexing fails here (e.g. rate limit), it is retried on the first /ask.
        if app_settings.gemini_api_key:
            try:
                assistant.build_index()
                logger.info(
                    "Indexed %d policy sections from %s",
                    len(assistant.chunks),
                    app_settings.policies_dir,
                )
            except Exception as exc:  # noqa: BLE001
                logger.warning("Startup indexing deferred due to error: %s", exc)
        yield

    app = FastAPI(
        title="Kestrel Nova Policy Q&A Assistant",
        version="1.0.0",
        lifespan=lifespan,
    )
    app.state.assistant = assistant
    app.state.settings = app_settings

    @app.get("/health")
    def health() -> JSONResponse:
        return JSONResponse(status_code=200, content={"status": "ok"})

    @app.post("/ask")
    async def ask(request: Request) -> JSONResponse:
        try:
            body: Any = await request.json()
        except Exception:  # noqa: BLE001
            return _error(400, "Request body must be valid JSON")

        if (error := _question_error(body)) is not None:
            return error

        try:
            # The RAG pipeline makes blocking HTTP calls, so keep it off the event loop.
            payload = await run_in_threadpool(app.state.assistant.ask, body["question"])
        except ProviderError as exc:
            logger.error("Provider failure: %s", exc)
            return _error(500, f"Model provider error: {exc}")
        except Exception as exc:  # noqa: BLE001
            logger.exception("Unexpected error handling /ask")
            return _error(500, f"Internal server error: {exc}")

        return JSONResponse(status_code=200, content=payload)

    return app


app = create_app()


if __name__ == "__main__":
    cfg = load_settings()
    uvicorn.run("app.main:app", host=cfg.host, port=cfg.port)
