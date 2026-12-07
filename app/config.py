"""Runtime settings loaded from environment variables and `.env`."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()


@dataclass(frozen=True)
class Settings:
    gemini_api_key: str
    host: str
    port: int
    policies_dir: Path
    embedding_model: str
    generation_model: str
    top_k: int
    similarity_threshold: float
    request_timeout_seconds: float


def load_settings() -> Settings:
    return Settings(
        gemini_api_key=os.getenv("GEMINI_API_KEY", "").strip(),
        host=os.getenv("HOST", "0.0.0.0"),
        port=int(os.getenv("PORT", "8000")),
        policies_dir=Path(os.getenv("POLICIES_DIR", "policies")),
        embedding_model=os.getenv("GEMINI_EMBEDDING_MODEL", "gemini-embedding-001"),
        generation_model=os.getenv("GEMINI_GENERATION_MODEL", "gemini-3.5-flash-lite"),
        top_k=int(os.getenv("TOP_K", "6")),
        similarity_threshold=float(os.getenv("SIMILARITY_THRESHOLD", "0.60")),
        request_timeout_seconds=float(os.getenv("REQUEST_TIMEOUT_SECONDS", "30")),
    )
