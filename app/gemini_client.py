"""REST client for Gemini embeddings and schema-constrained answer generation."""

from __future__ import annotations

import json
import time
from typing import Any

import httpx

GEMINI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta"
RETRYABLE_STATUS_CODES = {429, 503}
MAX_BACKOFF_SECONDS = 10.0

ANSWER_RESPONSE_SCHEMA: dict[str, Any] = {
    "type": "OBJECT",
    "properties": {
        "answered": {"type": "BOOLEAN"},
        "answer": {"type": "STRING"},
        "citations": {
            "type": "ARRAY",
            "items": {
                "type": "OBJECT",
                "properties": {
                    "doc_id": {"type": "STRING"},
                    "section": {"type": "STRING"},
                    "quote": {"type": "STRING"},
                },
                "required": ["doc_id", "section", "quote"],
            },
        },
    },
    "required": ["answered", "answer", "citations"],
}


class ProviderError(RuntimeError):
    """The model provider failed, timed out, or is misconfigured."""


class GeminiClient:
    def __init__(
        self,
        api_key: str,
        embedding_model: str = "gemini-embedding-001",
        generation_model: str = "gemini-3.5-flash-lite",
        timeout_seconds: float = 30.0,
        max_retries: int = 3,
    ) -> None:
        self.api_key = api_key
        self.embedding_model = embedding_model
        self.generation_model = generation_model
        self.timeout_seconds = timeout_seconds
        self.max_retries = max_retries

    def _post_with_retry(self, url: str, payload: dict[str, Any], label: str) -> dict[str, Any]:
        """POST JSON, retrying 429/503 with `Retry-After` or exponential backoff."""
        if not self.api_key:
            raise ProviderError("GEMINI_API_KEY is not configured")

        for attempt in range(self.max_retries + 1):
            try:
                with httpx.Client(timeout=self.timeout_seconds) as client:
                    resp = client.post(url, params={"key": self.api_key}, json=payload)
            except httpx.HTTPError as exc:
                raise ProviderError(f"{label} request failed: {exc}") from exc

            if resp.status_code == 200:
                return resp.json()

            if resp.status_code in RETRYABLE_STATUS_CODES and attempt < self.max_retries:
                time.sleep(self._backoff_delay(resp, attempt))
                continue

            raise ProviderError(f"{label} provider returned HTTP {resp.status_code}")

        raise ProviderError(f"{label} request failed")

    @staticmethod
    def _backoff_delay(resp: httpx.Response, attempt: int) -> float:
        retry_after = resp.headers.get("Retry-After", "")
        if retry_after.replace(".", "", 1).isdigit():
            return min(float(retry_after), MAX_BACKOFF_SECONDS)
        return min(2.0 * 2**attempt, MAX_BACKOFF_SECONDS)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []

        model_path = f"models/{self.embedding_model}"
        payload = {
            "requests": [
                {
                    "model": model_path,
                    "content": {"parts": [{"text": text}]},
                    "taskType": "RETRIEVAL_DOCUMENT",
                }
                for text in texts
            ]
        }
        data = self._post_with_retry(
            f"{GEMINI_BASE_URL}/{model_path}:batchEmbedContents", payload, "Embedding"
        )
        embeddings = data.get("embeddings")
        if not isinstance(embeddings, list) or len(embeddings) != len(texts):
            raise ProviderError("Unexpected embedding response shape")
        return [item["values"] for item in embeddings]

    def embed_query(self, text: str) -> list[float]:
        model_path = f"models/{self.embedding_model}"
        payload = {
            "model": model_path,
            "content": {"parts": [{"text": text}]},
            "taskType": "RETRIEVAL_QUERY",
        }
        data = self._post_with_retry(
            f"{GEMINI_BASE_URL}/{model_path}:embedContent", payload, "Embedding"
        )
        values = data.get("embedding", {}).get("values")
        if not isinstance(values, list):
            raise ProviderError("Unexpected query embedding response shape")
        return values

    def generate_grounded_answer(self, system_prompt: str, user_prompt: str) -> dict[str, Any]:
        model_path = f"models/{self.generation_model}"
        payload = {
            "systemInstruction": {"parts": [{"text": system_prompt}]},
            "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
            "generationConfig": {
                "temperature": 0.0,
                "responseMimeType": "application/json",
                "responseSchema": ANSWER_RESPONSE_SCHEMA,
            },
        }
        data = self._post_with_retry(
            f"{GEMINI_BASE_URL}/{model_path}:generateContent", payload, "Generation"
        )
        try:
            parsed = json.loads(data["candidates"][0]["content"]["parts"][0]["text"])
        except (KeyError, IndexError, TypeError, json.JSONDecodeError) as exc:
            raise ProviderError(f"Malformed generation response from provider: {exc}") from exc

        if not isinstance(parsed, dict):
            raise ProviderError("Generation response was not a JSON object")
        return parsed
