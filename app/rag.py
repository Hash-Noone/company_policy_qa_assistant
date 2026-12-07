"""RAG pipeline: retrieve policy chunks, generate a grounded answer, verify citations."""

from __future__ import annotations

import threading
from dataclasses import dataclass
from typing import Any, Protocol

import numpy as np

from app.chunker import (
    PolicyChunk,
    load_policy_chunks,
    normalize_for_quote_check,
    quote_exists_in_text,
)
from app.config import Settings

REFUSAL_MESSAGE = "The policy documents do not contain information about this."

SYSTEM_PROMPT = """You are Kestrel Nova Ltd's Company Policy Q&A Assistant.
Answer employee questions using ONLY the retrieved company policy excerpts provided in the user message.

Strict rules:
1. Use ONLY facts explicitly stated in the provided excerpts. Never guess, infer unstated policies, or use outside knowledge.
2. If the provided excerpts do not contain the answer to the question, set:
   - "answered": false
   - "answer": "The policy documents do not contain information about this."
   - "citations": []
3. If the question has multiple parts and the excerpts cover ALL parts, answer every part clearly in plain language and cite each supporting document and section. If any part is not covered by the excerpts, explicitly note that the documents do not cover that part (or refuse if the core question is not covered).
4. Every fact in your answer MUST be supported by at least one citation in "citations".
5. Cite ONLY the specific text your answer actually relies on — do not cite every retrieved excerpt.
6. For each citation:
   - "doc_id": the exact doc_id shown in the excerpt header (e.g. "04_business_travel_policy").
   - "section": the exact section identifier shown in the excerpt header (e.g. "4" or "header").
   - "quote": text copied WORD FOR WORD from that excerpt that supports the answer. Do not paraphrase or alter wording in "quote".
7. Keep the answer concise, accurate, and in plain language. When the user provides specific figures and a policy defines a percentage, threshold, or simple calculation, state both the rule and the resulting amount.
8. Preserve policy conditions and qualifiers accurately — never apply a conditional rule unconditionally (for example, if a rule applies only to theft rather than loss, only to international travel, or only to specific grades, state that condition clearly or omit it if it does not apply)."""


class EmbeddingAndGenerationClient(Protocol):
    """Interface implemented by `GeminiClient` and by the fake client in tests."""

    def embed_documents(self, texts: list[str]) -> list[list[float]]: ...

    def embed_query(self, text: str) -> list[float]: ...

    def generate_grounded_answer(self, system_prompt: str, user_prompt: str) -> dict[str, Any]: ...


@dataclass(frozen=True)
class RetrievedChunk:
    chunk: PolicyChunk
    score: float


def _response(
    question: str, answered: bool, answer: str, citations: list[dict[str, str]]
) -> dict[str, Any]:
    return {
        "question": question,
        "answered": answered,
        "answer": answer,
        "citations": citations,
    }


class PolicyRAGAssistant:
    def __init__(self, settings: Settings, client: EmbeddingAndGenerationClient) -> None:
        self.settings = settings
        self.client = client
        self.chunks, self.raw_docs = load_policy_chunks(settings.policies_dir)
        self.chunk_lookup = {(c.doc_id, c.section): c for c in self.chunks}
        self._embeddings: np.ndarray | None = None
        self._lock = threading.Lock()

    def build_index(self) -> None:
        """Embed all chunks once. Rows are unit length, so cosine similarity is a dot product."""
        with self._lock:
            if self._embeddings is not None:
                return
            vectors = self.client.embed_documents([c.embed_text for c in self.chunks])
            matrix = np.asarray(vectors, dtype=np.float32)
            norms = np.linalg.norm(matrix, axis=1, keepdims=True)
            self._embeddings = matrix / np.where(norms == 0, 1.0, norms)

    def retrieve(self, question: str, top_k: int | None = None) -> list[RetrievedChunk]:
        if self._embeddings is None:
            self.build_index()
        assert self._embeddings is not None

        q_vec = np.asarray(self.client.embed_query(question), dtype=np.float32)
        q_norm = float(np.linalg.norm(q_vec))
        if q_norm > 0:
            q_vec = q_vec / q_norm

        scores = self._embeddings @ q_vec
        k = min(top_k or self.settings.top_k, len(self.chunks))
        top_indices = np.argsort(scores)[::-1][:k]
        return [RetrievedChunk(self.chunks[int(i)], float(scores[int(i)])) for i in top_indices]

    @staticmethod
    def _format_context(retrieved: list[RetrievedChunk]) -> str:
        blocks = [
            f"[doc_id={c.doc_id} | section={c.section} | title={c.doc_title} — {c.section_title}]"
            f"\n{c.text}"
            for c in (item.chunk for item in retrieved)
        ]
        return "\n\n---\n\n".join(blocks)

    def _validate_citations(self, raw_citations: Any) -> list[dict[str, str]]:
        """Keep only unique citations whose quote appears verbatim in the cited section."""
        if not isinstance(raw_citations, list):
            return []

        valid: list[dict[str, str]] = []
        seen: set[tuple[str, str, str]] = set()
        for item in raw_citations:
            if not isinstance(item, dict):
                continue
            doc_id = str(item.get("doc_id", "")).strip()
            section = str(item.get("section", "")).strip()
            quote = str(item.get("quote", "")).strip()
            if not (doc_id and section and quote):
                continue

            chunk = self.chunk_lookup.get((doc_id, section))
            if chunk is None or not quote_exists_in_text(quote, chunk.section_text):
                continue

            key = (doc_id, section, normalize_for_quote_check(quote))
            if key in seen:
                continue
            seen.add(key)
            valid.append({"doc_id": doc_id, "section": section, "quote": quote})
        return valid

    def ask(self, question: str) -> dict[str, Any]:
        retrieved = self.retrieve(question)
        max_score = retrieved[0].score if retrieved else 0.0

        # Refuse without calling the LLM when nothing is similar enough.
        if max_score < self.settings.similarity_threshold:
            return _response(question, False, REFUSAL_MESSAGE, [])

        user_prompt = (
            f"Policy excerpts:\n\n{self._format_context(retrieved)}\n\n"
            f"Employee question: {question}"
        )
        result = self.client.generate_grounded_answer(SYSTEM_PROMPT, user_prompt)

        answer = str(result.get("answer", "")).strip()
        citations = self._validate_citations(result.get("citations", []))

        if not bool(result.get("answered", False)):
            return _response(question, False, answer or REFUSAL_MESSAGE, [])

        # Never return an answer without at least one verified citation.
        if not citations:
            return _response(question, False, REFUSAL_MESSAGE, [])

        return _response(question, True, answer, citations)
