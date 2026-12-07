"""Offline tests: chunking, quote checks, refusal logic, HTTP contract, and grading."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from app.chunker import load_policy_chunks, quote_exists_in_text
from app.config import Settings
from app.gemini_client import ProviderError
from app.main import create_app
from app.rag import PolicyRAGAssistant

POLICIES_DIR = Path(__file__).resolve().parent.parent / "policies"

HOTEL_CITATION = {
    "doc_id": "04_business_travel_policy",
    "section": "4",
    "quote": "Domestic hotels: maximum **NGN 80,000 per night**.",
}


class FakeClient:
    """Stand-in for `GeminiClient`: chunks embed to [1, 0]; each test sets the query vector."""

    def __init__(
        self,
        query_vector: list[float] | None = None,
        generation_response: dict[str, Any] | None = None,
        raise_on_generate: Exception | None = None,
        raise_on_embed: Exception | None = None,
    ) -> None:
        self.query_vector = query_vector or [1.0, 0.0]
        self.generation_response = generation_response or {
            "answered": True,
            "answer": "Domestic hotels are capped at NGN 80,000 per night.",
            "citations": [HOTEL_CITATION],
        }
        self.raise_on_generate = raise_on_generate
        self.raise_on_embed = raise_on_embed

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if self.raise_on_embed:
            raise self.raise_on_embed
        return [[1.0, 0.0] for _ in texts]

    def embed_query(self, text: str) -> list[float]:
        if self.raise_on_embed:
            raise self.raise_on_embed
        return self.query_vector

    def generate_grounded_answer(self, system_prompt: str, user_prompt: str) -> dict[str, Any]:
        if self.raise_on_generate:
            raise self.raise_on_generate
        return self.generation_response


def make_settings(threshold: float = 0.55) -> Settings:
    return Settings(
        gemini_api_key="test-key",
        host="127.0.0.1",
        port=8000,
        policies_dir=POLICIES_DIR,
        embedding_model="gemini-embedding-001",
        generation_model="gemini-3.5-flash-lite",
        top_k=6,
        similarity_threshold=threshold,
        request_timeout_seconds=10.0,
    )


def make_client(fake: FakeClient | None = None, threshold: float = 0.55) -> TestClient:
    settings = make_settings(threshold)
    assistant = PolicyRAGAssistant(settings, fake or FakeClient())
    return TestClient(create_app(settings, assistant))


def answer_with(citation: dict[str, str], answer: str = "Made up claim.") -> FakeClient:
    return FakeClient(
        generation_response={"answered": True, "answer": answer, "citations": [citation]}
    )


def test_load_policy_chunks() -> None:
    chunks, raw_docs = load_policy_chunks(POLICIES_DIR)
    assert len(raw_docs) == 10
    assert len(chunks) >= 50
    assert all(c.doc_id in raw_docs for c in chunks)
    assert all(c.section.isdigit() or c.section == "header" for c in chunks)
    header_chunks = {c.doc_id: c for c in chunks if c.section == "header"}
    assert set(header_chunks) == set(raw_docs)
    assert "Effective 1 March 2026" in header_chunks["03_remote_and_hybrid_work_policy"].text


def test_quote_normalization_matches_contract() -> None:
    source = "- Domestic hotels: maximum **NGN 80,000 per night**."
    assert quote_exists_in_text("Domestic hotels: maximum NGN 80,000 per night.", source)
    assert quote_exists_in_text("Domestic hotels: maximum **NGN 80,000 per night**.", source)
    assert not quote_exists_in_text("Domestic hotels: maximum NGN 90,000 per night.", source)


def test_health_endpoint() -> None:
    resp = make_client().get("/health")
    assert resp.status_code == 200
    assert resp.json() == {"status": "ok"}


def test_ask_answered_valid_contract() -> None:
    question = "  What is the domestic hotel limit?  "
    resp = make_client().post("/ask", json={"question": question})
    assert resp.status_code == 200
    data = resp.json()
    assert data["question"] == question
    assert data["answered"] is True
    assert len(data["citations"]) == 1
    assert data["citations"][0]["doc_id"] == "04_business_travel_policy"
    assert data["citations"][0]["section"] == "4"


def test_ask_refuses_when_below_similarity_threshold() -> None:
    client = make_client(FakeClient(query_vector=[0.0, 1.0]))
    resp = client.post("/ask", json={"question": "Can I bring my dog to the office?"})
    assert resp.status_code == 200
    data = resp.json()
    assert data["answered"] is False
    assert data["citations"] == []


def test_ask_refuses_when_citations_not_verbatim() -> None:
    fake = answer_with({**HOTEL_CITATION, "quote": "This text does not exist in the policy file."})
    data = make_client(fake).post("/ask", json={"question": "What is the hotel limit?"}).json()
    assert data["answered"] is False
    assert data["citations"] == []


def test_ask_accepts_quote_including_section_heading() -> None:
    quote = "## 4. Accommodation\n- Domestic hotels: maximum NGN 80,000 per night."
    fake = answer_with({**HOTEL_CITATION, "quote": quote})
    resp = make_client(fake).post("/ask", json={"question": "What is the domestic hotel limit?"})
    assert resp.status_code == 200
    body = resp.json()
    assert body["answered"] is True
    assert len(body["citations"]) == 1


def test_ask_rejects_quote_paired_with_wrong_section() -> None:
    fake = answer_with({**HOTEL_CITATION, "section": "1"})
    data = make_client(fake).post("/ask", json={"question": "What is the hotel limit?"}).json()
    assert data["answered"] is False
    assert data["citations"] == []


@pytest.mark.parametrize(
    "payload",
    [{}, {"question": ""}, {"question": "   "}, {"question": "x" * 1001}, {"question": 123}],
)
def test_ask_validation_errors(payload: dict[str, Any]) -> None:
    resp = make_client().post("/ask", json=payload)
    assert resp.status_code in (400, 422)
    assert isinstance(resp.json()["error"], str)


def test_ask_invalid_json_returns_400() -> None:
    resp = make_client().post(
        "/ask",
        content="{not valid json",
        headers={"Content-Type": "application/json"},
    )
    assert resp.status_code == 400
    assert "error" in resp.json()


def test_ask_provider_error_returns_500_not_200() -> None:
    fake = FakeClient(raise_on_generate=ProviderError("Provider unavailable"))
    resp = make_client(fake).post("/ask", json={"question": "How much paternity leave do I get?"})
    assert resp.status_code == 500
    body = resp.json()
    assert "error" in body
    assert "answered" not in body


def test_evaluator_flags_unconditional_police_report_for_lost_laptop() -> None:
    from evaluate import grade_response

    chunks, _ = load_policy_chunks(POLICIES_DIR)
    chunk_lookup = {(c.doc_id, c.section): c.section_text for c in chunks}
    base = {
        "question": "I lost my work laptop. What should I do?",
        "answered": True,
        "citations": [
            {
                "doc_id": "06_it_equipment_and_security_policy",
                "section": "2",
                "quote": (
                    "Report a lost or stolen device to IT Support "
                    "(it-support@kestrelnova.example) within 24 hours."
                ),
            }
        ],
    }
    report = "You must report it to IT Support (it-support@kestrelnova.example) within 24 hours. "

    def grade(sentence: str) -> tuple[str, str]:
        return grade_response("7", {**base, "answer": report + sentence}, chunk_lookup)

    outcome, notes = grade("You must report the theft to the police within 48 hours.")
    assert outcome != "correct"
    assert "conditional" in notes

    outcome, notes = grade("If it was lost or stolen, you must report it to the police.")
    assert outcome != "correct"
    assert "conditional" in notes

    outcome, notes = grade("If it was stolen, you must report it to the police within 48 hours.")
    assert outcome == "correct"
    assert notes == ""
