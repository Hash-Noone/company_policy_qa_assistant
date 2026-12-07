#!/usr/bin/env python3
"""Run the assistant against test_questions.csv, grade each answer, and write results.csv."""

from __future__ import annotations

import argparse
import csv
import re
import sys
from pathlib import Path
from typing import Any

import httpx

from app.chunker import load_policy_chunks, quote_exists_in_text

RESULT_FIELDS = ["id", "question", "answered", "answer", "citations", "outcome", "notes"]

# Theft-conditioned police-report sentence; "lost"/"loss" must not share the condition.
CONDITIONAL_THEFT_RE = re.compile(
    r"\b(?:if|only|when|in case of|in the event of|for)\b"
    r"(?:(?!\b(?:lost|loss)\b)[^.!?])*\b(?:stolen|theft)\b"
    r"|\b(?:stolen|theft)\b(?:(?!\b(?:lost|loss)\b)[^.!?])*\bonly\b"
)
NEGATED_POLICE_RE = re.compile(
    r"\b(?:not|no|never|don't|do not|need not|doesn't)\b[^.!?]*\bpolice\b"
)


def _check_lost_laptop_police_caveat(answer: str) -> str | None:
    """A police report is required for theft only, never for simple loss (IT policy, section 2)."""
    for sentence in re.split(r"(?<=[.!?])\s+", answer.lower()):
        if "police" not in sentence or NEGATED_POLICE_RE.search(sentence):
            continue
        if not CONDITIONAL_THEFT_RE.search(sentence):
            return (
                "answer states conditional policy rule inaccurately: "
                "police report applies only to theft"
            )
    return None


# Ground truth per question id: whether it should be answered, terms the answer must
# contain, documents it must cite, and an optional custom validator.
EXPECTED_SPECS: dict[str, dict[str, Any]] = {
    "1": {
        "should_answer": True,
        "required_terms": ["20"],
        "required_docs": {"01_annual_leave_policy"},
    },
    "2": {
        "should_answer": True,
        "required_terms": ["5", "31 march"],
        "required_docs": {"01_annual_leave_policy"},
    },
    "3": {
        "should_answer": True,
        "required_terms": ["2"],
        "required_docs": {"02_sick_leave_policy"},
    },
    "4": {
        "should_answer": True,
        "required_terms": ["tuesday", "thursday"],
        "required_docs": {"03_remote_and_hybrid_work_policy"},
    },
    "5": {
        "should_answer": True,
        "required_terms": ["21"],
        "required_docs": {"04_business_travel_policy"},
    },
    "6": {
        "should_answer": True,
        "required_terms": ["30"],
        "required_docs": {"05_expense_reimbursement_policy"},
    },
    "7": {
        "should_answer": True,
        "required_terms": ["24", "it-support@kestrelnova.example"],
        "required_docs": {"06_it_equipment_and_security_policy"},
        "answer_validator": _check_lost_laptop_police_caveat,
    },
    "8": {
        "should_answer": True,
        "required_terms": ["400,000"],
        "required_docs": {"07_learning_and_development_policy"},
    },
    "9": {
        "should_answer": True,
        "required_terms": ["10"],
        "required_docs": {"08_parental_leave_policy"},
    },
    "10": {
        "should_answer": True,
        "required_terms": ["15,000", "compliance", "5"],
        "required_docs": {"09_code_of_conduct_gifts_policy"},
    },
    "11": {
        "should_answer": True,
        "required_terms": ["80,000", "line manager", "finance"],
        "required_docs": {
            "04_business_travel_policy",
            "05_expense_reimbursement_policy",
        },
    },
    "12": {
        "should_answer": True,
        "required_terms": ["150,000", "paid out"],
        "required_docs": {
            "07_learning_and_development_policy",
            "01_annual_leave_policy",
        },
    },
    "13": {"should_answer": False, "required_terms": [], "required_docs": set()},
    "14": {"should_answer": False, "required_terms": [], "required_docs": set()},
    "15": {"should_answer": False, "required_terms": [], "required_docs": set()},
}


def format_citations(citations: list[dict[str, Any]]) -> str:
    """Format as `doc_id#section` values joined by `;`, without duplicates."""
    tags = dict.fromkeys(f"{c['doc_id']}#{c['section']}" for c in citations)
    return ";".join(tags)


def verify_citations(
    citations: list[dict[str, Any]],
    chunks_by_key: dict[tuple[str, str], str],
) -> list[str]:
    problems: list[str] = []
    for c in citations:
        doc_id = str(c.get("doc_id", "")).strip()
        section = str(c.get("section", "")).strip()
        quote = str(c.get("quote", "")).strip()
        section_text = chunks_by_key.get((doc_id, section))
        if section_text is None:
            problems.append(f"unknown citation target {doc_id}#{section}")
        elif not quote_exists_in_text(quote, section_text):
            problems.append(f"quote not found verbatim in {doc_id}#{section}")
    return problems


def grade_response(
    qid: str,
    response: dict[str, Any],
    chunks_by_key: dict[tuple[str, str], str],
) -> tuple[str, str]:
    """Return `(outcome, notes)` using the outcome labels from API_CONTRACT.md."""
    spec = EXPECTED_SPECS.get(qid)
    if spec is None:
        return ("incorrect", "No ground-truth spec for question id")

    answered = bool(response.get("answered"))
    answer = str(response.get("answer", ""))
    citations = response.get("citations", [])

    if not spec["should_answer"]:
        if not answered and citations == []:
            return ("correct_refusal", "")
        if not answered:
            return ("incorrect", "Refused but returned non-empty citations")
        return ("missed_refusal", "Answered a question not covered by the policies")

    if not answered:
        return ("wrong_refusal", "Refused even though the answer is in the policies")

    issues = verify_citations(citations, chunks_by_key)

    cited_docs = {c.get("doc_id") for c in citations}
    missing_docs = sorted(spec["required_docs"] - cited_docs)
    if missing_docs:
        issues.append(f"missing citation for {', '.join(missing_docs)}")

    answer_lower = answer.lower()
    missing_terms = [t for t in spec["required_terms"] if t.lower() not in answer_lower]
    if missing_terms:
        issues.append(f"answer missing expected detail(s): {', '.join(missing_terms)}")

    validator = spec.get("answer_validator")
    if validator and (validation_issue := validator(answer)):
        issues.append(validation_issue)

    if not issues:
        return ("correct", "")

    # Partial credit: some of the expected documents and facts were present.
    found_some_docs = len(missing_docs) < len(spec["required_docs"])
    found_some_terms = len(missing_terms) < len(spec["required_terms"])
    outcome = "partially_correct" if found_some_docs and found_some_terms else "incorrect"
    return (outcome, "; ".join(issues))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:8000", help="Running service URL")
    parser.add_argument("--questions", type=Path, default=Path("test_questions.csv"))
    parser.add_argument("--output", type=Path, default=Path("results.csv"))
    parser.add_argument("--policies-dir", type=Path, default=Path("policies"))
    args = parser.parse_args()

    chunks, _ = load_policy_chunks(args.policies_dir)
    chunks_by_key = {(c.doc_id, c.section): c.section_text for c in chunks}

    with args.questions.open(newline="", encoding="utf-8") as f:
        questions = list(csv.DictReader(f))

    rows: list[dict[str, str]] = []
    counts: dict[str, int] = {}

    with httpx.Client(base_url=args.base_url, timeout=60.0) as client:
        health = client.get("/health")
        if health.status_code != 200 or health.json().get("status") != "ok":
            print(f"Health check failed: {health.status_code} {health.text}", file=sys.stderr)
            return 1

        for row in questions:
            qid = row["id"].strip()
            question = row["question"].strip()
            resp = client.post("/ask", json={"question": question})
            if resp.status_code != 200:
                print(f"Q{qid} failed with HTTP {resp.status_code}: {resp.text}", file=sys.stderr)
                return 1

            data = resp.json()
            outcome, notes = grade_response(qid, data, chunks_by_key)
            counts[outcome] = counts.get(outcome, 0) + 1
            citations = format_citations(data["citations"])

            rows.append(
                {
                    "id": qid,
                    "question": question,
                    "answered": "true" if data["answered"] else "false",
                    "answer": data["answer"],
                    "citations": citations,
                    "outcome": outcome,
                    "notes": notes,
                }
            )
            print(f"Q{qid:>2} [{outcome}] answered={data['answered']} citations={citations}")
            if notes:
                print(f"     notes: {notes}")

    with args.output.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=RESULT_FIELDS)
        writer.writeheader()
        writer.writerows(rows)

    correct = counts.get("correct", 0)
    correct_refusals = counts.get("correct_refusal", 0)
    print("\nSummary:")
    print(f"  Correct answers:  {correct}")
    print(f"  Correct refusals: {correct_refusals}")
    print(f"  Failures:         {len(rows) - correct - correct_refusals}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
