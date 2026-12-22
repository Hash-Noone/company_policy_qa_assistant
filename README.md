# Company Policy Q&A Assistant (RAG API with Citations)

## Overview

A Python REST API that answers employee questions from 10 fictional Kestrel Nova Ltd policies. It uses retrieval-augmented generation (RAG) to find relevant sections and returns source quotes so readers can check the answer.

## Problem Statement

Employees often need a rule, amount, or exception buried across several policy documents. A useful answer should point to the exact policy text and say when the documents don't cover the question.

**Key Features**

- Answer questions about leave, remote work, travel, expenses, and other topics in the sample policies.
- Draw on multiple policies when a question spans topics.
- Cite a document ID, section, and verbatim quote. Refuse when retrieved evidence is too weak or no valid citation remains.

## Tech Stack

- Python 3.10+, FastAPI, and Uvicorn for the REST service.
- Google Gemini REST API via HTTPX for embeddings and structured answer generation.
- NumPy for in-memory cosine similarity, python-dotenv for configuration, and pytest for tests.
- [requirements.txt](requirements.txt) specifies compatible version ranges.

### Run locally

From the repository root:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

Set `GEMINI_API_KEY` in `.env` to your [Gemini API key](https://aistudio.google.com/apikey), then run `python -m app.main`. Keep the key out of version control.

| Optional setting | Default | Purpose |
| --- | --- | --- |
| `HOST` | `0.0.0.0` | Server bind address |
| `PORT` | `8000` | Server port |
| `POLICIES_DIR` | `policies` | Directory of Markdown policies |
| `GEMINI_EMBEDDING_MODEL` | `gemini-embedding-001` | Document and query embeddings |
| `GEMINI_GENERATION_MODEL` | `gemini-3.5-flash-lite` | Answer generation |
| `TOP_K` | `6` | Maximum chunks passed to generation |
| `SIMILARITY_THRESHOLD` | `0.60` | Minimum best-match score for generation |
| `REQUEST_TIMEOUT_SECONDS` | `30` | Timeout for provider HTTP requests |

### API quick check

```bash
curl http://127.0.0.1:8000/health
# {"status":"ok"}

curl -X POST http://127.0.0.1:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"question":"How much paternity leave do I get?"}'
```

- `GET /health` is a liveness check, not a test of Gemini access or index readiness.
- `POST /ask` returns HTTP `200` with `question`, `answered`, `answer`, and `citations`. Each citation has `doc_id`, `section` (a numbered section or `header`), and `quote`. A policy refusal still returns `200`, with `answered: false` and `citations: []`.
- Errors return `{"error": "..."}`: `400` for malformed JSON, `422` for a missing, non-string, blank, or over-1,000-character question, and `500` for provider or internal failures.

## Deployment

The repository documents a local Uvicorn run and has no hosted deployment configuration. To bind only to your machine, set `HOST=127.0.0.1`. Policy excerpts and questions are sent to Gemini, so use the fictional sample policies for testing rather than confidential material.

## Architecture & Design Decisions

1. **Chunk by policy section.** [app/chunker.py](app/chunker.py) parses the [10 policy files](policies/) into 58 chunks: 48 numbered sections and 10 metadata headers. Keeping sections whole preserves rules and their exceptions; indexing headers makes effective dates and policy owners retrievable.
2. **Retrieve before generating.** [app/gemini_client.py](app/gemini_client.py) embeds sections with their titles using `RETRIEVAL_DOCUMENT` and questions using `RETRIEVAL_QUERY`. [app/rag.py](app/rag.py) ranks unit-normalized vectors by cosine similarity and sends the six best chunks by default to allow for evidence from multiple policies.
3. **Check the evidence.** A best score below the threshold triggers a refusal without generation. Otherwise, the prompt asks Gemini to answer only from the excerpts using a JSON schema and temperature `0.0`. The service drops quotes that do not match the cited section after stripping Markdown markers and normalizing whitespace. It refuses if no valid citation remains. This verifies the quotes, not whether they support every claim.
4. **Separate failures from refusals.** [app/main.py](app/main.py) attempts to build the in-memory index at startup when a key is set. If indexing fails, a later `/ask` retries it. The Gemini client backs off on transient HTTP `429` and `503` responses. [app/config.py](app/config.py) loads settings from the environment and `.env`.

## Current Status

Implemented API (version `1.0.0`) covering the bundled fictional corpus. The checked-in [evaluation results](results.csv) record 12 correct answers, including two multi-policy questions, three correct out-of-scope refusals, and zero failures across 15 questions. See the [evaluation notes](EVALUATION_NOTES.md) for iteration history and limitations. A fixed retrieval threshold can reject paraphrased questions, and the binary answer flag cannot clearly represent partial coverage.

### Tests and evaluation

Run the [unit and API contract tests](tests/test_api.py) with a fake provider; no Gemini key is needed:

```bash
pytest -v
```

With the API running and a working Gemini key, run [evaluate.py](evaluate.py) against the [15 sample questions](test_questions.csv):

```bash
python evaluate.py --base-url http://127.0.0.1:8000
```

The evaluator checks expected details and verifies quotes against the cited sections. It prints a summary and overwrites `results.csv` by default; use `--output` to write elsewhere. If the API uses a different policy directory, pass the same path with `--policies-dir`.

## Future Improvements

- Combine keyword and semantic retrieval to improve matching for exact policy codes and tool names.
- Cache document embeddings across restarts.
- Retrieve evidence separately for each part of a compound question and expand evaluation coverage for partial answers and policy boundaries.

## Why This Project Exists

The service demonstrates how to make policy Q&A auditable: readers can trace answers to the original wording and distinguish gaps in coverage from failed requests. For a separate implementation using the same fictional policy set, see [test](https://github.com/Hash-Noone/test).

## Author

Built by Clementina, credited in the [initial implementation commit](https://github.com/Hash-Noone/company_policy_qa_assistant/commit/c000dc4).
