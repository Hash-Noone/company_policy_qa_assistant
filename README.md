# Company Policy Q&A Assistant (RAG with Citations)

A Retrieval-Augmented Generation (RAG) REST service that answers employee questions strictly from the 10 fictional Kestrel Nova Ltd policy documents in `policies/`, citing the exact document, section number, and verbatim quote for every fact, and refusing when the documents do not contain the answer.

## Setup and Running the Service

Requires Python 3.10+ and a [Google Gemini API key](https://aistudio.google.com/apikey).

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
# Edit .env and set GEMINI_API_KEY=<your-key>
python -m app.main
```

The service listens on port `8000` by default (configurable via `PORT` in `.env` or the environment).

### Quick check

```bash
curl http://localhost:8000/health
# {"status":"ok"}

curl -X POST http://localhost:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "How much paternity leave do I get?"}'
```

### Running tests and evaluation

Unit and contract tests (mocked provider, no API key needed):

```bash
pytest -v
```

Full evaluation across all 15 questions in `test_questions.csv` (with the server running):

```bash
python evaluate.py --base-url http://127.0.0.1:8000
```

This writes `results.csv` with verbatim citation verification and prints the summary counts.

## Models Used

| Role | Model | Provider |
| --- | --- | --- |
| Embeddings | `gemini-embedding-001` | Google Gemini API (`RETRIEVAL_DOCUMENT` / `RETRIEVAL_QUERY`) |
| Generation | `gemini-3.5-flash-lite` | Google Gemini API (`temperature=0.0`, JSON schema output) |

Both models are configurable via `GEMINI_EMBEDDING_MODEL` and `GEMINI_GENERATION_MODEL` in `.env`.

## Design Choices

1. **Section-level Markdown chunking (`app/chunker.py`)**: Every policy document uses numbered top-level sections (`## 1. ...`, `## 2. ...`). Splitting on these headings yields 58 self-contained chunks (48 numbered sections plus one metadata header per policy, ~170 characters of body text on average) instead of fixed-size character windows. This keeps each policy rule intact and preserves exact `doc_id` and `section` metadata required by `API_CONTRACT.md`. Each chunk is embedded with its document title and section heading prepended so retrieval captures full context.
2. **Embedding model and in-memory vector store (`app/gemini_client.py`, `app/rag.py`)**: `gemini-embedding-001` supports asymmetric retrieval task types (`RETRIEVAL_DOCUMENT` for policy sections, `RETRIEVAL_QUERY` for employee questions) without requiring a large local model download. Embeddings are L2-normalized and stored in an in-memory NumPy matrix (58 vectors), making cosine-similarity search instantaneous and zero-dependency. Transient HTTP 429/503 responses are retried with bounded exponential backoff.
3. **Top-K retrieval (`TOP_K = 6`)**: Single-policy questions usually match 1–2 sections, while cross-policy questions (such as Q11 combining Business Travel and Expense Reimbursement, or Q12 combining Learning & Development and Annual Leave) require sections from two different documents. Retrieving 6 sections provides strong multi-document recall while keeping the prompt compact (~1,500 characters of policy text).
4. **Two-layer refusal and citation verification (`app/rag.py`)**:
   - **Layer 1 (Similarity gate)**: If the highest cosine similarity across all chunks is below `SIMILARITY_THRESHOLD` (`0.60`), the service refuses immediately with `answered: false`, `citations: []`, and `"The policy documents do not contain information about this."`. In testing, all 12 answerable questions scored `0.735–0.804`, while the 3 out-of-scope questions scored `0.593–0.656`.
   - **Layer 2 (Grounded generation + verbatim quote check)**: For queries passing the gate, the LLM is constrained by a strict system prompt and JSON response schema to answer only from the provided excerpts and refuse if the answer is absent. Post-generation, every citation is verified programmatically against the source Markdown files (ignoring `**`, `#`, `-`, and extra whitespace per `API_CONTRACT.md`). Any unverified citation is dropped, and if `answered` is `true` with zero verified citations left, the service converts the response to a refusal rather than returning an ungrounded claim.
5. **Strict error handling (`app/main.py`)**: Missing, empty, non-string, or >1000-character questions return HTTP `422` (or `400` for malformed JSON) with `{"error": "..."}`. Provider failures raise `ProviderError` and return HTTP `500` with `{"error": "..."}` — never HTTP `200` with `answered: false`.

## Project Structure

- `app/main.py` — FastAPI app (`GET /health`, `POST /ask`) and contract-compliant error handlers
- `app/rag.py` — In-memory vector store, retrieval, prompting, refusal logic, and citation verification
- `app/chunker.py` — Markdown section parser and verbatim quote normalizer
- `app/gemini_client.py` — Gemini REST client with structured JSON output and retry handling
- `app/config.py` — Environment-based configuration
- `policies/` — 10 Kestrel Nova Ltd policy Markdown documents
- `test_questions.csv` — 15 evaluation questions
- `evaluate.py` — End-to-end evaluation script
- `results.csv` — Evaluation results across all 15 questions
- `EVALUATION_NOTES.md` — Short write-up of iteration findings, improvements, and limitations
- `tests/test_api.py` — Unit and API contract tests

## Evaluation Summary

Results from running `evaluate.py` against all 15 questions in `test_questions.csv` (full details in `results.csv`):

- **Correct answers:** 12
- **Correct refusals:** 3
- **Failures:** 0
