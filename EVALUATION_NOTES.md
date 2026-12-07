# Evaluation Notes and Limitations

## Summary of Evaluation Run

Running `evaluate.py` against the live FastAPI service across all 15 questions in `test_questions.csv` produced:

- **12 / 12** answerable questions answered accurately with verified verbatim citations (`Q1–Q12`), including both multi-document questions (`Q11` citing `04_business_travel_policy#4` and `05_expense_reimbursement_policy#3`; `Q12` citing `07_learning_and_development_policy#4` and `01_annual_leave_policy#6`).
- **3 / 3** out-of-scope questions (`Q13` pension contribution, `Q14` dogs in the office, `Q15` stock option vesting) refused cleanly with `answered: false` and `citations: []`.
- **0** failures in the final run.

## Issues Encountered During Iteration

1. **Uncomputed arithmetic on Q12 (first run)**: On the initial evaluation pass, `Q12` retrieved both the Learning & Development repayment clause and the Annual Leave payout clause and stated *"you must repay 50% of the cost"*, but did not compute the concrete figure (`NGN 150,000` for a `NGN 300,000` certification). Adding a general instruction to the system prompt to state both the policy rule and the resulting calculated amount when the user supplies concrete figures resolved this cleanly without hard-coding any case.
2. **Verbatim quote normalization edge case**: Replacing `**` with a space instead of an empty string introduced a stray space before punctuation (`night**.` → `night .`), causing valid quotes without bold markers to fail substring matching. Stripping `**`, `#`, and `-` directly before collapsing whitespace fixed the check.
3. **Provider rate limits on startup indexing**: Re-indexing all 58 chunks immediately after repeated runs hit the Gemini free-tier per-minute embedding quota (`HTTP 429`). Adding bounded exponential backoff on `429`/`503` and deferring startup indexing to lazy initialization on first `/ask` made startup resilient while keeping `500` error semantics intact when the provider is genuinely unavailable.

## Known Limitations

- **Static similarity threshold (`0.60`)**: The retrieval gate was calibrated on this 10-document corpus (`Q1–Q12` scored `0.735–0.804`; `Q13–Q15` scored `0.593–0.656`). On a larger or more diverse corpus, a fixed cosine threshold could cause false refusals on heavily paraphrased queries. Currently, `0.60` acts as a conservative floor while the LLM handles borderline out-of-scope questions (`Q13` at `0.605`, `Q14` at `0.656`).
- **Dense-only retrieval**: Pure embedding similarity can occasionally miss exact policy codes (e.g., `FIN-03`, `HR-07`) or rare proper nouns (e.g., `Spendly`, `PeopleHub`).
- **In-memory index rebuilt on startup**: With 58 chunks (~10 KB of text total), startup embedding takes ~1 second, which is ideal here, but a larger corpus would benefit from caching embeddings on disk keyed by content hash.
- **Partial multi-part questions**: If a single user query mixes one answerable question and one unanswerable question, the binary `answered` boolean in the API contract cannot distinguish partial coverage cleanly.

## What I Would Improve Next

1. **Hybrid retrieval (BM25 + dense embeddings with Reciprocal Rank Fusion)**: Combine lexical matching for policy codes, amounts, and tool names with semantic embeddings for paraphrased questions.
2. **Disk-cached embeddings with content hashing**: Persist chunk embeddings keyed by SHA-256 of `policies/*.md` so restarts avoid re-calling the embedding API unless a policy changes.
3. **Query decomposition for complex multi-part questions**: Split compound questions before retrieval so each sub-question gets its own top-k budget when the corpus grows to hundreds of policies.
4. **Expanded adversarial evaluation set**: Add tests for partial-coverage questions, subtle numerical boundary conditions (e.g., exactly 2 sick days vs. 3 sick days, exactly NGN 50,000 vs. NGN 50,001, exactly 12 months vs. 13 months), and prompt-injection attempts.
