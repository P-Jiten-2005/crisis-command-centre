# Run: baseline-load-40

- Date: 2026-12-31T22:06:38+00:00
- Commit: `81e45cd`
- Model: `stub (no Groq)`
- Sample: 3 runs of 240 incidents, 40 at a time
- Database: postgresql
- Hardware: Windows 11, Intel64 Family 6 Model 158 Stepping 10, GenuineIntel, 12 CPU threads
- Settings: `{"llm_temperature": 0.1, "llm_reasoning_effort": "low", "llm_max_retries": 0, "embedding_model": "sentence-transformers/all-MiniLM-L6-v2", "rag_top_k_incidents": 3, "rag_top_k_protocols": 2, "rag_min_similarity": 0.2, "injection_threshold": 0.7, "memory_window": 0, "stub_delay_seconds": 0.5}`

| Run | Completed per minute (M8) | Seconds | Completed | Failed | Unfinished |
|---|---|---|---|---|---|
| 1 | 0.4 | 277.0 | 2 of 240 | 233 | 5 |
| 2 | 0.3 | 363.5 | 2 of 240 | 231 | 7 |
| 3 | 1.3 | 333.8 | 7 of 240 | 219 | 14 |
| **Median** | **0.4** | | | | |

Failure rate (failed or unfinished): 709 of 720 (98.5%, 95% interval 97.3% to 99.1%).

| Why incidents were not completed | Count |
|---|---|
| submitting: HTTP 500 | 448 |
| looking up the status: HTTP 500 | 199 |
| FAILED: TimeoutError: QueuePool limit of size 5 overflow 10 reached, connection timed out, timeout 30.00 (Background on this error at: https://sqlalche.me/e/21/3o7r) | 8 |
| looking up the status: ReadTimeout | 22 |
| still PROCESSING after 120 s | 5 |
| still RECEIVED after 120 s | 21 |
| submitting: ReadTimeout | 6 |

| Errors in the server log | Count |
|---|---|
| sqlalchemy.exc.TimeoutError: QueuePool limit of size 5 overflow 10 reached, connection timed out, timeout 30.00 (Background on this error at: https://sqlalche.me/e/21/3o7r) | 1789 |

With this load and stub delay, no app can complete more than 1200 per minute.
Real speed is lower, because Groq's limits are not part of this test.
