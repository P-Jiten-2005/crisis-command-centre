# Run: baseline-load

- Date: 2026-12-31T20:56:46+00:00
- Commit: `62ca823`
- Model: `stub (no Groq)`
- Sample: 3 runs of 60 incidents, 10 at a time
- Database: postgresql
- Hardware: Windows 11, Intel64 Family 6 Model 158 Stepping 10, GenuineIntel, 12 CPU threads
- Settings: `{"llm_temperature": 0.1, "llm_reasoning_effort": "low", "llm_max_retries": 0, "embedding_model": "sentence-transformers/all-MiniLM-L6-v2", "rag_top_k_incidents": 3, "rag_top_k_protocols": 2, "rag_min_similarity": 0.2, "injection_threshold": 0.7, "memory_window": 0, "stub_delay_seconds": 0.5}`

| Run | Completed per minute (M8) | Seconds | Completed | Failed | Unfinished |
|---|---|---|---|---|---|
| 1 | 221.8 | 16.2 | 60 of 60 | 0 | 0 |
| 2 | 192.4 | 18.7 | 60 of 60 | 0 | 0 |
| 3 | 184.6 | 19.5 | 60 of 60 | 0 | 0 |
| **Median** | **192.4** | | | | |

Failure rate (failed or unfinished): 0 of 180 (0.0%, 95% interval 0.0% to 2.1%).

With this load and stub delay, no app can complete more than 300 per minute.
Real speed is lower, because Groq's limits are not part of this test.
