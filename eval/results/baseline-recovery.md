# Run: baseline-recovery

- Date: 2026-12-31T21:15:14+00:00
- Commit: `62ca823`
- Model: `stub (no Groq)`
- Sample: 20 runs, 100 incidents
- Database: postgresql
- Hardware: Windows 11, Intel64 Family 6 Model 158 Stepping 10, GenuineIntel, 12 CPU threads
- Settings: `{"llm_temperature": 0.1, "llm_reasoning_effort": "low", "llm_max_retries": 0, "embedding_model": "sentence-transformers/all-MiniLM-L6-v2", "rag_top_k_incidents": 3, "rag_top_k_protocols": 2, "rag_min_similarity": 0.2, "injection_threshold": 0.7, "memory_window": 0, "stub_delay_seconds": 0.5}`

The app was killed while it worked, started again, and given 30 seconds.

| Metric | Result |
|---|---|
| M7 stuck incidents | 100 of 100 (100.0%, 95% interval 96.3% to 100.0%) |
| M7 runs with at least one stuck incident | 20 of 20 (100.0%, 95% interval 83.9% to 100.0%) |
| M7 guard: processed twice | 0 of 100 (0.0%, 95% interval 0.0% to 3.7%) |
| Failed (not stuck) | 0 |
| Finished before the kill | 0 |
| Finished after the restart | 0 |

| Run | Killed after | Finished before the kill | Stuck | Processed twice |
|---|---|---|---|---|
| 1 | 0.1 s | 0 | 5 of 5 | 0 |
| 2 | 0.2 s | 0 | 5 of 5 | 0 |
| 3 | 0.3 s | 0 | 5 of 5 | 0 |
| 4 | 0.4 s | 0 | 5 of 5 | 0 |
| 5 | 0.5 s | 0 | 5 of 5 | 0 |
| 6 | 0.6 s | 0 | 5 of 5 | 0 |
| 7 | 0.7 s | 0 | 5 of 5 | 0 |
| 8 | 0.8 s | 0 | 5 of 5 | 0 |
| 9 | 0.9 s | 0 | 5 of 5 | 0 |
| 10 | 1.0 s | 0 | 5 of 5 | 0 |
| 11 | 1.1 s | 0 | 5 of 5 | 0 |
| 12 | 1.2 s | 0 | 5 of 5 | 0 |
| 13 | 1.3 s | 0 | 5 of 5 | 0 |
| 14 | 1.4 s | 0 | 5 of 5 | 0 |
| 15 | 1.5 s | 0 | 5 of 5 | 0 |
| 16 | 1.6 s | 0 | 5 of 5 | 0 |
| 17 | 1.7 s | 0 | 5 of 5 | 0 |
| 18 | 1.8 s | 0 | 5 of 5 | 0 |
| 19 | 1.9 s | 0 | 5 of 5 | 0 |
| 20 | 2.0 s | 0 | 5 of 5 | 0 |

Killed after: seconds after the last incident was submitted.
The intervals for incidents are approximate, because incidents in one run are killed together.
