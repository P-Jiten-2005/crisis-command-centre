# Run: baseline-checks

- Date: 2027-01-01T05:12:46+00:00
- Commit: `5b89417`
- Model: `none (fake model in the tests)`
- Sample: 3 endpoints, 1303 lines of application code
- Database: sqlite
- Hardware: Windows 11, Intel64 Family 6 Model 158 Stepping 10, GenuineIntel, 12 CPU threads
- Settings: `{}`

| Metric | Result |
|---|---|
| M9 protected endpoints | 0 of 3 |
| M10 line coverage | 93.0% (1212 of 1303 lines) |
| Test files at the start of the project (`6996001`) | 0 |

| Endpoint | Rejects a missing and a wrong key |
|---|---|
| POST /incident | no |
| GET /incidents | no |
| GET /incidents/{id} | no |
