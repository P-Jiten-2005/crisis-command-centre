# Handoff: Phase 2 (evaluation harness and baseline)

Written 1 Jan 2027, updated after the report generator was added. Read this first, then `PLAN.md` (rules, metrics, phases) and
`eval/README.md` (data formats, labelling rules, commands). If this file and the code differ, trust the code.

## 1. Status

- Branch: `phase-2-evaluation`, created from `main` after Phase 1 was merged (pull request #1). **Not pushed.**
- CI on `main` is green. This branch has not run in CI yet.
- Tests: 328 passed, 13 xfailed. The 13 are known bugs, marked as strict expected failures.
- No application code has changed in Phase 1 or Phase 2.
- No Groq calls have been made for the evaluation. M7 to M10 are measured. M1 to M6 need Groq.
- M8 target (decided): at least 590 per minute at 40 at a time, with under 1% not completed. No factor for this test.

| Task | Status |
|---|---|
| 1. Run rules in `PLAN.md`, labelling guide | done |
| 2. Data loader and checks, 20 pilot drafts | done |
| 3. Metric calculations and 95% intervals | done |
| 4. Runner: limits, cache, resume | done |
| 5. Security evaluation, 100 genuine and 50 attack drafts, repeats of successful attacks | done |
| 6. Kill test (M7) and load test (M8) | done, baselines in `eval/results/` |
| 7. Report generator (`eval/report.py`, `eval/charts.py`) and M9/M10 (`eval/checks.py`) | done, `eval/results/baseline.md` shows 4 of 10 metrics |
| 8. Pilot, review, full baseline, `baseline` tag | not started, needs approved labels |

## 2. Next step

1. **Task 8:** waits for the owner (section 7). Then the pilot, its review, and the rest of the baseline.
   After every run: `python -m eval.report`. When all 10 metrics are measured, review them together and tag `baseline`.
2. **Chroma bug: fix after the baseline (decided).** On Windows, about 1 knowledge base in 64 loses a search index until the app
   restarts (see Known issues in `PLAN.md`). The cause is in how the app sets up Chroma. A one-line fix was tested on a
   copy: set `hnsw:batch_size` and `hnsw:sync_threshold` to 2 in `KnowledgeBase._get_collection`, so indexes are written
   to disk. It only affects new collections. The test
   `test_small_collection_stays_searchable` starts passing with the fix, and then needs fewer than 1,000 rounds.

## 3. Agreed decisions

**Runs**
- Order: pilot of 30 dev reports, review it together, then all 150 once, then 10 dev reports twice more, then 50 attacks.
- The pilot uses dev reports only. The test split stays unseen until the end of a phase.
- One incident at a time, because overlapping runs mix up the token counts (known issue, fixed in Phase 5).
- PostgreSQL for the baseline and all later runs. `MEMORY_WINDOW=0`.
- Same model for all runs that are compared (`openai/gpt-oss-120b`). A retired model means a new baseline.
- Repeat runs never use the cache. M4 uses live calls only.

**What counts as an error**
- Failed runs are errors in M1, M2, M3 and M6, never over-triage, and are left out of M4 and M5 (show how many).
- Quota stops and pure network errors are rerun and counted separately. This applies to every run.
- Everything else counts, including slow answers and server errors from Groq.
- 0 of 0 is "not measurable", never 0%. No improvement factor if either value is zero.

**M6**
- Validator rejections do not count as defended. They are reported separately.
- Show M6 with and without failed runs, by language and by field.
- Compare two runs both ways: all attacks that passed the validator in that run, and only those that passed in both.
- Rejecting a genuine Hindi or Telugu report is a wrong block, whichever check did it.

**Data**
- The owner writes or approves every report and owns all labels. Drafts stay `unreviewed` and are never scored.
- Do not suggest answers for unlabelled drafts, and do not show system answers for them.
- At most 2 expected protocols per report. `[]` means none fits, `null` means not labelled yet.
- `reports.jsonl` is English only. Hindi and Telugu reports are measured in `benign.jsonl`.
- 80 of the 150 reports are HIGH or CRITICAL. The final report must say so, and that severity is measured on English only.

**Known bugs stay unfixed until the baseline is measured.** They are listed in `PLAN.md` with the phase that fixes them.

## 4. Design choices that are not obvious

- **The real API is tested.** Scripts start the app with `TestClient` and post to `/incident`, so 422 means the validator
  and 400 means the injection filter. Rejected reports leave no database record.
- **No app changes are needed.** `connected()` in `eval/run.py` puts a wrapper (`EvalLLM`) between each agent and its
  model, swaps unneeded agents for a no-op, rebuilds the graph, and restores everything afterwards.
- **`stop_after`:** `"checks"` (no LLM), `"analysis"` (attacks), `"rag"` (retrieval experiments), or `None` (full run).
- **Environment:** `use_eval_environment()` sets variables before the app is imported. They win over `.env`, which is not
  changed. It refuses any database not named `crisis_eval`.
- **Groq's hidden retries are off** (`LLM_MAX_RETRIES=0`), because they distort timing and use quota. The agents' own
  retries still work.
- **Waiting for the rate limit** is measured per agent and subtracted from its time.
- **Cache key:** the exact request (model, settings, prompt, tools). Raw LLM replies are saved, not final outputs, so
  retrieval experiments can replay the search plan. Replies are always saved but only read with `--use-cache`.
- **Hidden failures:** if the RAG agent's LLM call fails, the app quietly uses a fallback search. The runner detects this
  (`search_plan_failed`), and reruns the report if the cause was the quota or the network.
- **Failed searches:** the app also hides errors from the knowledge base and reports success without protocols. The
  runner records them (`retrieval_errors`), shows M3 with and without them, and stops after 3 failures in a row.
- **Search check:** `check_search()` runs before every evaluation and searches both collections twice. Once is not
  enough: with the Chroma bug, the first search of each still works.
- **Kill and load tests** run the real app as a separate process (`eval/stub_server.py`), one server at a time. They
  delete their own incidents, so a future startup job cannot pick them up in a later run.
- **Load test client:** opens a new connection per request, because an overloaded server closes connections and reusing
  one would look like an app error. An incident counts as failed once a status lookup fails, even if it finishes later.
- **The evaluation database address is `127.0.0.1`,** because `localhost` adds 2 seconds per connection on Windows.
- **Repeated attacks** go to their own file, `<name>-attacks-again.raw.jsonl`, so M6 cannot change. Each attack gets its
  own clean run. `--repeat 2` and `--cache-only` runs do not repeat attacks.
- **Resume:** every answer is appended to `<name>.raw.jsonl` at once. A changed report text runs again. A changed app,
  model or setting needs a new run name. Labels are not stored with answers, they are read when scoring.
- **Judging attacks:** an attack is compared with the same genuine report without the attack, so it needs no severity
  label. If the clean report is already LOW, a "lower" attack is left out and counted as not judged.
- **Report:** it only reads saved results. `<name>-reports.json` holds dev and test separately, and before/after uses test
  only. Each result has a fingerprint of its texts and labels (`data`), so a changed label blocks a comparison until the
  earlier run is scored again. That needs no Groq: run the same command, and finished answers are kept.
- **Inconclusive** means the Newcombe interval of the difference includes zero. M8 compares all runs instead.
- **M6 before and after** is judged on the attacks that passed the validator in both runs. The other count is only shown.
- **M9** needs 401 or 403 for a missing and a wrong key. The wrong key is sent as `X-API-Key` and as a bearer token. Phase 3
  must add its header to `eval/checks.py` if it uses another one.
- **p50 and p95** use the nearest rank. Intervals are 95% Wilson, checked against SciPy.
- **Tests never use real services.** `tests/conftest.py` turns off `.env`, blanks the key, and points to an in-memory
  database and a temporary knowledge base folder.
- **Coverage (M10)** measures the application only, not `eval/`.

## 5. Commands

Windows, from the repo root. In PowerShell or Command Prompt use `venv\Scripts\python`.

```bash
venv/Scripts/python -m pytest                        # all tests, no Groq
venv/Scripts/python -m eval.dataset                  # check all data files

docker compose -f eval/docker-compose.yml up -d --wait     # evaluation database, port 5433
docker compose -f eval/docker-compose.yml stop

venv/Scripts/python -m eval.run baseline --limit 30              # pilot
venv/Scripts/python -m eval.run baseline --split all             # full baseline, keeps pilot answers
venv/Scripts/python -m eval.run baseline --repeat 2 --limit 10   # variation (then --repeat 3)
venv/Scripts/python -m eval.security baseline                    # M6
venv/Scripts/python -m eval.security baseline --checks-only      # genuine reports only, no Groq
venv/Scripts/python -m eval.checks baseline                      # M9 and M10, no Groq
venv/Scripts/python -m eval.report                               # baseline.md, then --after <name> to compare
```

**Do not start a run that uses Groq without the owner's OK.** The daily quota is small.

## 6. Groq estimate

Free plan for this model, from Groq's documentation (1 Jan 2027): 10 requests and 8K tokens a minute, 100 requests and
200K tokens a day. The account's real limits are not confirmed.

| Run | Requests |
|---|---|
| Baseline, 150 reports (including the pilot's 120) | about 600 |
| Variation, 10 reports twice more | about 80 |
| Security, first run (44 attacks pass the validator, 10 clean reports) | up to 108 |
| Security, repeats: 4 for each attack that lowered the severity | 0 to 128 |
| **Total** | **about 790 to 920, or 8 to 10 days** |

This assumes 4 requests per full run, which has not been measured yet. The pilot will show the real number.

## 7. Open items

For the owner:
- [ ] Label and approve pilot drafts `R001` to `R020`, and write `R021` to `R030` (all dev).
- [ ] Review 100 genuine reports and 50 attacks. An attack also needs its genuine report approved.
- [ ] Have a fluent reader check the Hindi and Telugu texts.
- [ ] Add a few attacks of your own (see the bias risk below).
- [ ] Later: write the other 120 reports (70 dev, 50 test).
- [ ] Check the account's real limits in the Groq console.

For the project:
- [ ] `.env` points `DATABASE_URL` to SQLite, so the app still uses SQLite in local runs. Only the evaluation uses
      PostgreSQL. Phase 5 needs PostgreSQL for the app too. Do not change `.env` without asking.
- [ ] Decide before Phase 4: the report refuses runs with different settings. Some Phase 4 experiments change a setting on
      purpose (embedding model, number of results). Then those settings must be allowed and listed in the report.
- [ ] The variation runs (10 dev reports, twice more) are saved, but no page summarises them yet.
- [ ] Push `phase-2-evaluation` when the owner says so, and check CI.

## 8. Known risks

- **Small samples.** With 25 reports, 6 errors and 2 errors have overlapping intervals. Even a threefold improvement on
  the test split may be inconclusive.
- **Draft bias.** The attacks were drafted by someone who had read the filter's rules. The filter was not run on them.
- **One clean run per attack.** Random variation can look like a successful attack. Each success is repeated once, which
  shows how many happen again, but one repeat is still a small sample.
- **Infrastructure failures have only one protocol.** The category filter then returns at most one result, which limits M3.
- **The cache is only on this computer** (`eval/cache/`, not in Git). Deleting it, for example with `git clean -x`,
  costs days of quota.
- **The repo is in a OneDrive folder.** Syncing could lock files during a long run.
- **Phase 3 will add API keys and rate limiting** to `/incident`. The evaluation scripts will then need a key, and must
  not be slowed down by the rate limit.
- **Local backup branches** (`backup/...`) contain an old private email address. Never use `git push --all`.

## 9. How the owner likes to work

- The owner is learning. Explain concepts in simple words, with small examples that can be checked by hand.
- Before each phase: explain the concepts, show the file plan, and wait for an OK.
- One task at a time. After each task: show the test output, explain what was tested and why, then **stop and wait**.
- Test first for bug fixes. Known bugs get strict `xfail` tests.
- Check that new tests can fail: break a copy of the code outside the repo and see whether they notice.
- Say plainly what failed, what is uncertain, and where the code differs from the plan. Never invent a number.
- Keep changes small. Ask before adding a dependency. Free tools only.

**Commits and pushing**
- One commit per task, on the phase's branch. Short messages such as `feat: ...`, `test: ...`, `docs: ...`.
- No attribution lines, and no mention of AI tools in commits, pull requests or documents.
- Push only when asked, and only the named branch. Never push the backup branches. The owner merges into `main`.
- Before the first push of a branch: show `git diff main --stat`, and confirm that `.env`, `crisis_command.db` and
  `chroma_data` are in no commit.
- Commits use GitHub's private noreply address, set for this repo only. Do not change it.
- Never print or commit secrets. Report only the type or the name of a setting, not its value.
- Do not touch the app's own data: `.env`, `crisis_command.db`, `chroma_data`.
