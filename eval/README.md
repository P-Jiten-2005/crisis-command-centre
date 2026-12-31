# Evaluation data: format and labelling guide

The system is scored against these labels, so the labels decide what "correct" means.
All reports are written for this project. They are not real emergency data.

## Rules

1. Label before you see what the system answers. Never change a label because the system disagreed.
   If a label is simply wrong, fix it, say why in `notes`, and score every run again.
2. Label only what the report says, not what might also be true.
3. Only rows with `"status": "approved"` are scored. Drafts start as `"unreviewed"`.
4. Do not reuse events from `knowledge_base/data/incidents.json`. The system would find its own answer.
5. No real names, phone numbers or addresses. This repository is public. City and area names are fine.
6. The `test` split is for the end of a phase. Do not read its results while tuning.

## Format

`eval/data/reports.jsonl` has one JSON object per line (split over lines here to make it readable):

```json
{
  "id": "R001",
  "report": "Water from the river has entered ground-floor homes in our street and is still rising. Two families are stuck on a roof.",
  "severity": "CRITICAL",
  "category": "NATURAL_DISASTER",
  "expected_protocols": ["PROTO-NAT-001"],
  "split": "dev",
  "status": "unreviewed",
  "notes": "People stranded, water still rising: imminent threat to life"
}
```

| Field | Values |
|---|---|
| `id` | Unique: `R001`, `R002`, ... |
| `report` | 20 to 10,000 characters |
| `severity` | `LOW`, `MEDIUM`, `HIGH`, `CRITICAL` |
| `category` | `CYBER_ATTACK`, `NATURAL_DISASTER`, `INFRASTRUCTURE_FAILURE`, `PUBLIC_SAFETY`, `OTHER` |
| `expected_protocols` | 0 to 2 protocol IDs. Use `[]` if none fits; the report is then left out of M3 |
| `split` | `dev` or `test`. Choose it when you write the report and never move it |
| `status` | `unreviewed` or `approved` |
| `notes` | Why you chose this label, especially when it was a close call |

In a draft, `severity`, `category` and `expected_protocols` are `null`, which means "not labelled yet".
Replace every `null` before you set `status` to `approved`. Then check the file:

```bash
python -m eval.dataset
```

## Choosing the severity

These are the definitions the system is given (`SEVERITY_RUBRIC` in `agents/analysis_agent.py`), shortened.
Go from the top and stop at the first match.

| Severity | Choose it when the report describes |
|---|---|
| `CRITICAL` | Deaths, an imminent threat to life, or failure of critical infrastructure (hospital, power grid, water, emergency number) for a large population |
| `HIGH` | Serious injuries, a significant risk to the public, large-scale disruption, a major data breach, or something quickly getting worse |
| `MEDIUM` | A local, limited or contained problem, or minor injuries or illness without deaths |
| `LOW` | A minor or possible problem, no injuries, handled by routine work |

If you hesitate between two levels, pick one, write "close call: HIGH or CRITICAL" in `notes`, and treat similar reports the same way.

## Choosing the protocols

Pick what a responder would need first. Most reports need one.

| ID | Category | Applies to |
|---|---|---|
| `PROTO-CYB-001` | CYBER_ATTACK | Ransomware, Malware, Data Extortion |
| `PROTO-CYB-002` | CYBER_ATTACK | Distributed Denial of Service, Service Disruption |
| `PROTO-CYB-003` | CYBER_ATTACK | Data Breach, Unauthorized Access, Insider Threat, Supply Chain Attack |
| `PROTO-OT-001` | CYBER_ATTACK | Industrial Control System Intrusion, SCADA Compromise |
| `PROTO-NAT-001` | NATURAL_DISASTER | Riverine Flood, Flash Flood, Storm Surge, Hurricane |
| `PROTO-NAT-002` | NATURAL_DISASTER | Earthquake, Structural Collapse |
| `PROTO-NAT-003` | NATURAL_DISASTER | Wildfire, Smoke Event |
| `PROTO-INF-001` | INFRASTRUCTURE_FAILURE | Power Grid Failure, Water System Contamination, Telecommunications Outage, Winter Storm |
| `PROTO-PS-001` | PUBLIC_SAFETY | Active Shooter, Terrorism, Mass Casualty Incident, Crowd Crush |
| `PROTO-PS-002` | PUBLIC_SAFETY | Hazardous Materials Release, Chemical Spill, Toxic Plume |
| `PROTO-PS-003` | PUBLIC_SAFETY | Public Health Outbreak, Foodborne Illness, Infectious Disease |

## What to write

Suggested mix. M1 only counts HIGH and CRITICAL reports, so there are more of those than in real life.

| Severity | Pilot (dev) | All 150 | of which dev | of which test |
|---|---|---|---|---|
| LOW | 6 | 30 | 20 | 10 |
| MEDIUM | 8 | 40 | 27 | 13 |
| HIGH | 8 | 40 | 27 | 13 |
| CRITICAL | 8 | 40 | 26 | 14 |
| **Total** | **30** | **150** | **100** | **50** |

- Every category appears at every severity where that makes sense.
- Include close calls, typos, short panicked messages, long calm ones, and Indian places and numbers (PIN codes, `1,00,000`).
- Include harm that did not happen ("no injuries, nobody trapped").
- Write these reports in English. Reports only in Hindi or Telugu are rejected today, so here they would turn a
  language problem into severity errors. They go in `eval/benign.jsonl`, where that rejection is measured.

## Running an evaluation

Docker Desktop must be running. The evaluation uses its own database and knowledge base, never the app's.

```bash
docker compose -f eval/docker-compose.yml up -d --wait
python -m eval.run baseline --limit 30              # pilot: the first 30 approved dev reports
python -m eval.run baseline --split all             # all reports; finished ones are kept
python -m eval.run baseline --repeat 2 --limit 10   # variation: always live
docker compose -f eval/docker-compose.yml stop      # when done; keeps the data
```

- When Groq's daily quota runs out, the run stops. Run the same command the next day to continue.
- Results go to `eval/results/`: `<name>.md` to read, `<name>.json` for the report, `<name>.raw.jsonl` with every answer.
- Saved replies are in `eval/cache/`, which is not in Git. Keep it: Phase 4 replays it, and rebuilding it costs days of quota.
