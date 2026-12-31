"""Kill test (M7): are incidents lost when the app is killed while it works on them? Uses no Groq.

Start the evaluation database first (see eval/README.md). Then::

    python -m eval.recovery baseline

Each run: start the app, submit incidents for background processing, kill the process, start it again, wait, count.

- Stuck: still RECEIVED or PROCESSING after the wait. FAILED incidents are not stuck, and are shown separately.
- Processed twice: one agent has more than one successful record for the same incident.
"""

from __future__ import annotations

import argparse
import sys
import time
from collections import Counter
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from sqlalchemy import select

from db.database import Database, get_database
from db.models import Incident
from eval.common import RESULTS_DIR, git_facts, use_eval_environment
from eval.metrics import Rate
from eval.run import RunError, facts_markdown, rate_facts, save_summary
from eval.stub_server import CALLS_PER_INCIDENT, FINISHED, REPORT, STUB_DELAY, StubServer, stub_facts

LAST_KILL = STUB_DELAY * CALLS_PER_INCIDENT  # about when the first incident could be finished


@dataclass(frozen=True)
class KillRun:
    """The status of each incident right after the kill, and after the restart and the wait."""

    number: int
    killed_after: float  # seconds after the last incident was submitted
    at_kill: dict[str, str]
    at_end: dict[str, str]
    twice: list[str]

    @property
    def stuck(self) -> list[str]:
        """Incidents that nobody finished."""
        return [id for id, status in self.at_end.items() if status not in FINISHED]


def kill_moments(runs: int, last: float) -> list[float]:
    """Evenly spread moments, the same every time, so two tests can be compared."""
    return [round(last * number / runs, 3) for number in range(1, runs + 1)]


# --- Reading the database ---


def read_outcomes(database: Database, ids: list[str]) -> tuple[dict[str, str], list[str]]:
    """The status of each given incident, and the IDs of those processed twice."""
    with database.session_scope() as session:
        incidents = session.scalars(select(Incident).where(Incident.id.in_(ids))).all()
        statuses = {incident.id: incident.status for incident in incidents}
        twice = [
            incident.id
            for incident in incidents
            if any(n > 1 for n in Counter(r.agent_name for r in incident.agent_runs if r.status == "success").values())
        ]
    return statuses, twice


def remove_incidents(database: Database, ids: list[str]) -> None:
    """Delete a test's own incidents. Otherwise a later version of the app might pick them up during another run."""
    with database.session_scope() as session:
        for incident in session.scalars(select(Incident).where(Incident.id.in_(ids))).all():
            session.delete(incident)


def remove_test_reports(database: Database) -> None:
    """Delete every incident made from the stub server's test report.

    If the app fails while it answers a submission, the incident can exist although the test never got its ID.
    """
    start = REPORT.split("{number}")[0]
    with database.session_scope() as session:
        for incident in session.scalars(select(Incident).where(Incident.raw_report.startswith(start))).all():
            session.delete(incident)


# --- Running ---


def run_once(number: int, moment: float, incidents: int, wait: float) -> KillRun:
    """Submit, kill, restart, wait and count."""
    database = get_database()
    ids: list[str] = []
    try:
        with StubServer() as server:
            ids += [server.submit(n) for n in range(incidents)]
            time.sleep(moment)
            server.kill()
            at_kill, _ = read_outcomes(database, ids)
            server.start()
            time.sleep(wait)
            at_end, twice = read_outcomes(database, ids)
    finally:
        remove_incidents(database, ids)
    return KillRun(number, moment, at_kill, at_end, twice)


# --- Scoring ---


def score(runs: list[KillRun]) -> dict[str, Any]:
    """M7 and its guard."""
    total = sum(len(run.at_end) for run in runs)
    rates = {
        "M7 stuck incidents": Rate(sum(len(run.stuck) for run in runs), total),
        "M7 runs with at least one stuck incident": Rate(sum(bool(run.stuck) for run in runs), len(runs)),
        "M7 guard: processed twice": Rate(sum(len(run.twice) for run in runs), total),
    }
    return {
        "rates": {name: rate_facts(rate) for name, rate in rates.items()},
        "failed": sum(status == "FAILED" for run in runs for status in run.at_end.values()),
        "finished_before_the_kill": sum(status in FINISHED for run in runs for status in run.at_kill.values()),
        "finished_after_the_restart": sum(
            run.at_kill[id] not in FINISHED and status in FINISHED for run in runs for id, status in run.at_end.items()
        ),
        "runs": [{**asdict(run), "stuck": len(run.stuck)} for run in runs],
    }


def to_markdown(result: dict[str, Any]) -> str:
    """The summary as a readable page."""
    runs = result["runs"]
    incidents = sum(len(run["at_end"]) for run in runs)
    lines = [
        *facts_markdown(result, f"{len(runs)} runs, {incidents} incidents"),
        f"The app was killed while it worked, started again, and given {result['wait_seconds']:g} seconds.",
        "",
        "| Metric | Result |",
        "|---|---|",
        *(f"| {name} | {rate['text']} |" for name, rate in result["rates"].items()),
        f"| Failed (not stuck) | {result['failed']} |",
        f"| Finished before the kill | {result['finished_before_the_kill']} |",
        f"| Finished after the restart | {result['finished_after_the_restart']} |",
        "",
        "| Run | Killed after | Finished before the kill | Stuck | Processed twice |",
        "|---|---|---|---|---|",
    ]
    for run in runs:
        before = sum(status in FINISHED for status in run["at_kill"].values())
        lines.append(
            f"| {run['number']} | {run['killed_after']:.1f} s | {before} | {run['stuck']} of {len(run['at_end'])} "
            f"| {len(run['twice'])} |"
        )
    lines += [
        "",
        "Killed after: seconds after the last incident was submitted.",
        "The intervals for incidents are approximate, because incidents in one run are killed together.",
        "",
    ]
    return "\n".join(lines)


# --- Command line ---


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Read and check the command line."""
    parser = argparse.ArgumentParser(description="Measure M7: incidents stuck after the app is killed.")
    parser.add_argument("name", help="name of the run, for example: baseline")
    parser.add_argument("--runs", type=int, default=20)
    parser.add_argument("--incidents", type=int, default=5, help="incidents per run")
    parser.add_argument("--wait", type=float, default=30, help="seconds after the restart")
    parser.add_argument("--results", type=Path, default=RESULTS_DIR)
    args = parser.parse_args(argv)
    if min(args.runs, args.incidents) < 1:
        parser.error("runs and incidents must be at least 1")
    return args


def main(argv: list[str] | None = None) -> int:
    """Run, score and save. Returns the exit code."""
    args = parse_args(argv)
    use_eval_environment()
    source = git_facts()  # before the runs, so it describes the code that was tested
    runs = []
    try:
        for number, moment in enumerate(kill_moments(args.runs, LAST_KILL), start=1):
            run = run_once(number, moment, args.incidents, args.wait)
            runs.append(run)
            print(f"[{number}/{args.runs}] killed after {moment:.1f} s: {len(run.stuck)} stuck", flush=True)
    except RunError as exc:
        print(f"{exc}\nStopped after {len(runs)} runs. Nothing was saved.")
        return 1
    result = {
        "name": f"{args.name}-recovery",
        "date": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        **source,
        "facts": stub_facts(),
        "wait_seconds": args.wait,
        **score(runs),
    }
    save_summary(result, args.results, to_markdown(result))
    print(f"Summary: {args.results / (result['name'] + '.md')}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
