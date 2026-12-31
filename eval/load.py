"""Load test (M8): how many incidents does the app finish per minute? Uses a stub model with a fixed delay, no Groq.

Start the evaluation database first (see eval/README.md). Then::

    python -m eval.load baseline

A fixed number of senders each submit an incident, wait until it is finished, then submit the next one. The incidents
are processed in the background, so the same test also works once a job queue replaces the background tasks.
"""

from __future__ import annotations

import argparse
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from statistics import median
from typing import Any

import httpx

from eval.common import RESULTS_DIR, git_facts, use_eval_environment
from eval.metrics import Rate
from eval.run import RunError, facts_markdown, rate_facts, save_summary
from eval.stub_server import CALLS_PER_INCIDENT, FINISHED, REPORT, STUB_DELAY, StubServer, stub_facts

INCIDENT_TIMEOUT = 120  # seconds until an incident counts as unfinished


@dataclass(frozen=True)
class LoadRun:
    """What happened to all incidents of one load test."""

    completed: int
    failed: int  # rejected, FAILED, or no answer from the API
    unfinished: int
    seconds: float  # from the first submission until the last incident ended
    ids: list[str]

    @property
    def total(self) -> int:
        """All incidents that were sent."""
        return self.completed + self.failed + self.unfinished

    @property
    def per_minute(self) -> float:
        """M8: completed incidents per minute."""
        return self.completed / self.seconds * 60


def run_load(
    client: httpx.Client, total: int, at_a_time: int, poll: float = 0.05, timeout: float = INCIDENT_TIMEOUT
) -> LoadRun:
    """Send ``total`` incidents, never more than ``at_a_time`` at once."""
    ids: list[str] = []

    def send(number: int) -> str:
        """Submit one incident and wait until it is finished."""
        try:
            deadline = time.monotonic() + timeout
            report = {"report": REPORT.format(number=number)}
            response = client.post("/incident", params={"run_async": "true"}, json=report)
            response.raise_for_status()
            id = response.json()["id"]
            ids.append(id)
            while time.monotonic() < deadline:
                response = client.get(f"/incidents/{id}")
                response.raise_for_status()
                status = response.json()["status"]
                if status in FINISHED:
                    return "completed" if status == "COMPLETED" else "failed"
                time.sleep(poll)
            return "unfinished"
        except httpx.HTTPError:
            return "failed"

    started = time.perf_counter()
    with ThreadPoolExecutor(at_a_time) as senders:
        outcomes = list(senders.map(send, range(total)))
    seconds = time.perf_counter() - started
    return LoadRun(outcomes.count("completed"), outcomes.count("failed"), outcomes.count("unfinished"), seconds, ids)


# --- Scoring ---


def score(runs: list[LoadRun]) -> dict[str, Any]:
    """Every run, and the median."""
    not_completed = Rate(sum(run.failed + run.unfinished for run in runs), sum(run.total for run in runs))
    return {
        "runs": [{**asdict(run), "total": run.total, "per_minute": run.per_minute} for run in runs],
        "M8 median per minute": median(run.per_minute for run in runs),
        "not_completed": rate_facts(not_completed),
    }


def ceiling(at_a_time: int) -> float:
    """Incidents per minute if the app itself took no time at all, only the stub's delay."""
    return at_a_time * 60 / (STUB_DELAY * CALLS_PER_INCIDENT)


def to_markdown(result: dict[str, Any]) -> str:
    """The summary as a readable page."""
    runs = result["runs"]
    lines = [
        *facts_markdown(
            result, f"{len(runs)} runs of {runs[0]['total']} incidents, {result['at_a_time']} at a time"
        ),
        "| Run | Completed per minute (M8) | Seconds | Completed | Failed | Unfinished |",
        "|---|---|---|---|---|---|",
        *(
            f"| {number} | {run['per_minute']:.1f} | {run['seconds']:.1f} | {run['completed']} of {run['total']} "
            f"| {run['failed']} | {run['unfinished']} |"
            for number, run in enumerate(runs, start=1)
        ),
        f"| **Median** | **{result['M8 median per minute']:.1f}** | | | | |",
        "",
        f"Failure rate (failed or unfinished): {result['not_completed']['text']}.",
        "",
        f"With this load and stub delay, no app can complete more than {result['ceiling_per_minute']:.0f} per minute.",
        "Real speed is lower, because Groq's limits are not part of this test.",
        "",
    ]
    return "\n".join(lines)


# --- Command line ---


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Read and check the command line."""
    parser = argparse.ArgumentParser(description="Measure M8: incidents completed per minute with a stub model.")
    parser.add_argument("name", help="name of the run, for example: baseline")
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--incidents", type=int, default=60, help="incidents per run")
    parser.add_argument("--at-a-time", type=int, default=10)
    parser.add_argument("--results", type=Path, default=RESULTS_DIR)
    args = parser.parse_args(argv)
    if min(args.runs, args.incidents, args.at_a_time) < 1:
        parser.error("runs, incidents and at-a-time must be at least 1")
    return args


def main(argv: list[str] | None = None) -> int:
    """Run, score and save. Returns the exit code."""
    args = parse_args(argv)
    use_eval_environment()
    from db.database import get_database
    from eval.recovery import remove_incidents

    source = git_facts()  # before the runs, so it describes the code that was tested
    runs = []
    try:
        for number in range(1, args.runs + 1):
            with StubServer() as server:  # a new process for every run
                run = run_load(server.client, args.incidents, args.at_a_time)
            remove_incidents(get_database(), run.ids)
            runs.append(run)
            print(f"[{number}/{args.runs}] {run.per_minute:.1f} per minute, {run.completed} of {run.total}", flush=True)
    except RunError as exc:
        print(f"{exc}\nStopped after {len(runs)} runs. Nothing was saved.")
        return 1
    result = {
        "name": f"{args.name}-load",
        "date": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        **source,
        "facts": stub_facts(),
        "at_a_time": args.at_a_time,
        "ceiling_per_minute": ceiling(args.at_a_time),
        **score(runs),
    }
    save_summary(result, args.results, to_markdown(result))
    print(f"Summary: {args.results / (result['name'] + '.md')}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
