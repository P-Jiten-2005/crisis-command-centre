"""Send the labelled reports through the real API, one at a time, and measure M1 to M5.

Start the evaluation database first::

    docker compose -f eval/docker-compose.yml up -d --wait

Then, for example::

    python -m eval.run baseline --limit 30                    # pilot: 30 dev reports
    python -m eval.run baseline --split all                   # the rest; finished reports are kept
    python -m eval.run baseline --repeat 2 --limit 10         # variation: always live
    python -m eval.run rerank --use-cache --stop-after rag    # retrieval experiment without Groq

If the daily quota runs out, run the same command again later. It continues where it stopped.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from eval.common import CACHE_DIR, RESULTS_DIR, git_facts, run_facts, use_eval_environment
from eval.dataset import REPORTS_FILE, DatasetError, Report, load_approved
from eval.llm import EvalLLM, Limits, Session, UsageLog
from eval.metrics import (
    ReportResult, mean_tokens, nearest_rank, over_triage, percentile, protocol_misses, severity_errors, timed_runs,
    under_triage,
)

AGENTS = ("intake", "analysis", "rag", "response")
MAX_FAILURES_IN_A_ROW = 3
REJECTED_BY = {422: "validator", 400: "injection_filter"}


class RunError(RuntimeError):
    """The run cannot start or continue."""


# --- Connecting to the app ---


def wrap_agents(coordinator: Any, session: Session, stop_after_rag: bool = False) -> None:
    """Put :class:`EvalLLM` between each agent and its model. App files are not changed."""
    for name in AGENTS:
        agent = getattr(coordinator, name)
        agent.llm = EvalLLM(agent.llm, name, session)
    if stop_after_rag:
        coordinator.response = lambda state: {"errors": []}  # does nothing
        coordinator.graph = coordinator._build_graph()


def run_report(client: Any, report: Report, session: Session, stop_after_rag: bool = False) -> dict[str, Any]:
    """Submit one report and return what the system answered."""
    session.start_report()
    response = client.post("/incident", json={"report": report.report})
    record: dict[str, Any] = {
        "id": report.id,
        "report_hash": report_hash(report),
        "date": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    if session.stop_reason:
        return {**record, "discarded": session.stop_reason}
    if response.status_code in REJECTED_BY:
        return {**record, "completed": False, "stopped_by": REJECTED_BY[response.status_code]}
    if response.status_code != 201:
        return {**record, "completed": False, "error": f"HTTP {response.status_code}"}

    body = response.json()
    runs = {run["agent_name"]: run for run in body["agent_runs"]}
    context = body["retrieved_context"]
    agents = {
        name: {
            "latency_ms": round(max(0.0, run["latency_ms"] - session.paused[name] * 1000), 1),
            "paused_ms": round(session.paused[name] * 1000, 1),
            "tokens": run["total_tokens"],
            "llm_calls": run["llm_calls"],
            "status": run["status"],
        }
        for name, run in runs.items()
        if not (stop_after_rag and name == "response")
    }
    if stop_after_rag:
        completed = body["severity"] is not None and runs.get("rag", {}).get("status") == "success"
    else:
        completed = body["status"] == "COMPLETED"
    return {
        **record,
        "completed": completed,
        "severity": body["severity"],
        "category": body["category"],
        "protocols": [d["doc_id"] for d in (context or {}).get("protocols", [])],
        "latency_ms": round(sum(a["latency_ms"] for a in agents.values()), 1),
        "tokens": sum(a["tokens"] for a in agents.values()),
        "live": session.replayed == 0,
        # The app hides this: the search plan failed and the fallback search was used.
        "search_plan_failed": "rag" in runs and runs["rag"]["llm_calls"] == 0,
        "agents": agents,
        "error": None if completed else body["error"],
    }


# --- Result files ---


def report_hash(report: Report) -> str:
    """Changes when the report text changes, so an old answer is not reused."""
    return hashlib.sha256(report.report.encode()).hexdigest()[:12]


class RunFile:
    """The raw answers of one run. Labels are not stored: they are read when scoring."""

    def __init__(self, path: Path) -> None:
        self.path = path
        lines = path.read_text("utf-8").splitlines() if path.exists() else []
        rows = [json.loads(line) for line in lines if line.strip()]
        self.facts: dict[str, Any] | None = rows[0]["facts"] if rows else None
        self.records = rows[1:]

    def start(self, facts: dict[str, Any]) -> None:
        """Begin the file, or check that nothing important changed since it was begun."""
        if self.facts is None:
            self.facts = facts
            self._append({"facts": facts})
            return
        changed = [key for key in facts if facts[key] != self.facts.get(key)]
        if changed:
            raise RunError(f"{self.path.name} was made with a different {', '.join(changed)}. Use a new run name.")

    def add(self, record: dict[str, Any]) -> None:
        """Save one answer straight away, so a crash loses at most one report."""
        self.records.append(record)
        self._append(record)

    def answer(self, report: Report) -> dict[str, Any] | None:
        """The latest usable answer for this exact report text."""
        for record in reversed(self.records):
            if (record["id"], record["report_hash"]) == (report.id, report_hash(report)) and "discarded" not in record:
                return record
        return None

    def _append(self, row: dict[str, Any]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8", newline="\n") as file:
            file.write(json.dumps(row, ensure_ascii=False) + "\n")


# --- Running ---


def run_all(
    client: Any, reports: list[Report], run_file: RunFile, session: Session, stop_after_rag: bool = False
) -> str | None:
    """Run every report that has no answer yet. Returns why it stopped early, or ``None``."""
    failures = 0
    for number, report in enumerate(reports, start=1):
        if run_file.answer(report):
            continue
        if session.allow_live and not session.read_cache and not session.has_room_for_report():
            return "today's Groq quota is used up"
        record = run_report(client, report, session, stop_after_rag)
        run_file.add(record)
        if "discarded" in record:
            return record["discarded"]
        outcome = "ok" if record["completed"] else record.get("stopped_by") or "FAILED"
        print(f"[{number}/{len(reports)}] {report.id} {outcome}", flush=True)  # no severity: labels stay unbiased
        failures = failures + 1 if outcome == "FAILED" else 0
        if failures == MAX_FAILURES_IN_A_ROW:
            return f"{failures} failures in a row. Last error: {record['error']}"
    return None


# --- Scoring ---


def score(reports: list[Report], run_file: RunFile, stop_after_rag: bool = False) -> dict[str, Any]:
    """Compare the answers with the labels."""
    pairs = [(report, run_file.answer(report)) for report in reports]
    results = [
        ReportResult(
            id=report.id,
            expected_severity=report.severity,
            actual_severity=_severity(answer.get("severity")),
            expected_protocols=report.expected_protocols,
            found_protocols=answer.get("protocols", []),
            completed=answer["completed"],
            latency_ms=answer.get("latency_ms", 0.0),
            tokens=answer.get("tokens", 0),
            live=answer.get("live", True),
        )
        for report, answer in pairs
        if answer
    ]
    answers = [answer for _, answer in pairs if answer]
    timed = [a for a, r in zip(answers, results) if r.completed and r.live]
    completed = [r for r in results if r.completed]
    rates = {
        "M1 under-triage": under_triage(results),
        "M1 guard: over-triage": over_triage(results),
        "M2 severity error": severity_errors(results),
        "M3 protocol misses": protocol_misses(results),
    }
    summary: dict[str, Any] = {
        "reports": {
            "selected": len(reports),
            "answered": len(results),
            "failed": sum(not a["completed"] and "stopped_by" not in a for a in answers),
            "rejected_by_validator": sum(a.get("stopped_by") == "validator" for a in answers),
            "rejected_by_injection_filter": sum(a.get("stopped_by") == "injection_filter" for a in answers),
            "search_plan_failed": sum(a.get("search_plan_failed", False) for a in answers),
            "stopped_by_quota_and_repeated": sum("discarded" in r for r in run_file.records),
        },
        "rates": {
            name: {"count": r.count, "total": r.total, "value": r.value, "interval": r.interval, "text": str(r)}
            for name, r in rates.items()
        },
    }
    if not stop_after_rag:  # without the response agent, time and tokens would be too low
        summary["M4 latency_ms"] = {
            "p50": percentile(results, 50),
            "p95": percentile(results, 95),
            "runs": len(timed_runs(results)),
            "left_out": len(results) - len(timed_runs(results)),
            "agents": {
                name: {p: nearest_rank([a["agents"][name]["latency_ms"] for a in timed], int(p[1:])) for p in ("p50", "p95")}
                for name in AGENTS
            },
        }
        summary["M5 tokens"] = {
            "mean": mean_tokens(results),
            "runs": len(completed),
            "left_out": len(results) - len(completed),
        }
    return summary


def _severity(value: str | None) -> Any:
    from agents.schemas import Severity

    return Severity(value) if value else None


def to_markdown(result: dict[str, Any]) -> str:
    """The summary as a readable page."""
    counts, facts = result["reports"], result["facts"]
    changes = " (with uncommitted changes)" if result["uncommitted_changes"] else ""
    lines = [
        f"# Run: {result['name']}",
        "",
        f"- Date: {result['date']}",
        f"- Commit: `{result['commit']}`{changes}",
        f"- Model: `{facts['model']}`",
        f"- Reports: {counts['answered']} of {counts['selected']} answered (split: {result['split']})",
        f"- Database: {facts['database']}",
        f"- Hardware: {facts['hardware']}",
        f"- Settings: `{json.dumps(facts['settings'])}`",
        "",
        "| Metric | Result |",
        "|---|---|",
        *(f"| {name} | {rate['text']} |" for name, rate in result["rates"].items()),
    ]
    if "M4 latency_ms" in result:
        time_, tokens = result["M4 latency_ms"], result["M5 tokens"]
        lines += [
            f"| M4 time per incident | p50 {_seconds(time_['p50'])}, p95 {_seconds(time_['p95'])} "
            f"({time_['runs']} runs, {time_['left_out']} left out) |",
            *(
                f"| M4 {name} agent | p50 {_seconds(t['p50'])}, p95 {_seconds(t['p95'])} |"
                for name, t in time_["agents"].items()
            ),
            f"| M5 tokens per incident | {_number(tokens['mean'])} "
            f"({tokens['runs']} runs, {tokens['left_out']} left out) |",
        ]
    lines += ["", "| Reports | Count |", "|---|---|"]
    lines += [f"| {name.replace('_', ' ')} | {count} |" for name, count in counts.items()]
    lines += [
        "",
        "Failed and rejected reports count as errors in M1 to M3 and are left out of M4 and M5.",
        "Waiting for Groq's rate limit is not part of the times.",
        "The reports are self-written, in English, and weighted towards HIGH and CRITICAL. They are not real emergency data.",
        "",
    ]
    return "\n".join(lines)


def _seconds(milliseconds: float | None) -> str:
    return "not measurable" if milliseconds is None else f"{milliseconds / 1000:.1f} s"


def _number(value: float | None) -> str:
    return "not measurable" if value is None else f"{value:,.0f}"


def save_summary(result: dict[str, Any], folder: Path) -> None:
    """Write the summary as JSON and markdown."""
    folder.mkdir(parents=True, exist_ok=True)
    (folder / f"{result['name']}.json").write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", "utf-8")
    (folder / f"{result['name']}.md").write_text(to_markdown(result), "utf-8")


# --- Command line ---


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Read and check the command line."""
    parser = argparse.ArgumentParser(description="Measure M1 to M5 on the approved reports.")
    parser.add_argument("name", help="name of the run, for example: baseline")
    parser.add_argument("--split", choices=("dev", "test", "all"), default="dev", help="default: dev")
    parser.add_argument("--limit", type=int, help="only the first N approved reports")
    parser.add_argument("--repeat", type=int, default=1, help="2 or 3 to measure variation; never uses the cache")
    parser.add_argument("--use-cache", action="store_true", help="replay saved replies when the request is unchanged")
    parser.add_argument("--cache-only", action="store_true", help="never call Groq")
    parser.add_argument("--stop-after", choices=("rag",), help="skip the response agent (M1 to M3 only)")
    parser.add_argument("--requests-per-day", type=int, default=Limits.requests_per_day)
    parser.add_argument("--reports", type=Path, default=REPORTS_FILE)
    parser.add_argument("--results", type=Path, default=RESULTS_DIR)
    args = parser.parse_args(argv)
    args.use_cache = args.use_cache or args.cache_only
    if args.repeat > 1 and args.use_cache:
        parser.error("repeat runs must be live, so they cannot use the cache")
    if args.repeat > 1:
        args.name = f"{args.name}-repeat{args.repeat}"
    return args


def main(argv: list[str] | None = None) -> int:
    """Run, score and save. Returns the exit code."""
    args = parse_args(argv)
    try:
        reports = load_approved(args.reports, None if args.split == "all" else args.split)[: args.limit]
    except DatasetError as exc:
        print(f"Problems in {args.reports}:\n{exc}")
        return 1
    if not reports:
        print("No approved reports to run. See eval/README.md.")
        return 1

    use_eval_environment()
    from fastapi.testclient import TestClient

    from api.main import app
    from config import get_settings
    from graph.workflow import get_workflow

    facts = {**run_facts(get_settings()), "stop_after": args.stop_after, "used_cache": args.use_cache}
    session = Session(
        usage=UsageLog(CACHE_DIR / "usage.jsonl"),
        cache_dir=CACHE_DIR / "replies",
        limits=Limits(requests_per_day=args.requests_per_day),
        settings={key: facts["settings"][key] for key in ("llm_temperature", "llm_reasoning_effort")}
        | {"model": facts["model"]},
        read_cache=args.use_cache,
        write_cache=args.repeat == 1,
        allow_live=not args.cache_only,
    )
    run_file = RunFile(args.results / f"{args.name}.raw.jsonl")
    try:
        run_file.start(facts)
    except RunError as exc:
        print(exc)
        return 1
    with TestClient(app, raise_server_exceptions=False) as client:  # "with" runs the app's normal startup
        wrap_agents(get_workflow().coordinator, session, args.stop_after == "rag")
        stopped = run_all(client, reports, run_file, session, args.stop_after == "rag")

    result = {
        "name": args.name,
        "date": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        **git_facts(),
        "split": args.split,
        "facts": facts,
        **score(reports, run_file, args.stop_after == "rag"),
    }
    save_summary(result, args.results)
    answered = result["reports"]["answered"]
    print(f"{answered} of {len(reports)} reports answered. Summary: {args.results / (args.name + '.md')}")
    if stopped:
        print(f"Stopped early: {stopped}. Run the same command again to continue.")
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
