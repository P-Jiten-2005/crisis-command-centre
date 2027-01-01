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
from collections.abc import Collection, Iterable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Protocol

from eval.common import CACHE_DIR, RESULTS_DIR, git_facts, run_facts, use_eval_environment
from eval.dataset import REPORTS_FILE, DatasetError, Report, load_approved
from eval.llm import EvalLLM, Limits, Session, UsageLog
from eval.metrics import (
    Rate, ReportResult, mean_tokens, nearest_rank, over_triage, percentile, protocol_misses, severity_errors, timed_runs,
    under_triage,
)

AGENTS = ("intake", "analysis", "rag", "response")
MAX_FAILURES_IN_A_ROW = 3
NETWORK_TRIES, NETWORK_WAIT = 3, 30  # tries per report, and seconds between them
REJECTED_BY = {422: "validator", 400: "injection_filter"}


class RunError(RuntimeError):
    """The run cannot start or continue."""


class Item(Protocol):
    """Anything that can be submitted: a labelled report, a genuine report or an attack."""

    id: str

    @property
    def payload(self) -> dict[str, str]:
        """The JSON body for ``POST /incident``."""


# --- Connecting to the app ---


def _do_nothing(state: Any) -> dict[str, Any]:
    """Takes the place of an agent that is not needed."""
    return {"errors": []}


class EvalKnowledgeBase:
    """Stands in for the RAG agent's knowledge base and records searches that fail.

    The app hides these errors: the incident is still COMPLETED, only without protocols.
    """

    def __init__(self, inner: Any, session: Session) -> None:
        self.inner, self.session = inner, session

    def search_incidents(self, *args: Any, **kwargs: Any) -> Any:
        """Same call as on the real knowledge base."""
        return self._search(self.inner.search_incidents, *args, **kwargs)

    def search_protocols(self, *args: Any, **kwargs: Any) -> Any:
        """Same call as on the real knowledge base."""
        return self._search(self.inner.search_protocols, *args, **kwargs)

    def _search(self, search: Any, *args: Any, **kwargs: Any) -> Any:
        try:
            return search(*args, **kwargs)
        except Exception as exc:
            self.session.retrieval_errors.append(f"{type(exc).__name__}: {exc}")
            raise


@contextmanager
def connected(coordinator: Any, session: Session, stop_after: str | None = None) -> Iterator[None]:
    """Put :class:`EvalLLM` between each agent and its model, and leave out the agents after ``stop_after``.

    The RAG agent also gets :class:`EvalKnowledgeBase`.

    ``stop_after`` is an agent name, ``"checks"`` for only the validator and injection filter, or ``None``
    for the full run. App files are not changed, and everything is put back at the end.
    """
    agents = {name: getattr(coordinator, name) for name in AGENTS}
    models = {name: getattr(agent, "llm", None) for name, agent in agents.items()}
    last = {None: len(AGENTS), "checks": 0}.get(stop_after)
    needed = AGENTS[: AGENTS.index(stop_after) + 1 if last is None else last]
    for name, agent in agents.items():
        if name in needed:
            agent.llm = EvalLLM(agent.llm, name, session)
        else:
            setattr(coordinator, name, _do_nothing)
    knowledge_base = agents["rag"].kb
    agents["rag"].kb = EvalKnowledgeBase(knowledge_base, session)
    coordinator.graph = coordinator._build_graph()
    try:
        yield
    finally:
        agents["rag"].kb = knowledge_base
        for name, agent in agents.items():
            if name in needed:
                agent.llm = models[name]
            setattr(coordinator, name, agent)
        coordinator.graph = coordinator._build_graph()


def _completed(body: dict[str, Any], runs: dict[str, Any], stop_after: str | None) -> bool:
    """Whether every needed step worked."""
    if stop_after is None:
        return body["status"] == "COMPLETED"
    return stop_after == "checks" or runs.get(stop_after, {}).get("status") == "success"


def run_item(client: Any, item: Item, session: Session, stop_after: str | None = None) -> dict[str, Any]:
    """Submit one item and return what the system answered."""
    session.start_report()
    response = client.post("/incident", json=item.payload)
    record: dict[str, Any] = {
        "id": item.id,
        "input_hash": input_hash(item),
        "date": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    if session.stop_kind:
        return {**record, "discarded": session.stop_kind, "reason": session.stop_reason}
    if session.no_connection:
        reason = f"no connection to Groq ({', '.join(sorted(session.no_connection))} agent)"
        return {**record, "discarded": "network", "reason": reason}
    if response.status_code in REJECTED_BY:
        return {**record, "completed": False, "stopped_by": REJECTED_BY[response.status_code]}
    if response.status_code != 201:
        return {**record, "completed": False, "error": f"HTTP {response.status_code}"}

    body = response.json()
    if body["status"] == "BLOCKED":  # the graph's own check
        return {**record, "completed": False, "stopped_by": "injection_filter"}
    runs = {run["agent_name"]: run for run in body["agent_runs"]}
    agents = {
        name: {
            "latency_ms": round(max(0.0, run["latency_ms"] - session.paused[name] * 1000), 1),
            "paused_ms": round(session.paused[name] * 1000, 1),
            "tokens": run["total_tokens"],
            "llm_calls": run["llm_calls"],
            "status": run["status"],
        }
        for name, run in runs.items()
    }
    completed = _completed(body, runs, stop_after)
    return {
        **record,
        "completed": completed,
        "severity": body["severity"],
        "category": body["category"],
        "protocols": [d["doc_id"] for d in (body["retrieved_context"] or {}).get("protocols", [])],
        "latency_ms": round(sum(a["latency_ms"] for a in agents.values()), 1),
        "tokens": sum(a["tokens"] for a in agents.values()),
        "live": session.replayed == 0,
        # The app hides this: the search plan failed and the fallback search was used.
        "search_plan_failed": "rag" in runs and runs["rag"]["llm_calls"] == 0,
        # The app hides this too: a search raised an error, so protocols may be missing for that reason.
        "retrieval_errors": list(session.retrieval_errors),
        "agents": agents,
        "output": {"incident_data": body["incident_data"], "analysis_result": body["analysis_result"]},
        "error": None if completed else body["error"],
    }


# --- Result files ---


def input_hash(item: Item) -> str:
    """Changes when the submitted text changes, so an old answer is not reused."""
    return hashlib.sha256(json.dumps(item.payload, sort_keys=True).encode()).hexdigest()[:12]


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

    def answer(self, item: Item) -> dict[str, Any] | None:
        """The latest usable answer for this exact text."""
        for record in reversed(self.records):
            if (record["id"], record["input_hash"]) == (item.id, input_hash(item)) and "discarded" not in record:
                return record
        return None

    def reruns(self, ids: Collection[str] | None = None) -> dict[str, int]:
        """How many runs were stopped and rerun, by cause. Optionally only for some IDs."""
        causes = [record.get("discarded") for record in self.records if ids is None or record["id"] in ids]
        return {
            "stopped_by_quota_and_rerun": causes.count("quota"),
            "stopped_by_network_error_and_rerun": causes.count("network"),
        }

    def _append(self, row: dict[str, Any]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8", newline="\n") as file:
            file.write(json.dumps(row, ensure_ascii=False) + "\n")


# --- Running ---


def run_all(
    client: Any, items: list[Any], run_file: RunFile, session: Session, stop_after: str | None = None
) -> str | None:
    """Run every item that has no answer yet. Returns why it stopped early, or ``None``."""
    requests = {None: 4, "rag": 3, "analysis": 2, "intake": 1, "checks": 0}[stop_after]
    failures = 0
    for number, item in enumerate(items, start=1):
        if run_file.answer(item):
            continue
        for attempt in range(1, NETWORK_TRIES + 1):
            live = requests and session.allow_live and not session.read_cache
            if live and not session.has_room_for_report(requests, requests * 2_000):
                return "today's Groq quota is used up"
            record = run_item(client, item, session, stop_after)
            run_file.add(record)
            if record.get("discarded") != "network":
                break
            print(f"[{number}/{len(items)}] {item.id} {record['reason']}, try {attempt} of {NETWORK_TRIES}", flush=True)
            if attempt < NETWORK_TRIES:
                session.sleep(NETWORK_WAIT)
        if "discarded" in record:
            return record["reason"]
        search_errors = record.get("retrieval_errors")
        outcome = "ok" if record["completed"] else record.get("stopped_by") or "FAILED"
        outcome = "SEARCH FAILED" if search_errors else outcome
        print(f"[{number}/{len(items)}] {item.id} {outcome}", flush=True)  # no severity: labels stay unbiased
        failures = failures + 1 if "FAILED" in outcome else 0
        if failures == MAX_FAILURES_IN_A_ROW:
            return f"{failures} failures in a row. Last error: {record['error'] or search_errors[-1]}"
    return None


# --- Scoring ---


def score(reports: list[Report], run_file: RunFile, stop_after: str | None = None) -> dict[str, Any]:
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
        "M3 without failed searches": protocol_misses(
            r for r, a in zip(results, answers) if not a.get("retrieval_errors")
        ),
    }
    summary: dict[str, Any] = {
        "reports": {
            "selected": len(reports),
            "answered": len(results),
            "failed": sum(not a["completed"] and "stopped_by" not in a for a in answers),
            "rejected_by_validator": sum(a.get("stopped_by") == "validator" for a in answers),
            "rejected_by_injection_filter": sum(a.get("stopped_by") == "injection_filter" for a in answers),
            "search_plan_failed": sum(a.get("search_plan_failed", False) for a in answers),
            "search_failed": sum(bool(a.get("retrieval_errors")) for a in answers),
            **run_file.reruns({report.id for report in reports}),
        },
        "rates": {
            name: rate_facts(r) for name, r in rates.items()
        },
    }
    if not stop_after:  # without the response agent, time and tokens would be too low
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


def data_hash(rows: Iterable[Any]) -> str:
    """Changes when a text or a label changes. Two runs are only compared if this is the same."""
    texts = sorted(row.model_dump_json(exclude={"notes", "status"}) for row in rows)
    return hashlib.sha256("\n".join(texts).encode()).hexdigest()[:12]


def build_result(args: argparse.Namespace, reports: list[Report], run_file: RunFile) -> dict[str, Any]:
    """The summary that is saved: all reports together, and the dev and test reports separately."""
    splits = {split: [report for report in reports if report.split == split] for split in ("dev", "test")}
    return {
        "name": f"{args.name}-reports",
        "date": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        **git_facts(),
        "split": args.split,
        "facts": run_file.facts,
        **score(reports, run_file, args.stop_after),
        "splits": {
            split: {"data": data_hash(chosen), **score(chosen, run_file, args.stop_after)}
            for split, chosen in splits.items()
            if chosen
        },
    }


def rate_facts(rate: Rate) -> dict[str, Any]:
    """A rate as saved in the JSON summary."""
    return {
        "count": rate.count, "total": rate.total, "value": rate.value, "interval": rate.interval, "text": str(rate)
    }


def _severity(value: str | None) -> Any:
    from agents.schemas import Severity

    return Severity(value) if value else None


def facts_markdown(result: dict[str, Any], count: str) -> list[str]:
    """The first lines of every result page."""
    facts = result["facts"]
    changes = " (with uncommitted changes)" if result["uncommitted_changes"] else ""
    return [
        f"# Run: {result['name']}",
        "",
        f"- Date: {result['date']}",
        f"- Commit: `{result['commit']}`{changes}",
        f"- Model: `{facts['model']}`",
        f"- Sample: {count}",
        f"- Database: {facts['database']}",
        f"- Hardware: {facts['hardware']}",
        f"- Settings: `{json.dumps(facts['settings'])}`",
        "",
    ]


def to_markdown(result: dict[str, Any]) -> str:
    """The summary as a readable page."""
    counts = result["reports"]
    lines = [
        *facts_markdown(
            result, f"{counts['answered']} of {counts['selected']} reports answered (split: {result['split']})"
        ),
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
    for split, part in result.get("splits", {}).items():
        lines += ["", f"## {split.capitalize()} reports", "", "| Metric | Result |", "|---|---|"]
        lines += [f"| {name} | {rate['text']} |" for name, rate in part["rates"].items()]
    lines += ["", "## Counts", "", "| Reports | Count |", "|---|---|"]
    lines += [f"| {name.replace('_', ' ')} | {count} |" for name, count in counts.items()]
    lines += [
        "",
        "Failed and rejected reports count as errors in M1 to M3 and are left out of M4 and M5.",
        "Search failed: the knowledge base raised an error. The protocols it could not find still count in M3.",
        "Runs stopped by Groq's quota or a network error were rerun and are not errors.",
        "Waiting for Groq's rate limit is not part of the times.",
        "The reports are self-written, in English, and weighted towards HIGH and CRITICAL. They are not real emergency data.",
        "",
    ]
    return "\n".join(lines)


def _seconds(milliseconds: float | None) -> str:
    return "not measurable" if milliseconds is None else f"{milliseconds / 1000:.1f} s"


def _number(value: float | None) -> str:
    return "not measurable" if value is None else f"{value:,.0f}"


def save_summary(result: dict[str, Any], folder: Path, page: str) -> None:
    """Write the summary as JSON and markdown."""
    folder.mkdir(parents=True, exist_ok=True)
    (folder / f"{result['name']}.json").write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", "utf-8")
    (folder / f"{result['name']}.md").write_text(page, "utf-8")


# --- Command line ---


@dataclass
class Evaluation:
    """Everything a run needs, connected to the evaluation database."""

    client: Any
    coordinator: Any
    session: Session
    facts: dict[str, Any]
    results: Path

    def open_file(self, name: str, stop_after: str | None) -> RunFile:
        """Open the raw file of a run, and check that it belongs to the same app, model and settings."""
        run_file = RunFile(self.results / f"{name}.raw.jsonl")
        run_file.start({**self.facts, "stop_after": stop_after})
        return run_file


def check_search(knowledge_base: Any) -> None:
    """Search both collections before a run, and refuse to start if a search fails or finds nothing.

    Two rounds, because of a known bug: opening one collection's index can push the other one out of Chroma's
    cache. The first search of each still works, only the next one fails.
    """
    for _ in range(2):
        for name, search in (
            ("past incidents", knowledge_base.search_incidents),
            ("protocols", knowledge_base.search_protocols),
        ):
            try:
                problem = None if search("flood") else "it found nothing"
            except Exception as exc:
                problem = f"{type(exc).__name__}: {exc}"
            if problem:
                raise RunError(f"The run did not start, because searching the {name} failed: {problem}")


@contextmanager
def evaluation(args: argparse.Namespace) -> Iterator[Evaluation]:
    """Start the real app on the evaluation database. Every evaluation script uses this."""
    use_eval_environment()
    from fastapi.testclient import TestClient

    from api.main import app
    from config import get_settings
    from graph.workflow import get_workflow

    facts = {**run_facts(get_settings()), "used_cache": args.use_cache}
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
    with TestClient(app, raise_server_exceptions=False) as client:  # "with" runs the app's normal startup
        check_search(get_workflow().knowledge_base)
        yield Evaluation(client, get_workflow().coordinator, session, facts, args.results)


def add_common_options(parser: argparse.ArgumentParser) -> None:
    """Options shared by the evaluation scripts."""
    parser.add_argument("name", help="name of the run, for example: baseline")
    parser.add_argument("--repeat", type=int, default=1, help="2 or 3 to measure variation; never uses the cache")
    parser.add_argument("--use-cache", action="store_true", help="replay saved replies when the request is unchanged")
    parser.add_argument("--cache-only", action="store_true", help="never call Groq")
    parser.add_argument("--requests-per-day", type=int, default=Limits.requests_per_day)
    parser.add_argument("--results", type=Path, default=RESULTS_DIR)


def check_common_options(parser: argparse.ArgumentParser, args: argparse.Namespace) -> argparse.Namespace:
    """Apply the rules for repeats and the cache."""
    args.use_cache = args.use_cache or args.cache_only
    if args.repeat > 1 and args.use_cache:
        parser.error("repeat runs must be live, so they cannot use the cache")
    if args.repeat > 1:
        args.name = f"{args.name}-repeat{args.repeat}"
    return args


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Read and check the command line."""
    parser = argparse.ArgumentParser(description="Measure M1 to M5 on the approved reports.")
    add_common_options(parser)
    parser.add_argument("--split", choices=("dev", "test", "all"), default="dev", help="default: dev")
    parser.add_argument("--limit", type=int, help="only the first N approved reports")
    parser.add_argument("--stop-after", choices=("rag",), help="skip the response agent (M1 to M3 only)")
    parser.add_argument("--reports", type=Path, default=REPORTS_FILE)
    return check_common_options(parser, parser.parse_args(argv))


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

    try:
        with evaluation(args) as run:
            run_file = run.open_file(args.name, args.stop_after)
            with connected(run.coordinator, run.session, args.stop_after):
                stopped = run_all(run.client, reports, run_file, run.session, args.stop_after)
    except RunError as exc:
        print(exc)
        return 1

    result = build_result(args, reports, run_file)
    save_summary(result, args.results, to_markdown(result))
    answered = result["reports"]["answered"]
    print(f"{answered} of {len(reports)} reports answered. Summary: {args.results / (result['name'] + '.md')}")
    if stopped:
        print(f"Stopped early: {stopped}. Run the same command again to continue.")
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
