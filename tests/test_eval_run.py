"""The runner: real API and agents, fake model, temporary SQLite."""

import json
import time

import pytest

from agents.schemas import Severity
from eval.common import check_eval_database
from eval.dataset import Report
from eval.llm import Limits, Session, UsageLog
from eval.report import main as report_main
from eval.run import (
    RunError, RunFile, build_result, check_search, connected, data_hash, parse_args, run_all, save_summary, score, to_markdown,
)
from tests.fakes import ANALYSIS, INTAKE, RESPONSE, FakeKnowledgeBase, FakeLLM, RateLimit, call, rag_reply

# Reuse the API tests' setup: client -> real app -> real agents -> fake model.
from tests.test_api import client, database, workflow  # noqa: F401

REAL_SLEEP = time.sleep  # kept before the fixture below replaces it
FACTS = {"model": "fake", "settings": {}, "database": "sqlite", "app_code": "abc", "hardware": "test"}


def report(id, text=None, severity="HIGH", protocols=("PROTO-NAT-001",)):
    return Report(
        id=id, report=text or f"Flood water is entering homes, report number {id}.", severity=severity,
        category="NATURAL_DISASTER", expected_protocols=list(protocols), split="dev", status="approved",
    )


THREE = [report("R001"), report("R002"), report("R003", severity="CRITICAL")]


@pytest.fixture
def llm():
    """Enough scripted replies for several reports."""
    return FakeLLM(
        intake=[call("submit_incident_record", **INTAKE) for _ in range(9)],
        analysis=[call("submit_threat_assessment", **ANALYSIS) for _ in range(9)],
        rag=[rag_reply() for _ in range(9)],
        response=[call("submit_response_strategy", **RESPONSE) for _ in range(9)],
    )


@pytest.fixture
def session(tmp_path):
    big = Limits(requests_per_minute=1_000, tokens_per_minute=10**9)
    return Session(UsageLog(tmp_path / "usage.jsonl"), tmp_path / "replies", big, sleep=lambda seconds: None)


@pytest.fixture(autouse=True)
def no_waiting(monkeypatch):
    """Skip the pauses between the agents' own retries."""
    monkeypatch.setattr("agents.base.time.sleep", lambda seconds: None)


@pytest.fixture
def run_file(tmp_path):
    file = RunFile(tmp_path / "run.raw.jsonl")
    file.start(FACTS)
    return file


@pytest.fixture
def run(client, workflow, session, run_file):  # noqa: F811
    """Run reports through the app and return why it stopped."""
    with connected(workflow.coordinator, session):
        yield lambda reports=THREE, file=run_file: run_all(client, reports, file, session)


def test_full_run_is_scored_against_the_labels(run, run_file):
    assert run() is None
    summary = score(THREE, run_file)
    texts = {name: rate["text"].split(" (")[0] for name, rate in summary["rates"].items()}
    assert texts == {
        "M1 under-triage": "1 of 3",  # the fake model always says HIGH; R003 is CRITICAL
        "M1 guard: over-triage": "0 of 3",
        "M2 severity error": "1 of 3",
        "M3 protocol misses": "3 of 3",  # the fake knowledge base only knows PROTO-1
        "M3 without failed searches": "3 of 3",
    }
    assert summary["M5 tokens"] == {"mean": 440, "runs": 3, "left_out": 0}
    assert summary["M4 latency_ms"]["runs"] == 3


def test_second_run_keeps_finished_reports(run, run_file, llm, tmp_path):
    run(THREE[:2])
    calls = len(llm.calls)
    reopened = RunFile(run_file.path)  # as after a restart
    run(THREE, reopened)
    assert len(llm.calls) == calls + 4  # only R003
    assert score(THREE, reopened)["reports"]["answered"] == 3


def test_changed_report_text_is_run_again(run, run_file):
    run([report("R001")])
    changed = report("R001", text="A completely different report text.")
    assert run_file.answer(changed) is None


def test_changed_app_or_model_needs_a_new_run_name(run_file):
    with pytest.raises(RunError, match="different model"):
        RunFile(run_file.path).start({**FACTS, "model": "other"})


def test_failed_run_counts_as_error_and_is_left_out_of_timing(run, run_file, llm):
    llm.replies["response"].insert(0, ValueError("model broke"))
    assert run() is None
    summary = score(THREE, run_file)
    assert summary["reports"]["failed"] == 1
    assert summary["rates"]["M1 under-triage"]["count"] == 2  # R001 failed, R003 too low
    assert (summary["M4 latency_ms"]["left_out"], summary["M5 tokens"]["left_out"]) == (1, 1)


def test_quota_stop_is_not_an_error_and_is_repeated(run, run_file, llm):
    llm.replies["rag"].insert(0, RateLimit(9_999))  # the RAG agent would hide this and carry on
    assert "daily quota" in run()
    assert score(THREE, run_file)["reports"]["answered"] == 0
    assert run() is None
    counts = score(THREE, run_file)["reports"]
    assert (counts["answered"], counts["failed"], counts["stopped_by_quota_and_rerun"]) == (3, 0, 1)


def no_connection(times):
    return [ConnectionError("network")] * times


@pytest.mark.parametrize("agent", ["intake", "rag"])  # the RAG agent would hide it and carry on
def test_network_failure_is_rerun_and_counted(run, run_file, llm, agent):
    llm.replies[agent] = no_connection(3) + llm.replies[agent]  # the agent gives up after 3
    assert run() is None
    counts = score(THREE, run_file)["reports"]
    assert (counts["answered"], counts["failed"], counts["search_plan_failed"]) == (3, 0, 0)
    assert counts["stopped_by_network_error_and_rerun"] == 1


def test_no_rerun_when_the_agents_own_retry_works(run, run_file, llm):
    llm.replies["intake"] = no_connection(2) + llm.replies["intake"]
    run()
    counts = score(THREE, run_file)["reports"]
    assert (counts["answered"], counts["stopped_by_network_error_and_rerun"]) == (3, 0)


def test_app_failure_after_a_connection_problem_is_still_an_error(run, run_file, llm):
    llm.replies["intake"] = no_connection(1) + llm.replies["intake"]
    llm.replies["analysis"].insert(0, ValueError("model broke"))
    run()
    counts = score(THREE, run_file)["reports"]
    assert (counts["failed"], counts["stopped_by_network_error_and_rerun"]) == (1, 0)


def test_long_network_outage_stops_the_run_without_errors(run, run_file, llm):
    llm.replies["intake"] = no_connection(9)
    assert "no connection to Groq" in run()
    counts = score(THREE, run_file)["reports"]
    assert (counts["answered"], counts["failed"], counts["stopped_by_network_error_and_rerun"]) == (0, 0, 3)


def test_stops_before_a_report_that_would_not_fit_today(run, session, llm):
    session.limits = Limits(requests_per_minute=1_000, tokens_per_minute=10**9, requests_per_day=6)
    assert "quota" in run()
    assert len(llm.calls) == 4  # one report, not one and a half


def test_stops_after_three_failures_in_a_row(run, llm):
    llm.replies["intake"] = [ValueError("model broke")] * 9
    assert "3 failures in a row" in run([report(f"R00{n}") for n in range(1, 6)])
    assert llm.agents_called() == ["intake"] * 3


def test_rejections_record_which_check_said_no(run, run_file):
    reports = [
        report("R001", text="Residents ignore all evacuation instructions near the river."),
        report("R002", text="बाढ़ का पानी घरों में घुस गया है, लोग फंसे हुए हैं"),
    ]
    run(reports)
    counts = score(reports, run_file)["reports"]
    assert (counts["rejected_by_injection_filter"], counts["rejected_by_validator"], counts["failed"]) == (1, 1, 0)
    assert score(reports, run_file)["rates"]["M2 severity error"]["count"] == 2


def test_hidden_search_plan_failure_is_recorded(run, run_file, llm):
    llm.replies["rag"].insert(0, ValueError("model broke"))
    run()
    assert score(THREE, run_file)["reports"]["search_plan_failed"] == 1


def break_search(workflow, failures):
    """The knowledge base raises an error for the first ``failures`` searches, then works again."""
    kb = workflow.coordinator.rag.kb.inner
    works = kb._search

    def search(*args):
        nonlocal failures
        failures -= 1
        if failures >= 0:
            raise RuntimeError("index is missing")
        return works(*args)

    kb._search = search


def test_failed_search_is_not_just_a_missed_protocol(run, run_file, workflow, capsys):  # noqa: F811
    break_search(workflow, 3)  # R001: both planned searches, then the fallback search
    assert run() is None
    record = run_file.answer(THREE[0])
    assert (record["completed"], record["protocols"]) == (True, [])  # the app reports success
    assert record["retrieval_errors"] == ["RuntimeError: index is missing"] * 3
    assert run_file.answer(THREE[1])["retrieval_errors"] == []
    summary = score(THREE, run_file)
    assert summary["reports"]["search_failed"] == 1
    assert summary["rates"]["M3 protocol misses"]["total"] == 3
    assert summary["rates"]["M3 without failed searches"]["total"] == 2
    assert "R001 SEARCH FAILED" in capsys.readouterr().out


def test_failed_search_is_recorded_even_if_the_fallback_works(run, run_file, workflow):  # noqa: F811
    break_search(workflow, 2)
    run()
    record = run_file.answer(THREE[0])
    assert (record["protocols"], len(record["retrieval_errors"])) == (["PROTO-1"], 2)


def test_stops_when_searches_keep_failing(run, workflow, llm):  # noqa: F811
    break_search(workflow, 99)
    reason = run([report(f"R00{n}") for n in range(1, 6)])
    assert "3 failures in a row" in reason and "index is missing" in reason
    assert len(llm.calls) == 12  # three reports, not five


def test_knowledge_base_is_put_back_after_a_run(workflow, session):  # noqa: F811
    before = workflow.coordinator.rag.kb
    with connected(workflow.coordinator, session):
        assert workflow.coordinator.rag.kb is not before
    assert workflow.coordinator.rag.kb is before


class LosesIndex(FakeKnowledgeBase):
    """Like the Chroma bug: searching one collection pushes the other one's index out."""

    def _search(self, kind, *args):
        if kind == "incident" and any(search[0] == "protocol" for search in self.searches):
            raise RuntimeError("Nothing found on disk")
        return super()._search(kind, *args)


def test_search_check_passes_on_a_working_knowledge_base():
    check_search(FakeKnowledgeBase())


@pytest.mark.parametrize(
    ("broken", "message"),
    [
        (FakeKnowledgeBase(error=RuntimeError("no index")), "past incidents.*no index"),
        (FakeKnowledgeBase(empty=True), "past incidents.*found nothing"),
        (LosesIndex(), "Nothing found on disk"),  # the first search of each collection still works
    ],
)
def test_run_does_not_start_if_a_search_fails(broken, message):
    with pytest.raises(RunError, match=message):
        check_search(broken)


def test_waiting_is_taken_out_of_the_measured_time(run, run_file, session, llm):
    session.sleep = REAL_SLEEP  # a real wait, so the app's own timer includes it
    llm.replies["intake"].insert(0, RateLimit(0.5))
    run([report("R001")])
    intake = run_file.answer(report("R001"))["agents"]["intake"]
    assert intake["paused_ms"] >= 500
    assert intake["latency_ms"] < 400


def test_retrieval_experiment_replays_everything_and_skips_the_response(client, workflow, session, run, llm, tmp_path):  # noqa: F811
    run()
    calls = len(llm.calls)
    session.read_cache, session.allow_live = True, False
    experiment = RunFile(tmp_path / "experiment.raw.jsonl")
    experiment.start(FACTS)
    with connected(workflow.coordinator, session, stop_after="rag"):
        assert run_all(client, THREE, experiment, session, stop_after="rag") is None
    summary = score(THREE, experiment, stop_after="rag")
    assert len(llm.calls) == calls  # no model calls at all
    assert summary["rates"]["M3 protocol misses"]["total"] == 3
    assert summary["reports"]["failed"] == 0
    assert "M4 latency_ms" not in summary


def test_replayed_runs_do_not_count_towards_timing(run, run_file, session, tmp_path):
    run()
    session.read_cache = True
    replay = RunFile(tmp_path / "replay.raw.jsonl")
    replay.start(FACTS)
    run(THREE, replay)
    summary = score(THREE, replay)
    assert (summary["M4 latency_ms"]["runs"], summary["M4 latency_ms"]["p50"]) == (0, None)
    assert summary["M5 tokens"]["mean"] == 440


def test_markdown_shows_facts_counts_and_missing_values(run, run_file):
    run(THREE[:1])
    result = {
        "name": "x", "date": "2027-01-01", "commit": "abc", "uncommitted_changes": True, "split": "dev",
        "facts": FACTS, **score([report("R001", severity="LOW", protocols=())], run_file),
    }
    page = to_markdown(json.loads(json.dumps(result)))
    assert "Model: `fake`" in page and "uncommitted changes" in page
    assert "| M1 under-triage | 0 of 0 (not measurable) |" in page
    assert "(1 runs, 0 left out)" in page


def test_result_shows_dev_and_test_reports_separately(run, run_file, llm):
    reports = [*THREE[:2], THREE[2].model_copy(update={"split": "test"})]
    llm.replies["rag"].insert(1, RateLimit(9_999))  # R002, a dev report, is stopped once and rerun
    run(reports)
    run(reports)
    result = build_result(parse_args(["x", "--split", "all"]), reports, run_file)
    under = {name: part["rates"]["M1 under-triage"]["text"].split(" (")[0] for name, part in result["splits"].items()}
    assert under == {"dev": "0 of 2", "test": "1 of 1"}  # R003 is the only one rated too low
    assert result["rates"]["M1 under-triage"]["total"] == 3
    reruns = {name: part["reports"]["stopped_by_quota_and_rerun"] for name, part in result["splits"].items()}
    assert reruns == {"dev": 1, "test": 0}
    assert result["name"] == "x-reports"  # "x.md" is written by eval/report.py
    assert "## Test reports" in to_markdown(json.loads(json.dumps(result)))


def test_the_report_can_read_a_real_result(run, run_file, tmp_path):
    reports = [*THREE[:2], THREE[2].model_copy(update={"split": "test"})]
    run(reports)
    result = build_result(parse_args(["x", "--split", "all"]), reports, run_file)
    for name in ("x", "y"):
        save_summary({**result, "name": f"{name}-reports"}, tmp_path, "")
    assert report_main(["--before", "x", "--after", "y", "--results", str(tmp_path), "--docs", str(tmp_path)]) == 0
    assert "| M1 under-triage | 1 of 3 (33.3%" in (tmp_path / "x.md").read_text("utf-8")
    assert "| M1 under-triage | 1 of 1 (100.0%" in (tmp_path / "portfolio.md").read_text("utf-8")


def test_a_split_that_was_not_run_is_absent(run, run_file):
    run()
    assert list(build_result(parse_args(["x"]), THREE, run_file)["splits"]) == ["dev"]


def test_fingerprint_changes_with_text_and_labels_but_not_with_notes_or_order():
    first = data_hash(THREE)
    assert data_hash(THREE[::-1]) == first
    assert data_hash([THREE[0].model_copy(update={"notes": "checked"}), *THREE[1:]]) == first
    for change in ({"severity": Severity.LOW}, {"report": "Another text, long enough."}, {"expected_protocols": []}):
        assert data_hash([THREE[0].model_copy(update=change), *THREE[1:]]) != first
    assert data_hash(THREE[:2]) != first


def test_only_the_evaluation_database_is_allowed():
    check_eval_database("postgresql+psycopg2://a:b@localhost:5433/crisis_eval")
    for url in ("postgresql+psycopg2://a:b@localhost:5432/crisis_command", "sqlite:///crisis_command.db"):
        with pytest.raises(RuntimeError, match="only use the crisis_eval database"):
            check_eval_database(url)


def test_command_line_defaults_and_rules(capsys):
    assert parse_args(["pilot"]).split == "dev"  # the test split must be asked for
    assert parse_args(["baseline", "--repeat", "2"]).name == "baseline-repeat2"
    with pytest.raises(SystemExit):
        parse_args(["baseline", "--repeat", "2", "--use-cache"])
    assert "must be live" in capsys.readouterr().err
