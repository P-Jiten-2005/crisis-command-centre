"""Kill test (M7): the stub model, and counting with small examples. No real server is started."""

import json

import pytest

from agents.analysis_agent import AnalysisAgent
from agents.coordinator import CrisisCoordinator
from agents.intake_agent import IntakeAgent
from agents.rag_agent import RAGAgent
from agents.response_agent import ResponseAgent
from db.models import AgentRun, Incident
from eval.recovery import KillRun, kill_moments, parse_args, read_outcomes, remove_incidents, remove_test_reports, score, to_markdown
from eval.stub_server import CALLS_PER_INCIDENT, REPORT, StubLLM
from graph.workflow import CrisisWorkflow
from tests.fakes import FakeKnowledgeBase

# Reuse the API tests' setup: client -> real app -> real agents -> stub model.
from tests.test_api import client, database  # noqa: F401

FACTS = {"model": "stub", "settings": {}, "database": "sqlite", "app_code": "abc", "hardware": "test"}


@pytest.fixture
def pauses():
    return []


@pytest.fixture
def workflow(database, pauses):  # noqa: F811
    llm = StubLLM(delay=0.5, sleep=pauses.append)
    coordinator = CrisisCoordinator(
        IntakeAgent(llm), AnalysisAgent(llm), RAGAgent(llm, FakeKnowledgeBase()), ResponseAgent(llm)
    )
    return CrisisWorkflow(coordinator, database)


def test_stub_model_completes_an_incident_with_a_fixed_delay(client, pauses):  # noqa: F811
    body = client.post("/incident", json={"report": "Flood water is entering homes near the river."}).json()
    assert body["status"] == "COMPLETED"
    assert pauses == [0.5] * CALLS_PER_INCIDENT


def test_kill_moments_are_spread_out_and_always_the_same():
    assert kill_moments(4, 2.0) == [0.5, 1.0, 1.5, 2.0]
    assert kill_moments(20, 2.0) == kill_moments(20, 2.0)


@pytest.fixture
def store(database):  # noqa: F811
    def _store(id, status, *agents):
        with database.session_scope() as session:
            runs = [AgentRun(agent_name=name, status=result) for name, result in agents]
            session.add(Incident(id=id, title=id, description="x", raw_report="x", status=status, agent_runs=runs))

    return _store


def test_outcomes_are_read_only_for_the_given_incidents(database, store):  # noqa: F811
    store("once", "COMPLETED", ("intake", "success"), ("analysis", "success"))
    store("retried", "COMPLETED", ("intake", "error"), ("intake", "success"))  # one success: not processed twice
    store("twice", "COMPLETED", ("intake", "success"), ("intake", "success"))
    store("stuck", "PROCESSING", ("intake", "success"))
    store("someone-else", "PROCESSING")
    statuses, twice = read_outcomes(database, ["once", "retried", "twice", "stuck"])
    assert statuses == {"once": "COMPLETED", "retried": "COMPLETED", "twice": "COMPLETED", "stuck": "PROCESSING"}
    assert twice == ["twice"]


def test_only_own_incidents_are_removed(database, store):  # noqa: F811
    store("mine", "PROCESSING", ("intake", "success"))
    store("other", "PROCESSING")
    remove_incidents(database, ["mine"])
    assert read_outcomes(database, ["mine", "other"])[0] == {"other": "PROCESSING"}


def test_test_reports_without_a_known_id_are_removed_too(client, database, store):  # noqa: F811
    store("other", "COMPLETED")
    client.post("/incident", json={"report": REPORT.format(number=7)})
    remove_test_reports(database)
    with database.session_scope() as session:
        assert [incident.id for incident in session.query(Incident)] == ["other"]


def kill_run(number, at_kill, at_end, twice=()):
    ids = [f"{number}-{n}" for n in range(len(at_end))]
    return KillRun(number, 0.5, dict(zip(ids, at_kill)), dict(zip(ids, at_end)), list(twice))


WORKED_EXAMPLE = [
    kill_run(1, ["PROCESSING", "RECEIVED", "COMPLETED"], ["PROCESSING", "RECEIVED", "COMPLETED"]),
    kill_run(2, ["PROCESSING", "PROCESSING", "PROCESSING"], ["COMPLETED", "FAILED", "COMPLETED"], twice=["2-0"]),
]


def test_worked_example():
    summary = score(WORKED_EXAMPLE)
    counts = {name: (rate["count"], rate["total"]) for name, rate in summary["rates"].items()}
    assert counts == {
        "M7 stuck incidents": (2, 6),
        "M7 runs with at least one stuck incident": (1, 2),  # two stuck in run 1, still one run
        "M7 guard: processed twice": (1, 6),
    }
    assert summary["failed"] == 1  # not stuck, but shown
    assert (summary["finished_before_the_kill"], summary["finished_after_the_restart"]) == (1, 3)


def test_page_shows_both_m7_counts():
    result = {
        "name": "x", "date": "2027-01-01", "commit": "abc", "uncommitted_changes": False, "facts": FACTS,
        "wait_seconds": 30, **score(WORKED_EXAMPLE),
    }
    page = to_markdown(json.loads(json.dumps(result)))
    assert "| M7 stuck incidents | 2 of 6 " in page
    assert "| M7 runs with at least one stuck incident | 1 of 2 " in page


def test_agreed_numbers_are_the_defaults():
    args = parse_args(["baseline"])
    assert (args.runs, args.incidents, args.wait) == (20, 5, 30)
