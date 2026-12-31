"""The model wrapper used in evaluation: cache, rate limits and pauses."""

import json

import groq
import httpx
import pytest
from langchain_core.messages import HumanMessage

from agents.base import make_output_tool
from agents.schemas import IncidentData
from eval.llm import DAY, EvalLLM, Limits, NotCached, QuotaReached, Session, UsageLog, is_network_error
from tests.fakes import INTAKE, FakeLLM, RateLimit, call

TOOL = make_output_tool("submit_incident_record", "Submit.", IncidentData)


class Clock:
    """A clock that only moves when something sleeps."""

    def __init__(self):
        self.now = 1_000_000.0

    def __call__(self):
        return self.now

    def sleep(self, seconds):
        self.now += seconds


@pytest.fixture
def clock():
    return Clock()


@pytest.fixture
def session(tmp_path, clock):
    return Session(UsageLog(tmp_path / "usage.jsonl", clock), tmp_path / "replies", sleep=clock.sleep)


def reply():
    return call("submit_incident_record", **INTAKE)


def ask(session, *replies, text="A report"):
    """Send one request. Returns the reply and how many times the real model was called."""
    fake = FakeLLM(intake=list(replies))
    answer = EvalLLM(fake, "intake", session).bind_tools([TOOL], tool_choice="x").invoke([HumanMessage(text)])
    return answer, len(fake.calls)


# --- Cache ---


def test_same_request_is_replayed_without_calling_the_model(session):
    first, _ = ask(session, reply())
    session.read_cache = True
    second, model_calls = ask(session)
    assert model_calls == 0
    assert (second.tool_calls, second.usage_metadata) == (first.tool_calls, first.usage_metadata)
    assert session.replayed == 1


def test_changed_prompt_or_settings_calls_the_model_again(session):
    ask(session, reply())
    session.read_cache = True
    assert ask(session, reply(), text="Another report")[1] == 1
    session.settings = {"model": "another-model"}
    assert ask(session, reply())[1] == 1


def test_saved_replies_are_not_read_unless_asked(session):
    ask(session, reply())
    assert ask(session, reply())[1] == 1


def test_repeat_runs_do_not_save(session):
    session.write_cache = False
    ask(session, reply())
    assert not session.cache_dir.exists()


def test_cache_only_never_calls_the_model(session):
    session.read_cache, session.allow_live = True, False
    with pytest.raises(NotCached):
        ask(session, reply())
    assert "never saved" in session.stop_reason


# --- Limits ---


def test_waits_for_the_minute_limit_and_records_the_pause(session, clock):
    session.usage.add(7_900)
    start = clock.now
    ask(session, reply())
    assert clock.now - start == pytest.approx(60, abs=1)
    assert session.paused["intake"] == pytest.approx(60, abs=1)


def test_no_pause_when_there_is_room(session):
    session.usage.add(100)
    ask(session, reply())
    assert session.paused["intake"] == 0


def test_waits_as_long_as_groq_asks_then_continues(session):
    _, model_calls = ask(session, RateLimit(12), reply())
    assert model_calls == 2
    assert session.paused["intake"] == pytest.approx(12, abs=0.1)
    assert session.stop_reason is None


def test_long_wait_means_the_daily_quota_is_used_up(session):
    with pytest.raises(QuotaReached):
        ask(session, RateLimit(3_000))
    assert "daily quota" in session.stop_reason


def test_no_more_requests_after_the_quota_is_used_up(session):
    session.stop_reason = "Groq's daily quota is used up"
    with pytest.raises(QuotaReached):
        ask(session, reply())


def test_wrong_key_is_a_setup_problem(session):
    error = type("AuthError", (Exception,), {"status_code": 401})("bad key")
    with pytest.raises(Exception, match="bad key"):
        ask(session, error)
    assert "check the API key" in session.stop_reason


def groq_error(kind, cause):
    error = getattr(groq, kind)(request=httpx.Request("POST", "https://example.com"))
    error.__cause__ = cause
    return error


@pytest.mark.parametrize(
    ("error", "network"),
    [
        (groq_error("APIConnectionError", httpx.ConnectError("no route")), True),
        (groq_error("APITimeoutError", httpx.ConnectTimeout("no route")), True),
        (groq_error("APITimeoutError", httpx.ReadTimeout("too slow")), False),  # Groq was reached
        (type("ServerError", (Exception,), {"status_code": 503})("busy"), False),
        (ValueError("model broke"), False),
    ],
    ids=["no_connection", "connect_timeout", "slow_answer", "server_error", "app_error"],
)
def test_only_connection_problems_are_network_errors(error, network):
    assert is_network_error(error) is network


def test_other_errors_reach_the_agent_unchanged(session):
    with pytest.raises(ConnectionError):
        ask(session, ConnectionError("network"))
    assert session.stop_reason is None


def test_daily_room_is_remembered_between_runs(session, clock, tmp_path):
    session.limits = Limits(requests_per_day=5)
    assert session.has_room_for_report()
    for _ in range(2):
        session.usage.add(10)
    session.usage = UsageLog(tmp_path / "usage.jsonl", clock)  # as after a restart
    assert not session.has_room_for_report()
    clock.sleep(DAY)
    assert session.has_room_for_report()


def test_saved_reply_records_model_and_date(session):
    session.settings = {"model": "some-model"}
    ask(session, reply())
    saved = json.loads(next(session.cache_dir.iterdir()).read_text("utf-8"))
    assert saved["settings"]["model"] == "some-model"
    assert saved["date"]
