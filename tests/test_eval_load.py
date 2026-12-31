"""Load test (M8): calculations and the load itself, against a fake API. No real server is started."""

import json
import threading

import httpx
import pytest

from eval.load import LoadRun, ceiling, error_lines, parse_args, result_name, run_load, score, to_markdown

FACTS = {"model": "stub", "settings": {}, "database": "sqlite", "app_code": "abc", "hardware": "test"}


class FakeApi:
    """Answers like the real API. Each incident is finished on the second time it is looked up."""

    def __init__(self, final=(), rejected=0):
        self.final, self.rejected = dict(final), rejected
        self.lock, self.seen, self.open, self.most_open = threading.Lock(), {}, 0, 0

    def handler(self, request):
        with self.lock:
            if request.method == "POST":
                assert request.url.params["run_async"] == "true"
                number = len(self.seen)
                self.seen[number] = 0
                if number < self.rejected:
                    return httpx.Response(500)
                self.open += 1
                self.most_open = max(self.most_open, self.open)
                return httpx.Response(202, json={"id": str(number), "status": "RECEIVED"})
            number = int(request.url.path.split("/")[-1])
            self.seen[number] += 1
            status = self.final.get(number, "COMPLETED") if self.seen[number] == 2 else "PROCESSING"
            self.open -= status != "PROCESSING"
            error = "response: model broke" if status == "FAILED" else None
            return httpx.Response(200, json={"id": str(number), "status": status, "error": error})

    def client(self):
        return httpx.Client(transport=httpx.MockTransport(self.handler), base_url="http://test")


def test_every_incident_is_sent_once_with_a_fixed_number_at_a_time():
    api = FakeApi()
    run = run_load(api.client(), total=12, at_a_time=3, poll=0)
    assert (run.completed, run.failed, run.unfinished, run.total) == (12, 0, 0, 12)
    assert len(api.seen) == 12 and api.most_open <= 3
    assert len(run.ids) == 12


def test_failed_rejected_and_unfinished_incidents_are_not_completed():
    run = run_load(FakeApi(final={3: "FAILED"}, rejected=2).client(), total=6, at_a_time=2, poll=0)
    assert (run.completed, run.failed, run.unfinished) == (3, 3, 0)
    assert run.reasons == {"submitting: HTTP 500": 2, "FAILED: response: model broke": 1}
    never = run_load(FakeApi(final={0: "PROCESSING"}).client(), total=1, at_a_time=1, poll=0.01, timeout=0.05)
    assert (never.completed, never.failed, never.unfinished) == (0, 0, 1)
    assert never.reasons == {"still PROCESSING after 0.05 s": 1}


def test_an_unreachable_api_is_a_reason():
    def refuse(request):
        raise httpx.ReadTimeout("slow")

    client = httpx.Client(transport=httpx.MockTransport(refuse), base_url="http://test")
    assert run_load(client, total=2, at_a_time=2, poll=0).reasons == {"submitting: ReadTimeout": 2}


def test_errors_are_counted_from_the_server_log():
    log = "INFO ok\nTraceback (most recent call last):\n  File x\nsqlalchemy.exc.TimeoutError: QueuePool limit reached\n"
    assert error_lines(log * 2 + "ValueError: other\n") == {
        "sqlalchemy.exc.TimeoutError: QueuePool limit reached": 2, "ValueError: other": 1,
    }


def load_run(completed, seconds, failed=0, unfinished=0):
    return LoadRun(completed, failed, unfinished, seconds, [], {"submitting: HTTP 500": failed} if failed else {})


def test_completed_per_minute():
    assert load_run(60, 15.0).per_minute == 240
    assert load_run(30, 15.0, failed=30).per_minute == 120  # failed incidents do not count


def test_each_run_and_the_median_are_shown():
    summary = score([load_run(60, 15.0), load_run(60, 30.0), load_run(54, 13.5, failed=5, unfinished=1)])
    assert [run["per_minute"] for run in summary["runs"]] == [240, 120, 240]
    assert summary["M8 median per minute"] == 240
    assert (summary["not_completed"]["count"], summary["not_completed"]["total"]) == (6, 180)
    assert summary["reasons"] == {"submitting: HTTP 500": 5}


def test_ceiling_counts_waves():
    """The stub needs 2 seconds per incident."""
    assert ceiling(60, 10) == 300  # 6 full waves, 12 s
    assert ceiling(240, 40) == 1_200  # 6 full waves, 12 s
    assert ceiling(60, 40) == 900  # the second wave is half empty: 60 in 4 s


def test_each_load_has_its_own_result_file():
    assert result_name("baseline", 10) == "baseline-load"
    assert result_name("baseline", 40) == "baseline-load-40"


def test_page_shows_every_run_the_median_and_the_ceiling():
    result = {
        "name": "x", "date": "2027-01-01", "commit": "abc", "uncommitted_changes": False, "facts": FACTS,
        "at_a_time": 10, "ceiling_per_minute": 300,
        **score([load_run(60, 15.0), load_run(60, 30.0), load_run(60, 20.0, failed=2)]),
    }
    page = to_markdown(json.loads(json.dumps(result)))
    for text in ("| 1 | 240.0 |", "| 2 | 120.0 |", "| 3 | 180.0 |", "**180.0**", "300", "| submitting: HTTP 500 | 2 |"):
        assert text in page


def test_agreed_numbers_are_the_defaults():
    args = parse_args(["baseline"])
    assert (args.runs, args.incidents, args.at_a_time) == (3, 60, 10)
    assert parse_args(["baseline", "--at-a-time", "40"]).incidents == 240  # the same number of waves


@pytest.mark.parametrize("option", ["--runs", "--incidents", "--at-a-time"])
def test_zero_is_rejected(option):
    with pytest.raises(SystemExit):
        parse_args(["baseline", option, "0"])
