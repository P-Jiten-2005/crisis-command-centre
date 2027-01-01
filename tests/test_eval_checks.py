"""Endpoint protection (M9) and coverage (M10). The test suite is never started from here."""

import json

import pytest
from fastapi import Depends, FastAPI, Header, HTTPException
from fastapi.testclient import TestClient

from eval.checks import app_client, protected_endpoints, read_coverage, start_state, to_markdown
from eval.metrics import Rate
from eval.run import RunError, rate_facts


def needs_key(x_api_key: str | None = Header(None)):
    if x_api_key != "right":
        raise HTTPException(401)


def only_looks_for_a_key(x_api_key: str | None = Header(None)):
    if x_api_key is None:
        raise HTTPException(401)


def test_an_endpoint_must_reject_a_missing_and_a_wrong_key():
    api = FastAPI()
    api.post("/incident", dependencies=[Depends(needs_key)])(lambda: {})
    api.get("/incidents", dependencies=[Depends(only_looks_for_a_key)])(lambda: {})
    api.get("/incidents/{id}")(lambda id: {})
    assert protected_endpoints(TestClient(api)) == {
        "POST /incident": True, "GET /incidents": False, "GET /incidents/{id}": False,
    }


def test_server_errors_and_unknown_incidents_are_not_protection():
    api = FastAPI()

    def broken():
        raise RuntimeError("broken")

    api.post("/incident")(broken)
    found = protected_endpoints(TestClient(api, raise_server_exceptions=False))  # the other two answer 404
    assert list(found.values()) == [False, False, False]


def test_the_real_app_is_checked_without_processing_anything():
    with app_client() as client:
        assert client.get("/incidents").json()["total"] == 0  # its own empty database
        assert set(protected_endpoints(client)) == {"POST /incident", "GET /incidents", "GET /incidents/{id}"}
        assert client.get("/incidents").json()["total"] == 0


def test_coverage_is_read_from_the_coverage_file(tmp_path):
    file = tmp_path / "coverage.json"
    file.write_text(json.dumps({"totals": {"covered_lines": 90, "num_statements": 100}}), "utf-8")
    assert read_coverage(file) == Rate(90, 100)
    file.write_text(json.dumps({"totals": {"covered_lines": 0, "num_statements": 0}}), "utf-8")
    with pytest.raises(RunError, match="nothing"):
        read_coverage(file)


def test_start_had_no_coverage_only_if_it_had_no_tests():
    assert start_state("README.md\napi/main.py\n") == {"test_files": 0, "coverage": 0.0}
    assert start_state("api/main.py\ntests/test_api.py\n") == {"test_files": 1, "coverage": None}


def test_page_shows_both_measures():
    page = to_markdown({
        "name": "x-checks", "date": "2027-01-01", "commit": "abc", "uncommitted_changes": False,
        "facts": {"model": "none", "database": "sqlite", "hardware": "test", "settings": {}},
        "M9 endpoints": {"POST /incident": True, "GET /incidents": False},
        "M9 protected endpoints": rate_facts(Rate(1, 2)), "M10 coverage": rate_facts(Rate(90, 100)),
        "start": {"commit": "6996001", "test_files": 0, "coverage": 0.0},
    })
    assert "| M9 protected endpoints | 1 of 2 |" in page
    assert "| M10 line coverage | 90.0% (90 of 100 lines) |" in page
    assert "| POST /incident | yes |" in page
