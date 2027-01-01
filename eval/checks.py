"""Measure M9 (protected endpoints) and M10 (test coverage). Needs no database, no Groq and no Docker.

    python -m eval.checks baseline

M9: an endpoint is protected if it answers 401 or 403 both without a key and with a wrong key.
M10: runs the whole test suite. Coverage at the start of the project is 0% because that commit has no tests.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from typing import Any

from eval.common import RESULTS_DIR, ROOT, app_code_hash, git_facts, hardware, use_eval_environment
from eval.metrics import Rate
from eval.run import RunError, facts_markdown, rate_facts, save_summary

START_COMMIT = "6996001"  # the project before Phase 1 (PLAN.md, section 1)
ENDPOINTS = (("POST", "/incident"), ("GET", "/incidents"), ("GET", "/incidents/{id}"))
WRONG_KEY = {"X-API-Key": "wrong", "Authorization": "Bearer wrong"}
REPORT = {"report": "Flood water is entering homes near the river, two people trapped."}


# --- M9 ---


class _NoWork:
    """Takes the place of the workflow, so a request that is let in does not start any agent."""

    def create_incident(self, *args: Any) -> None:
        """Answer 503: let in, but not processed."""
        from fastapi import HTTPException

        raise HTTPException(503, "only the protection is checked")


@contextmanager
def app_client() -> Iterator[Any]:
    """The real app with an empty temporary database. The app's normal startup is skipped."""
    from fastapi.testclient import TestClient

    from agents.safeguards import PromptInjectionDetector
    from api.main import app, detector_dependency, workflow_dependency
    from db.database import Database, get_db

    with tempfile.TemporaryDirectory() as folder:
        database = Database(f"sqlite:///{Path(folder) / 'checks.db'}")
        database.create_all()

        def session() -> Iterator[Any]:
            with database.session_factory() as opened:
                yield opened

        before = dict(app.dependency_overrides)
        app.dependency_overrides |= {
            get_db: session, workflow_dependency: _NoWork, detector_dependency: PromptInjectionDetector,
        }
        try:
            yield TestClient(app, raise_server_exceptions=False)
        finally:
            app.dependency_overrides = before
            database.engine.dispose()


def protected_endpoints(client: Any) -> dict[str, bool]:
    """Whether each endpoint rejects a request without a key and one with a wrong key."""
    return {
        f"{method} {path}": all(
            client.request(method, path.format(id="unknown"), json=REPORT if method == "POST" else None, headers=headers)
            .status_code in (401, 403)
            for headers in ({}, WRONG_KEY)
        )
        for method, path in ENDPOINTS
    }


# --- M10 ---


def read_coverage(file: Path) -> Rate:
    """Covered lines out of all lines of the application."""
    totals = json.loads(file.read_text("utf-8"))["totals"]
    if not totals["num_statements"]:
        raise RunError("The coverage file is empty: nothing was measured.")
    return Rate(totals["covered_lines"], totals["num_statements"])


def measure_coverage() -> Rate:
    """Run the test suite. Coverage only counts if every test passes."""
    with tempfile.TemporaryDirectory() as folder:
        file = Path(folder) / "coverage.json"
        command = [sys.executable, "-m", "pytest", "-q", "--cov", f"--cov-report=json:{file}"]
        if subprocess.run(command, cwd=ROOT).returncode:
            raise RunError("The tests did not pass, so the coverage was not saved.")
        return read_coverage(file)


def start_state(files: str) -> dict[str, Any]:
    """Coverage at the start of the project, from the list of files in that commit."""
    names = [PurePosixPath(line).name for line in files.splitlines()]
    tests = sum(name.startswith("test_") and name.endswith(".py") or name.endswith("_test.py") for name in names)
    return {"test_files": tests, "coverage": None if tests else 0.0}


def _files_at_start() -> str:
    command = ["git", "ls-tree", "-r", "--name-only", START_COMMIT]
    return subprocess.run(command, cwd=ROOT, capture_output=True, text=True, check=True).stdout


# --- Result ---


def to_markdown(result: dict[str, Any]) -> str:
    """The summary as a readable page."""
    endpoints, lines, start = result["M9 protected endpoints"], result["M10 coverage"], result["start"]
    return "\n".join([
        *facts_markdown(result, f"{endpoints['total']} endpoints, {lines['total']} lines of application code"),
        "| Metric | Result |",
        "|---|---|",
        f"| M9 protected endpoints | {endpoints['count']} of {endpoints['total']} |",
        f"| M10 line coverage | {lines['value']:.1%} ({lines['count']} of {lines['total']} lines) |",
        f"| Test files at the start of the project (`{start['commit']}`) | {start['test_files']} |",
        "",
        "| Endpoint | Rejects a missing and a wrong key |",
        "|---|---|",
        *(f"| {name} | {'yes' if safe else 'no'} |" for name, safe in result["M9 endpoints"].items()),
        "",
    ])


def main(argv: list[str] | None = None) -> int:
    """Measure and save. Returns the exit code."""
    parser = argparse.ArgumentParser(description="Measure M9 and M10.")
    parser.add_argument("name", help="name of the run, for example: baseline")
    parser.add_argument("--results", type=Path, default=RESULTS_DIR)
    args = parser.parse_args(argv)
    source = git_facts()  # before the tests, so it describes the code that was tested
    try:
        coverage = measure_coverage()
    except RunError as exc:
        print(f"{exc} Nothing was saved.")
        return 1
    use_eval_environment()
    with app_client() as client:
        endpoints = protected_endpoints(client)
    result = {
        "name": f"{args.name}-checks",
        "date": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        **source,
        "facts": {
            "model": "none (fake model in the tests)", "settings": {}, "database": "sqlite",
            "app_code": app_code_hash(), "hardware": hardware(),
        },
        "M9 endpoints": endpoints,
        "M9 protected endpoints": rate_facts(Rate(sum(endpoints.values()), len(endpoints))),
        "M10 coverage": rate_facts(coverage),
        "start": {"commit": START_COMMIT, **start_state(_files_at_start())},
    }
    save_summary(result, args.results, to_markdown(result))
    print(f"Summary: {args.results / (result['name'] + '.md')}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
