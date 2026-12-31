"""The real app with a stub language model, for the kill test (M7) and the load test (M8). Never calls Groq.

``eval.recovery`` and ``eval.load`` start it as a separate process, so it can be killed like a real server.
By hand::

    python -m eval.stub_server --port 8001 --delay 0.5
"""

from __future__ import annotations

import argparse
import os
import socket
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable
from typing import Any

import httpx
from langchain_core.messages import AIMessage

from eval.common import ROOT, run_facts, use_eval_environment
from eval.run import RunError, check_search

STUB_DELAY = 0.5  # seconds per model call
CALLS_PER_INCIDENT = 4  # one per agent
START_TIMEOUT = 120  # seconds; loading the embedding model takes most of the start
FINISHED = {"COMPLETED", "FAILED", "BLOCKED"}
REPORT = "Flood water is entering homes near the river and people are on roofs. Test report number {number}."

# Which tools each agent's model calls. Valid answers for the real app; the content does not matter.
REPLIES: dict[str, list[tuple[str, dict[str, Any]]]] = {
    "submit_incident_record": [
        ("submit_incident_record", {
            "title": "Flood near the river", "description": "Flood water is entering homes near the river.",
            "category": "NATURAL_DISASTER", "extraction_confidence": 0.8,
        }),
    ],
    "submit_threat_assessment": [
        ("submit_threat_assessment", {
            "severity": "HIGH", "threat_type": "Riverine Flood", "category": "NATURAL_DISASTER", "confidence": 0.9,
            "rationale": "People are on roofs.", "potential_impact": "Homes flooded", "escalation_required": True,
        }),
    ],
    "search_response_protocols": [
        ("search_past_incidents", {"query": "river flood"}),
        ("search_response_protocols", {"query": "flood response"}),
    ],
    "submit_response_strategy": [
        ("submit_response_strategy", {
            "summary": "Rescue people from roofs and open shelters.",
            "immediate_actions": [
                {"action": "Send rescue boats", "owner": "Fire team", "timeframe": "0-1h", "priority": 1}
            ],
            "communication_plan": "Hourly public updates.", "estimated_resolution_time": "2 days",
            "referenced_sources": [], "confidence": 0.8,
        }),
    ],
}


class StubLLM:
    """Always gives the same valid answer, after a fixed delay."""

    def __init__(self, delay: float = STUB_DELAY, sleep: Callable[[float], None] = time.sleep) -> None:
        self.delay, self.sleep = delay, sleep

    def bind_tools(self, tools: list[Any], tool_choice: str) -> "_BoundStubLLM":
        """The last tool an agent offers shows which agent is asking."""
        return _BoundStubLLM(self, REPLIES[tools[-1].name])


class _BoundStubLLM:
    def __init__(self, llm: StubLLM, calls: list[tuple[str, dict[str, Any]]]) -> None:
        self.llm, self.calls = llm, calls

    def invoke(self, messages: list[Any]) -> AIMessage:
        """Wait, then answer."""
        self.llm.sleep(self.llm.delay)
        return AIMessage(
            content="",
            tool_calls=[{"name": name, "args": args, "id": f"call-{name}"} for name, args in self.calls],
            usage_metadata={"input_tokens": 100, "output_tokens": 10, "total_tokens": 110},
        )


# --- The server process ---


def serve(port: int, delay: float) -> None:
    """Run the real app with the stub model. Returns only when the server stops."""
    os.environ["GROQ_API_KEY"] = ""  # a real call is impossible
    use_eval_environment()
    import uvicorn

    import graph.workflow as workflow_module

    workflow_module.build_llm = lambda settings: StubLLM(delay)
    from api.main import app
    from knowledge_base.ingest import ingest_if_empty

    knowledge_base = workflow_module.get_workflow().knowledge_base
    ingest_if_empty(knowledge_base)
    check_search(knowledge_base)
    uvicorn.run(app, host="127.0.0.1", port=port, log_level="error")


# --- Controlling it from a test ---


def stub_facts() -> dict[str, Any]:
    """The usual facts, with the stub instead of the Groq model. Call ``use_eval_environment`` first."""
    from config import get_settings

    facts = run_facts(get_settings())
    facts["model"] = "stub (no Groq)"
    facts["settings"]["stub_delay_seconds"] = STUB_DELAY
    return facts


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


class StubServer:
    """The server as a separate process. Use with ``with``, so it never keeps running."""

    def __init__(self) -> None:
        self.port = _free_port()
        self.log = tempfile.TemporaryFile("w+", encoding="utf-8", errors="replace")
        self.process: subprocess.Popen[str] | None = None
        # A new connection for every request. An overloaded server closes connections, and reusing one of those
        # would look like an error of the app.
        no_reuse = httpx.Limits(max_keepalive_connections=0)
        self.client = httpx.Client(base_url=f"http://127.0.0.1:{self.port}", timeout=60, limits=no_reuse)

    def __enter__(self) -> "StubServer":
        self.start()
        return self

    def __exit__(self, *_: Any) -> None:
        self.kill()
        self.client.close()
        self.log.close()

    def start(self) -> None:
        """Start the process and wait until the app answers."""
        command = [sys.executable, "-m", "eval.stub_server", "--port", str(self.port)]
        self.process = subprocess.Popen(command, cwd=ROOT, stdout=self.log, stderr=self.log)
        deadline = time.monotonic() + START_TIMEOUT
        while time.monotonic() < deadline:
            if self.process.poll() is not None:
                break
            if self._answers():
                return
            time.sleep(0.2)
        self.kill()
        raise RunError("The stub server did not start. Is the evaluation database running?\n" + self.read_log()[-1_500:])

    def read_log(self) -> str:
        """Everything the server has printed. Call it when the server is idle or stopped."""
        self.log.seek(0)
        return self.log.read()

    def kill(self) -> None:
        """Stop the process at once, without giving the app a chance to finish or save anything."""
        if self.process is None:
            return
        self.process.kill()
        self.process.wait(timeout=30)
        self.process = None
        # On Windows the virtual environment's python.exe starts a second process. Make sure that one is gone too.
        deadline = time.monotonic() + 10
        while self._port_open():
            if time.monotonic() > deadline:
                raise RunError("The stub server is still running after it was killed.")
            time.sleep(0.02)

    def submit(self, number: int) -> str:
        """Send one report for background processing. Returns the incident ID."""
        response = self.client.post("/incident", params={"run_async": "true"}, json={"report": REPORT.format(number=number)})
        response.raise_for_status()
        return response.json()["id"]

    def _answers(self) -> bool:
        try:
            return self.client.get("/health").json().get("status") == "ok"
        except httpx.TransportError:
            return False

    def _port_open(self) -> bool:
        with socket.socket() as sock:
            sock.settimeout(1)
            return sock.connect_ex(("127.0.0.1", self.port)) == 0


def main(argv: list[str] | None = None) -> int:
    """Run the server until it is stopped."""
    parser = argparse.ArgumentParser(description="The real app with a stub model, on the evaluation database.")
    parser.add_argument("--port", type=int, default=8001)
    parser.add_argument("--delay", type=float, default=STUB_DELAY, help="seconds per model call")
    args = parser.parse_args(argv)
    try:
        serve(args.port, args.delay)
    except RunError as exc:
        print(exc, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
