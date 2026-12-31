"""Wraps each agent's chat model during evaluation: saves replies, respects Groq's limits, measures pauses."""

from __future__ import annotations

import hashlib
import json
import time
from collections import defaultdict
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx
from langchain_core.messages import AIMessage, convert_to_openai_messages, message_to_dict, messages_from_dict
from langchain_core.utils.function_calling import convert_to_openai_tool

MINUTE, DAY = 60, 24 * 60 * 60
LONGEST_WAIT = 5 * MINUTE  # a longer wait means the daily quota is used up
SETUP_ERRORS = {401, 403, 404}  # wrong key, no permission, unknown model


class QuotaReached(ValueError):  # the agents do not retry a ValueError
    """Groq's daily quota is used up."""


class NotCached(ValueError):
    """A cache-only run needed a reply that was never saved."""


@dataclass(frozen=True)
class Limits:
    """Groq's free-plan limits for one model."""

    requests_per_minute: int = 10
    tokens_per_minute: int = 8_000
    requests_per_day: int = 100
    tokens_per_day: int = 200_000


class UsageLog:
    """Remembers when requests were made, also between runs, so the daily limit is respected."""

    def __init__(self, path: Path, clock: Callable[[], float] = time.time) -> None:
        self.path, self.clock = path, clock
        self.entries: list[tuple[float, int]] = []
        if path.exists():
            self.entries = [tuple(json.loads(line)) for line in path.read_text("utf-8").splitlines() if line.strip()]

    def add(self, tokens: int) -> None:
        """Record one request."""
        entry = (self.clock(), tokens)
        self.entries.append(entry)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as file:
            file.write(json.dumps(entry) + "\n")

    def used(self, seconds: float) -> tuple[int, int]:
        """Requests and tokens used in the last ``seconds``."""
        recent = [tokens for when, tokens in self.entries if when > self.clock() - seconds]
        return len(recent), sum(recent)


@dataclass
class Session:
    """State shared by the wrapped models of all agents."""

    usage: UsageLog
    cache_dir: Path
    limits: Limits = field(default_factory=Limits)
    settings: dict[str, Any] = field(default_factory=dict)  # model settings, part of the cache key
    read_cache: bool = False
    write_cache: bool = True
    allow_live: bool = True
    sleep: Callable[[float], None] = time.sleep

    # Reset for every report:
    paused: dict[str, float] = field(default_factory=lambda: defaultdict(float))  # seconds, per agent
    replayed: int = 0
    stop_reason: str | None = None  # set when the report's result must not be used
    stop_kind: str | None = None  # "quota", "setup" or "not_saved"
    no_connection: set[str] = field(default_factory=set)  # agents whose latest request got no connection
    retrieval_errors: list[str] = field(default_factory=list)  # knowledge base searches that raised an error

    def start_report(self) -> None:
        """Forget what happened during the previous report."""
        self.paused.clear()
        self.no_connection.clear()
        self.retrieval_errors.clear()
        self.replayed, self.stop_reason, self.stop_kind = 0, None, None

    def stop(self, kind: str, reason: str) -> None:
        """Mark the current report's result as unusable."""
        self.stop_kind, self.stop_reason = kind, reason

    def has_room_for_report(self, requests: int = 4, tokens: int = 8_000) -> bool:
        """Whether today's quota is enough for one more typical report."""
        used_requests, used_tokens = self.usage.used(DAY)
        return (
            used_requests + requests <= self.limits.requests_per_day
            and used_tokens + tokens <= self.limits.tokens_per_day
        )

    def pause(self, agent: str, seconds: float) -> None:
        """Wait, and remember it so the wait can be taken out of the measured time."""
        started = time.perf_counter()
        self.sleep(seconds)
        self.paused[agent] += max(seconds, time.perf_counter() - started)

    def wait_for_minute_limit(self, agent: str, estimate: int) -> None:
        """Wait until one more request fits into the per-minute limits."""
        while True:
            requests, tokens = self.usage.used(MINUTE)
            fits = requests < self.limits.requests_per_minute and tokens + estimate <= self.limits.tokens_per_minute
            if fits or requests == 0:
                return
            self.pause(agent, 1)


class EvalLLM:
    """Stands in for one agent's model. The agent notices no difference."""

    def __init__(self, inner: Any, agent: str, session: Session) -> None:
        self.inner, self.agent, self.session = inner, agent, session

    def bind_tools(self, tools: list[Any], tool_choice: str) -> "_BoundEvalLLM":
        """Same call as on the real model."""
        return _BoundEvalLLM(self, tools, tool_choice)


class _BoundEvalLLM:
    def __init__(self, llm: EvalLLM, tools: list[Any], tool_choice: str) -> None:
        self.agent, self.session = llm.agent, llm.session
        self.runnable = llm.inner.bind_tools(tools, tool_choice=tool_choice)
        self.request = {
            "settings": self.session.settings,
            "tools": [convert_to_openai_tool(tool) for tool in tools],
            "tool_choice": tool_choice,
        }

    def invoke(self, messages: list[Any]) -> AIMessage:
        """Answer from the cache if allowed, otherwise ask the real model."""
        session = self.session
        request = json.dumps(
            {**self.request, "messages": convert_to_openai_messages(messages)}, sort_keys=True, default=str
        )
        file = session.cache_dir / f"{hashlib.sha256(request.encode()).hexdigest()}.json"
        if session.read_cache and file.exists():
            session.replayed += 1
            return messages_from_dict([json.loads(file.read_text("utf-8"))["reply"]])[0]
        if not session.allow_live:
            session.stop(
                "not_saved", f"the {self.agent} agent sent a request that was never saved; run without --cache-only"
            )
            raise NotCached(session.stop_reason)

        reply = self._ask(messages, estimate=len(request) // 4 + 1_000)
        if session.write_cache:
            session.cache_dir.mkdir(parents=True, exist_ok=True)
            saved = {
                "agent": self.agent,
                "date": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "settings": session.settings,
                "reply": message_to_dict(reply),
            }
            file.write_text(json.dumps(saved, ensure_ascii=False), "utf-8")
        return reply

    def _ask(self, messages: list[Any], estimate: int) -> AIMessage:
        """Call the real model, waiting whenever Groq's per-minute limit is reached."""
        session = self.session
        for _ in range(5):
            if session.stop_reason:  # do not send more requests for a report that will be thrown away
                raise QuotaReached(session.stop_reason)
            session.wait_for_minute_limit(self.agent, estimate)
            try:
                reply = self.runnable.invoke(messages)
            except Exception as exc:
                status = getattr(exc, "status_code", None)
                if status in SETUP_ERRORS:
                    session.stop("setup", f"setup problem (HTTP {status}): check the API key and model name")
                if is_network_error(exc):
                    session.no_connection.add(self.agent)
                if status != 429:
                    session.usage.add(0)
                    raise
                wait = _retry_after(exc)
                if wait > LONGEST_WAIT:
                    break
                session.pause(self.agent, wait)
                continue
            session.usage.add((reply.usage_metadata or {}).get("total_tokens", 0))
            session.no_connection.discard(self.agent)  # an agent's own retry worked
            return reply
        session.stop("quota", "Groq's daily quota is used up")
        raise QuotaReached(session.stop_reason)


def is_network_error(exc: BaseException) -> bool:
    """Whether the request never got a working connection. A slow answer from Groq is not a network error."""
    from groq import APIConnectionError, APITimeoutError

    if isinstance(exc, APITimeoutError):
        return isinstance(exc.__cause__, httpx.ConnectTimeout)
    return isinstance(exc, (APIConnectionError, ConnectionError, httpx.NetworkError, httpx.ConnectTimeout))


def _retry_after(exc: Exception) -> float:
    """Seconds Groq asks us to wait, or one minute if it does not say."""
    headers = getattr(getattr(exc, "response", None), "headers", None) or {}
    try:
        return float(headers.get("retry-after", MINUTE))
    except ValueError:
        return MINUTE
