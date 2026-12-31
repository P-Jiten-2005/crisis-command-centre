"""Stand-ins for the Groq model and the knowledge base. Free, instant and always the same."""

from __future__ import annotations

from types import SimpleNamespace

from langchain_core.messages import AIMessage

from agents.schemas import RetrievedDocument

INPUT_TOKENS, OUTPUT_TOKENS = 100, 10  # reported by every fake LLM call

INTAKE = {
    "title": "Flood near the river",
    "description": "Flood water is entering homes near the river.",
    "category": "NATURAL_DISASTER",
    "extraction_confidence": 0.8,
}
ANALYSIS = {
    "severity": "HIGH",
    "threat_type": "Riverine Flood",
    "category": "NATURAL_DISASTER",
    "confidence": 0.9,
    "rationale": "People are trapped by rising water.",
    "potential_impact": "Homes flooded",
    "escalation_required": True,
}
RESPONSE = {
    "summary": "Rescue trapped residents and open shelters.",
    "immediate_actions": [{"action": "Send rescue boats", "owner": "Fire team", "timeframe": "0-1h", "priority": 1}],
    "communication_plan": "Hourly public updates.",
    "estimated_resolution_time": "2 days",
    "referenced_sources": ["PROTO-1", "INVENTED-9"],
    "confidence": 0.8,
}


def call(tool: str, **args) -> AIMessage:
    """A model reply that calls one tool."""
    return AIMessage(
        content="",
        tool_calls=[{"name": tool, "args": args, "id": f"call-{tool}"}],
        usage_metadata={
            "input_tokens": INPUT_TOKENS,
            "output_tokens": OUTPUT_TOKENS,
            "total_tokens": INPUT_TOKENS + OUTPUT_TOKENS,
        },
    )


def rag_reply() -> AIMessage:
    """A model reply that searches both collections."""
    reply = call("search_past_incidents", query="river flood")
    reply.tool_calls += call("search_response_protocols", query="flood protocol").tool_calls
    return reply


class FakeLLM:
    """Gives each agent scripted replies, in order. An exception in the script is raised."""

    #: The last tool an agent offers tells us which agent is calling.
    AGENT_BY_TOOL = {
        "submit_incident_record": "intake",
        "submit_threat_assessment": "analysis",
        "search_response_protocols": "rag",
        "submit_response_strategy": "response",
    }

    def __init__(self, **replies: list) -> None:
        self.replies = {
            "intake": [call("submit_incident_record", **INTAKE)],
            "analysis": [call("submit_threat_assessment", **ANALYSIS)],
            "rag": [rag_reply()],
            "response": [call("submit_response_strategy", **RESPONSE)],
            **replies,
        }
        self.calls: list[tuple[str, list]] = []  # (agent, messages it sent)

    def bind_tools(self, tools, tool_choice):
        return _BoundFakeLLM(self, self.AGENT_BY_TOOL[tools[-1].name])

    def agents_called(self) -> list[str]:
        return [agent for agent, _ in self.calls]

    def prompt(self, agent: str, attempt: int = 0) -> str:
        """All text the agent sent on its nth call."""
        return "\n".join(str(m.content) for m in [msgs for a, msgs in self.calls if a == agent][attempt])


class _BoundFakeLLM:
    def __init__(self, llm: FakeLLM, agent: str) -> None:
        self.llm, self.agent = llm, agent

    def invoke(self, messages):
        self.llm.calls.append((self.agent, list(messages)))
        script = self.llm.replies[self.agent]
        assert script, f"{self.agent} made more LLM calls than the test scripted"
        reply = script.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply


class RateLimit(Exception):
    """Looks like Groq's 429 error."""

    status_code = 429

    def __init__(self, retry_after):
        super().__init__("rate limit")
        self.response = SimpleNamespace(headers={"retry-after": str(retry_after)})


class FakeKnowledgeBase:
    """Returns one past incident and one protocol, or nothing, or raises an error."""

    def __init__(self, empty: bool = False, error: Exception | None = None) -> None:
        self.empty, self.error = empty, error
        self.searches: list[tuple[str, str, str | None]] = []  # (kind, query, category)

    def search_incidents(self, query, k=4, category=None):
        return self._search("incident", query, category, "INC-1", 0.8)

    def search_protocols(self, query, k=3, category=None):
        return self._search("protocol", query, category, "PROTO-1", 0.6)

    def _search(self, kind, query, category, doc_id, similarity):
        self.searches.append((kind, query, category))
        if self.error:
            raise self.error
        if self.empty:
            return []
        return [
            RetrievedDocument(
                doc_id=doc_id, doc_type=kind, title=doc_id, content=f"Text of {doc_id}", similarity=similarity
            )
        ]
