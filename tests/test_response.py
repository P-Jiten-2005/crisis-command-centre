"""ResponseAgent._post_process: removes invented sources and applies safety rules."""

from agents.response_agent import ResponseAgent
from agents.schemas import ActionItem, AnalysisResult, ResponseStrategy, RetrievedContext, RetrievedDocument


def post_process(references=(), stakeholders=(), severity="HIGH", escalate=False, with_documents=True, actions=(1,)):
    strategy = ResponseStrategy(
        summary="Evacuate the area and restore services.",
        immediate_actions=[
            ActionItem(action=f"Action {p}", owner="Fire team", timeframe="0-1h", priority=p) for p in actions
        ],
        communication_plan="Hourly public updates.",
        estimated_resolution_time="2 days",
        referenced_sources=list(references),
        stakeholders_to_notify=list(stakeholders),
        confidence=0.8,
    )
    analysis = AnalysisResult(
        severity=severity,
        threat_type="Flash Flood",
        category="NATURAL_DISASTER",
        confidence=0.9,
        rationale="Water is rising quickly.",
        potential_impact="Homes flooded",
        escalation_required=escalate,
    )
    context = RetrievedContext()
    if with_documents:
        context = RetrievedContext(
            past_incidents=[RetrievedDocument(doc_id="INC-1", doc_type="incident", title="t", content="c", similarity=0.5)],
            protocols=[RetrievedDocument(doc_id="PROTO-1", doc_type="protocol", title="t", content="c", similarity=0.5)],
            retrieval_confidence=0.5,
        )
    return ResponseAgent._post_process(strategy, analysis, context)


def test_invented_and_duplicate_sources_are_removed():
    result = post_process(references=["PROTO-1", "INVENTED-9", "INC-1", "PROTO-1"])
    assert result.referenced_sources == ["PROTO-1", "INC-1"]


def test_all_sources_removed_when_nothing_was_retrieved():
    assert post_process(references=["INC-1"], with_documents=False).referenced_sources == []


def test_confidence_mixes_strategy_and_retrieval():
    assert post_process(references=["INC-1"]).confidence == 0.68  # 0.6 * 0.8 + 0.4 * 0.5
    assert post_process(with_documents=False).confidence == 0.64  # 0.8 * 0.8


def test_critical_plan_without_sources_loses_confidence():
    assert post_process(severity="CRITICAL", references=["INVENTED-9"]).confidence == 0.578  # 0.68 * 0.85


def test_escalation_adds_leadership_only_when_missing():
    added = post_process(escalate=True, stakeholders=["Local media"])
    present = post_process(escalate=True, stakeholders=["City leadership"])
    assert added.stakeholders_to_notify == ["Executive crisis leadership", "Local media"]
    assert present.stakeholders_to_notify == ["City leadership"]


def test_immediate_actions_are_sorted_by_priority():
    assert [a.priority for a in post_process(actions=(3, 1, 2)).immediate_actions] == [1, 2, 3]
