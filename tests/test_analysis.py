"""AnalysisAgent._calibrate: compares the LLM's severity with the heuristic's."""

import pytest

from agents.analysis_agent import AnalysisAgent
from agents.schemas import Severity, ThreatAssessment


def calibrate(llm_severity, heuristic_severity, escalation_required=False):
    assessment = ThreatAssessment(
        severity=llm_severity,
        threat_type="Flash Flood",
        category="NATURAL_DISASTER",
        confidence=0.8,
        rationale="Water is rising quickly.",
        potential_impact="Homes flooded",
        escalation_required=escalation_required,
    )
    return AnalysisAgent._calibrate(assessment, {"severity": heuristic_severity, "score": 1.5})


@pytest.mark.parametrize(
    ("llm", "heuristic", "confidence"),
    [
        ("HIGH", "HIGH", 0.8),
        ("HIGH", "MEDIUM", 0.72),
        ("MEDIUM", "HIGH", 0.72),
        ("HIGH", "LOW", 0.56),
        ("LOW", "CRITICAL", 0.56),
    ],
)
def test_disagreement_lowers_confidence_but_keeps_llm_severity(llm, heuristic, confidence):
    result = calibrate(llm, heuristic)
    assert result.confidence == confidence
    assert result.severity == Severity(llm)


def test_original_values_are_recorded():
    result = calibrate("HIGH", "LOW")
    assert (result.raw_llm_confidence, result.heuristic_severity, result.heuristic_score) == (0.8, Severity.LOW, 1.5)


@pytest.mark.parametrize(
    ("severity", "llm_says", "expected"),
    [("CRITICAL", False, True), ("HIGH", False, False), ("HIGH", True, True)],
)
def test_critical_always_escalates(severity, llm_says, expected):
    assert calibrate(severity, severity, llm_says).escalation_required is expected
