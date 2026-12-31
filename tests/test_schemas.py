"""Validation of submitted reports, text cleaning and severity order."""

import pytest
from pydantic import ValidationError

from agents.schemas import IncidentSubmission, Severity, clean_text

REPORT = "Water is entering homes near the river."


def test_valid_report_is_cleaned():
    submission = IncidentSubmission(report=f"  {REPORT}\u200b ", title="   ", location=" Hyderabad ")
    assert submission.report == REPORT
    assert submission.title is None
    assert submission.location == "Hyderabad"


@pytest.mark.parametrize(
    ("fields", "message"),
    [
        ({"report": "Too short"}, "at least 20 characters"),
        ({"report": "short" + " " * 30}, "at least 20 meaningful characters"),
        ({"report": "12345 67890 12345 67890"}, "natural-language text"),
        ({"report": "a" * 10_001}, "at most 10000 characters"),
        ({"report": REPORT, "title": "a" * 201}, "at most 200 characters"),
        ({"report": REPORT, "severity": "LOW"}, "Extra inputs are not permitted"),
    ],
    ids=["short", "short_after_cleaning", "no_words", "too_long", "long_title", "unknown_field"],
)
def test_invalid_submission_is_rejected(fields, message):
    with pytest.raises(ValidationError, match=message):
        IncidentSubmission(**fields)


# Known bug, to fix in Phase 3 (see PLAN.md).
@pytest.mark.xfail(raises=ValidationError, strict=True, reason="The validator requires English letters")
@pytest.mark.parametrize(
    "report",
    [
        "हैदराबाद में बाढ़ का पानी घरों में घुस गया है, लोग फंसे हुए हैं",
        "విజయవాడలో వరద నీరు ఇళ్లలోకి వచ్చింది, ప్రజలు చిక్కుకున్నారు",
    ],
    ids=["hindi", "telugu"],
)
def test_report_in_indian_language_is_accepted(report):
    assert IncidentSubmission(report=report).report


def test_clean_text_removes_control_characters_and_extra_blank_lines():
    assert clean_text(" a\x00b\n\n\n\n\n\nc ") == "ab\n\n\nc"


def test_severity_rank_order_and_limits():
    assert [s.rank for s in (Severity.LOW, Severity.MEDIUM, Severity.HIGH, Severity.CRITICAL)] == [0, 1, 2, 3]
    assert Severity.from_rank(-1) is Severity.LOW
    assert Severity.from_rank(9) is Severity.CRITICAL
