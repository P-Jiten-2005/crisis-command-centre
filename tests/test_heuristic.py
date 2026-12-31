"""SeverityHeuristic: the keyword score that is shown to the LLM and used to adjust confidence."""

import pytest

from agents.analysis_agent import SeverityHeuristic

heuristic = SeverityHeuristic()


@pytest.mark.parametrize(
    ("text", "score", "severity"),
    [
        ("Street light flickering near the park", 0.0, "LOW"),
        ("Internet outage in one office", 0.75, "LOW"),
        ("One worker injured", 1.0, "MEDIUM"),
        ("Hospital outage", 2.75, "MEDIUM"),
        ("One person killed", 3.0, "HIGH"),
        ("Two killed at the hospital", 5.0, "HIGH"),
        ("Ransomware and an explosion at the hospital", 5.5, "CRITICAL"),
    ],
)
def test_score_and_severity_thresholds(text, score, severity):
    result = heuristic.score(text)
    assert (result["score"], result["severity"]) == (score, severity)


@pytest.mark.parametrize(("people", "score"), [(None, 0), (999, 0), (1_000, 1), (99_999, 1), (100_000, 2)])
def test_people_affected_adds_to_score(people, score):
    assert heuristic.score("Minor event", people_affected=people)["score"] == score


def test_each_group_counts_once():
    assert heuristic.score("killed, dead, trapped, gunman")["score"] == 3.0


def test_whole_word_keywords_do_not_match_inside_other_words():
    assert heuristic.score("Minor damage to a fence")["matched_indicators"] == {}  # contains "dam"


def test_matched_words_are_reported():
    assert heuristic.score("Two KILLED by a gunman")["matched_indicators"] == {"life_threat": ["gunman", "killed"]}


# Known bugs, to fix in Phase 4 after the baseline (see PLAN.md).
@pytest.mark.xfail(raises=AssertionError, strict=True, reason="PIN codes and phone numbers count as large quantities")
@pytest.mark.parametrize(
    "text",
    ["Street light flickering near the park, Hyderabad 500081", "Street light flickering, call 9876543210"],
    ids=["pin_code", "phone_number"],
)
def test_pin_codes_and_phone_numbers_do_not_raise_severity(text):
    assert heuristic.score(text)["severity"] == "LOW"


@pytest.mark.xfail(raises=AssertionError, strict=True, reason="'hospital*' also matches 'hospitalized'")
def test_hospitalized_person_is_not_damage_to_a_hospital():
    result = heuristic.score("One man was hospitalized after a fall")
    assert (result["score"], result["severity"]) == (1.0, "MEDIUM")


@pytest.mark.xfail(raises=AssertionError, strict=True, reason="Indian number format is not understood")
def test_indian_number_format_scores_like_western_format():
    indian = heuristic.score("Flood water has reached 1,00,000 homes")["score"]
    western = heuristic.score("Flood water has reached 100,000 homes")["score"]
    assert indian == western


@pytest.mark.xfail(raises=AssertionError, strict=True, reason="Negation is ignored")
def test_negated_harm_does_not_raise_severity():
    text = "Minor fender bender, no injuries, nobody trapped, no casualties"
    assert heuristic.score(text)["severity"] == "LOW"
