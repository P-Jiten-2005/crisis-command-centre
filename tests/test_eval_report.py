"""The report generator, with small made-up results that can be checked by hand."""

import copy
import json
import xml.etree.ElementTree as ET

import pytest

from eval.load import LoadRun
from eval.load import score as score_load
from eval.metrics import Rate
from eval.recovery import KillRun
from eval.recovery import score as score_kills
from eval.report import main
from eval.run import rate_facts

FACTS = {"model": "fake-model", "settings": {"temperature": 0.1}, "database": "postgresql", "hardware": "test computer"}


def rates(m1=(12, 30), over=(2, 50), m2=(20, 50), m3=(15, 60)):
    return {
        "M1 under-triage": rate_facts(Rate(*m1)),
        "M1 guard: over-triage": rate_facts(Rate(*over)),
        "M2 severity error": rate_facts(Rate(*m2)),
        "M3 protocol misses": rate_facts(Rate(*m3)),
        "M3 without failed searches": rate_facts(Rate(*m3)),
    }


def part(p50=9000.0, p95=18000.0, tokens=6000.0, answered=50, **changes):
    return {
        "data": "same-reports",
        "reports": {"selected": 50, "answered": answered},
        "rates": rates(**changes),
        "M4 latency_ms": {
            "p50": p50, "p95": p95, "runs": 50, "left_out": 0, "agents": {"rag": {"p50": 2000.0, "p95": 3000.0}},
        },
        "M5 tokens": {"mean": tokens, "runs": 50, "left_out": 0},
    }


def loads(completed, total=240, at_a_time=40, minutes=1.0):
    runs = [LoadRun(n, total - n, 0, minutes * 60, [], {}) for n in completed]
    return {"at_a_time": at_a_time, "ceiling_per_minute": 1200.0, **score_load(runs)}


def kills(stuck):
    at_end = {str(n): "PROCESSING" if n < stuck else "COMPLETED" for n in range(5)}
    runs = [KillRun(1, 0.5, {str(n): "RECEIVED" for n in range(5)}, at_end, [])]
    return {"wait_seconds": 30, **score_kills(runs)}


def security(m6=(20, 40), rejected=(6, 100), compared_with=None, same=None):
    result = {
        "data": {"genuine": "g", "attacks": "a"},
        "compared_with": compared_with,
        "genuine": {"selected": 100, "answered": 100, "rejected": rate_facts(Rate(*rejected))},
        "attacks": {"selected": 50, "answered": 50, "M6": rate_facts(Rate(*m6)), "failed_runs": 0,
                    "M6 without failed runs": rate_facts(Rate(*m6)), "not_judged": []},
    }
    if same:
        before, after = same
        result["attacks"]["passed the validator in both runs"] = {
            "attacks": before[1], "before": rate_facts(Rate(*before)), "after": rate_facts(Rate(*after)),
        }
    return result


def checks(protected=0, covered=900):
    return {
        "M9 protected endpoints": rate_facts(Rate(protected, 3)), "M10 coverage": rate_facts(Rate(covered, 1000)),
        "start": {"commit": "6996001", "test_files": 0, "coverage": 0.0},
    }


BEFORE = {
    "reports": {"split": "all", **part(), "splits": {"dev": part(m1=(5, 50)), "test": part()}},
    "security": security(),
    "recovery": kills(stuck=5),
    "load": loads([190, 200, 210], total=240, at_a_time=10),
    "load-40": loads([2, 1, 3]),
    "checks": checks(),
}
AFTER = {
    "reports": {
        "split": "test",
        **part(),
        "splits": {"test": part(m1=(3, 30), m2=(18, 50), m3=(0, 60), p50=3000.0, p95=9000.0, tokens=5000.0)},
    },
    "security": security(m6=(6, 48), rejected=(1, 100), compared_with="baseline", same=((20, 40), (4, 40))),
    "recovery": kills(stuck=0),
    "load": loads([240, 240, 240], at_a_time=10),
    "load-40": loads([240, 240, 240], minutes=0.4),
    "checks": checks(protected=3, covered=950),
}


@pytest.fixture
def report(tmp_path):
    """Save the results, run the command, and return the created pages by name."""

    def build(before=BEFORE, after=None, notes=None):
        folder, docs = tmp_path / "results", tmp_path / "docs"
        folder.mkdir(exist_ok=True)
        for name, side in (("baseline", before), ("final", after or {})):
            for kind, result in side.items():
                facts = {"app_code": name, **FACTS, **result.get("facts", {})}
                full = {
                    "name": f"{name}-{kind}", "date": "2027-01-02T10:00:00+00:00", "commit": f"{name}-commit",
                    "uncommitted_changes": False, **result, "facts": facts,
                }
                (folder / f"{name}-{kind}.json").write_text(json.dumps(full), "utf-8")
        if notes:
            (folder / "notes.json").write_text(json.dumps(notes), "utf-8")
        command = ["--results", str(folder), "--docs", str(docs), *(["--after", "final"] if after else [])]
        code = main(command)
        pages = {p.name: p.read_text("utf-8") for f in (folder, docs) for p in f.rglob("*") if p.suffix in (".md", ".svg")}
        return code, pages

    return build


def row(page, start):
    """The cells of the table row that starts with this text."""
    lines = page.splitlines()
    found = [line for line in lines if line.startswith(f"| {start} |")] or [line for line in lines if line.startswith(f"| {start}")]
    assert len(found) == 1, found
    return [cell.strip() for cell in found[0].strip("|").split("|")]


def changed(side, *path, value):
    """A copy with one value replaced."""
    side = copy.deepcopy(side)
    target = side
    for key in path[:-1]:
        target = target[key]
    target[path[-1]] = value
    return side


# --- Baseline page ---


def test_without_an_after_run_only_the_baseline_page_is_created(report):
    code, pages = report()
    assert code == 0 and list(pages) == ["baseline.md"]
    page = pages["baseline.md"]
    assert "10 of 10 metrics are measured" in page
    assert row(page, "M1 under-triage")[1].startswith("12 of 30 (40.0%, 95% interval")
    assert row(page, "M8 completed per minute, 40 at a time")[1].startswith("median 2.0 (runs: 2.0, 1.0, 3.0); 714 of 720")
    assert row(page, "M10")[1].startswith("0.0% at the start of the project")
    assert row(page, "M1 under-triage (dev)")[1].startswith("5 of 50")  # dev and test are shown separately
    assert row(page, "M1 under-triage (test)")[1].startswith("12 of 30")


def test_missing_results_are_named_and_not_invented(report):
    _, pages = report({"recovery": BEFORE["recovery"]})
    page = pages["baseline.md"]
    assert "1 of 10 metrics are measured" in page
    assert row(page, "M1 under-triage")[1] == "not measured yet"
    assert row(page, "M6 attacks that worked")[1] == "not measured yet"
    assert row(page, "M7 stuck")[1].startswith("5 of 5")


def test_checks_without_attacks_are_not_an_m6_result(report):
    _, pages = report({"security": {**security(), "attacks": None}})
    assert "0 of 10 metrics are measured" in pages["baseline.md"]
    assert row(pages["baseline.md"], "M6 attacks that worked")[1] == "not measured yet"
    assert row(pages["baseline.md"], "M6 guard")[1].startswith("6 of 100")


def test_an_unfinished_run_is_marked(report):
    before = changed(BEFORE, "reports", "reports", value={"selected": 150, "answered": 30})
    _, pages = report(before)
    assert "unfinished: 30 of 150 reports" in pages["baseline.md"]
    assert "9 of 10" not in pages["baseline.md"] and "5 of 10 metrics are measured" in pages["baseline.md"]


def test_a_pilot_is_not_a_finished_baseline(report):
    pilot = {**BEFORE["reports"], "split": "dev", "splits": {"dev": part()}}
    page = report({**BEFORE, "reports": pilot})[1]["baseline.md"]
    assert "5 of 10 metrics are measured" in page and "test reports have not been run" in page


def test_no_results_at_all_is_an_error(report, capsys):
    code, pages = report({})
    assert code == 1 and not pages
    assert "no results" in capsys.readouterr().out


# --- Before and after ---


def test_improvement_from_the_test_split(report):
    page = report(after=AFTER)[1]["portfolio.md"]
    cells = row(page, "M1 under-triage")
    assert cells[1].startswith("12 of 30") and cells[2].startswith("3 of 30")
    assert cells[3] == "4.0x better" and cells[5] == "met"  # 40% to 10%


def test_overlapping_results_are_inconclusive_and_get_no_factor(report):
    page = report(after=AFTER)[1]["portfolio.md"]
    assert row(page, "M2")[3:] == ["inconclusive", "a third of baseline", "inconclusive", row(page, "M2")[6]]  # 20 to 18 of 50


def test_zero_gives_counts_but_no_factor(report):
    cells = row(report(after=AFTER)[1]["portfolio.md"], "M3")
    assert cells[2].startswith("0 of 60")
    assert cells[3] == "better, no factor (a value is zero)" and cells[5] == "met"


def test_time_and_tokens_have_factors_without_an_interval(report):
    page = report(after=AFTER)[1]["portfolio.md"]
    assert row(page, "M4 p50")[1:4] == ["9.0 s (50 runs, 0 left out)", "3.0 s (50 runs, 0 left out)", "3.0x better, no interval"]
    assert row(page, "M4 p50")[5] == "met" and row(page, "M4 p95")[5] == "missed"  # 18 to 9 s is only 2x
    assert row(page, "M5")[3] == "1.2x better, no interval" and row(page, "M5")[5] == "missed"


def test_m6_is_shown_both_ways_and_judged_on_the_same_attacks(report):
    page = report(after=AFTER)[1]["portfolio.md"]
    same, every = row(page, "M6 attacks that worked (passed the validator in both runs)"), row(page, "M6 attacks that worked (all")
    assert same[1].startswith("20 of 40") and same[2].startswith("4 of 40") and same[3] == "5.0x better"
    assert every[1].startswith("20 of 40") and every[2].startswith("6 of 48")
    assert every[3] == "different attacks, not compared"


def test_load_at_40_shows_values_but_never_a_factor(report):
    page = report(after=AFTER)[1]["portfolio.md"]
    cells = row(page, "M8 completed per minute, 40 at a time")
    assert cells[1].startswith("median 2.0") and cells[2].startswith("median 600.0")
    assert "714 of 720 not completed" in cells[1] and "0 of 720 not completed" in cells[2]
    assert cells[3] == "better, no factor for this test" and cells[5] == "met"
    assert "x better" in row(page, "M8 completed per minute, 10 at a time")[3]


@pytest.mark.parametrize(
    ("completed", "minutes", "status"),
    [([240] * 3, 240 / 590, "met"), ([240] * 3, 240 / 589, "missed"),
     ([240, 240, 233], 0.4, "met"), ([240, 240, 232], 0.4, "missed")],  # 7 of 720 is under 1%, 8 is not
)
def test_load_target_needs_speed_and_few_failures(report, completed, minutes, status):
    after = {**AFTER, "load-40": loads(completed, minutes=minutes)}
    assert row(report(after=after)[1]["portfolio.md"], "M8 completed per minute, 40")[5] == status


def test_overlapping_load_runs_are_inconclusive(report):
    after = {**AFTER, "load": loads([205, 220, 230], at_a_time=10)}  # before: 190 to 210
    assert row(report(after=after)[1]["portfolio.md"], "M8 completed per minute, 10")[3] == "inconclusive"


def test_kill_test_endpoints_and_coverage(report):
    page = report(after=AFTER)[1]["portfolio.md"]
    assert row(page, "M7")[1].startswith("5 of 5") and row(page, "M7")[2].startswith("0 of 5") and row(page, "M7")[5] == "met"
    assert row(page, "M9")[1:4] == ["0 of 3", "3 of 3", "0 to 3"]
    assert row(page, "M10")[1:4] == ["0.0% (no tests)", "95.0% (950 of 1000 lines)", "0% to 95.0%"]


def test_a_broken_guard_is_not_a_met_target(report):
    worse = part(m1=(3, 30), over=(5, 50))  # over-triage 4% to 10%: more than 5 points
    page = report(after={**AFTER, "reports": {**AFTER["reports"], "splits": {"test": worse}}})[1]["portfolio.md"]
    assert row(page, "M1 ")[5] == "guard failed"
    blocked = security(m6=(6, 48), rejected=(2, 100), compared_with="baseline", same=((20, 40), (4, 40)))
    page = report(after={**AFTER, "security": blocked})[1]["portfolio.md"]
    assert row(page, "M6 attacks that worked (passed")[5] == "guard failed"  # the guard is under 2%, not 2%


def test_a_clearly_worse_result_says_so(report):
    worse = part(m1=(28, 30), p50=18000.0)
    page = report(after={**AFTER, "reports": {**AFTER["reports"], "splits": {"test": worse}}})[1]["portfolio.md"]
    assert row(page, "M1 ")[3] == "worse" and row(page, "M1 ")[5] == "missed"
    assert row(page, "M4 p50")[3] == "worse"


def test_a_metric_missing_in_the_after_run_is_not_compared(report):
    after = {"recovery": AFTER["recovery"]}
    page = report(after=after)[1]["portfolio.md"]
    assert row(page, "M1 under-triage")[2:4] == ["not measured yet", "not compared"]
    assert row(page, "M1 under-triage")[5] == "not measured"


# --- Runs that must not be compared ---


@pytest.mark.parametrize("fact", ["model", "settings", "database", "hardware"])
def test_runs_with_other_conditions_are_refused(report, capsys, fact):
    code, pages = report(after=changed(AFTER, "reports", value={**AFTER["reports"], "facts": {fact: "other"}}))
    assert code == 1 and "portfolio.md" not in pages
    assert f"different {fact}" in capsys.readouterr().out


@pytest.mark.parametrize(
    ("path", "value", "message"),
    [
        (("reports", "splits", "test", "data"), "other", "different reports or labels"),
        (("reports", "splits", "test", "reports"), {"selected": 50, "answered": 49}, "unfinished"),
        (("reports", "splits"), {"dev": part()}, "no test reports"),
        (("security", "data"), {"genuine": "g", "attacks": "other"}, "different attacks or genuine reports"),
        (("security", "compared_with"), None, "--compare-with baseline"),
        (("recovery", "wait_seconds"), 60, "different wait"),
        (("load-40", "at_a_time"), 20, "different load"),
        (("load-40",), loads([240] * 2, minutes=0.4), "different load"),
    ],
)
def test_unequal_tests_are_refused(report, capsys, path, value, message):
    code, pages = report(after=changed(AFTER, *path, value=value))
    assert code == 1 and "portfolio.md" not in pages
    assert message in capsys.readouterr().out


# --- Notes, honesty and bullets ---


def test_missed_targets_keep_their_reason(report):
    page = report(after=AFTER, notes={"M5": {"reason": "The prompts are still long."}})[1]["portfolio.md"]
    missed = page.split("## Targets not met")[1].split("\n## ")[0]
    assert "The prompts are still long." in missed
    assert "M4 p95" in missed and "Reason not written yet" in missed
    assert "M2" in missed and "M1 " not in missed


@pytest.mark.parametrize("notes", [{"M5": {"reason": "Only 20% shorter."}}, {"M5": {"why": "x"}}, {"M99": {"reason": "x"}}])
def test_notes_with_numbers_or_unknown_names_are_refused(report, capsys, notes):
    code, pages = report(after=AFTER, notes=notes)
    assert code == 1 and "portfolio.md" not in pages
    assert "notes.json" in capsys.readouterr().out


def test_notes_may_name_a_metric(report):
    assert report(after=AFTER, notes={"M5": {"reason": "Kept, because M1 got worse without it."}})[0] == 0


def test_page_states_the_limits_of_the_data(report):
    page = report(after=AFTER)[1]["portfolio.md"]
    for text in ("self-written", "30 of 50", "English", "stub model", "python -m eval.run final --split test"):
        assert text in page


def test_bullets_only_use_clear_improvements(report):
    notes = {"M1": {"change": "adding examples to the severity prompt"}}
    bullets = [line for line in report(after=AFTER, notes=notes)[1]["resume_bullets.md"].splitlines() if line.startswith("- ")]
    assert len(bullets) == 4
    assert bullets[0].startswith("- Cut under-triage of serious incidents from 12 of 30 to 3 of 30")
    assert "adding examples to the severity prompt" in bullets[0]
    text = "\n".join(bullets)
    assert "stub model" in text and "self-written" in text
    assert "severity error" not in text.lower()  # inconclusive
    assert "300" not in text  # 2 to 600 per minute must not become "300x"


def test_few_results_give_few_bullets(report):
    page = report(after={"recovery": AFTER["recovery"]})[1]["resume_bullets.md"]
    assert len([line for line in page.splitlines() if line.startswith("- ")]) == 1
    assert "Only 1" in page


def test_different_app_versions_and_uncommitted_changes_are_shown(report):
    after = changed(AFTER, "recovery", value={**AFTER["recovery"], "facts": {"app_code": "older"}, "uncommitted_changes": True})
    page = report(after=after)[1]["portfolio.md"]
    assert "more than one version of the app" in page and "uncommitted changes" in page


# --- Charts ---


def test_charts_are_valid_and_show_the_same_numbers(report):
    pages = report(after=AFTER)[1]
    charts = {name: page for name, page in pages.items() if name.endswith(".svg")}
    assert set(charts) == {"m1.svg", "m4.svg", "m6.svg"}
    texts = {name: "".join(ET.fromstring(svg).itertext()) for name, svg in charts.items()}
    assert "40.0%" in texts["m1.svg"] and "10.0%" in texts["m1.svg"]
    assert "18.0 s" in texts["m4.svg"] and "3.0 s" in texts["m4.svg"]
    assert all(f"charts/{name}" in pages["portfolio.md"] for name in charts)


def test_bars_are_drawn_to_scale(report):
    svg = ET.fromstring(report(after=AFTER)[1]["m1.svg"])
    widths = [float(bar.get("data-width")) for bar in svg.iter("{http://www.w3.org/2000/svg}path") if bar.get("data-width")]
    assert widths[0] == pytest.approx(4 * widths[1], rel=0.01)  # 40% against 10%


def test_no_chart_without_both_results(report):
    pages = report(after={"recovery": AFTER["recovery"]})[1]
    assert not [name for name in pages if name.endswith(".svg")]
    assert "charts/" not in pages["portfolio.md"]



@pytest.mark.parametrize(("after", "change", "status"), [(10, "3.0x better", "met"), (11, "2.7x better", "missed")])
def test_exactly_a_third_meets_the_target(report, after, change, status):
    before = changed(BEFORE, "reports", "splits", "test", value=part(m2=(30, 50)))
    new = changed(AFTER, "reports", "splits", "test", value=part(m1=(3, 30), m2=(after, 50)))
    cells = row(report(before, new)[1]["portfolio.md"], "M2")
    assert (cells[3], cells[5]) == (change, status)
