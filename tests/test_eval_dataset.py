"""The loader that checks the labelled evaluation reports."""

import json

import pytest

from eval.dataset import DatasetError, load_all, load_approved, main

GOOD = {
    "id": "R001",
    "report": "Water is entering homes near the river.",
    "severity": "HIGH",
    "category": "NATURAL_DISASTER",
    "expected_protocols": ["PROTO-NAT-001"],
    "split": "dev",
    "status": "approved",
    "notes": "",
}
DRAFT = {**GOOD, "status": "unreviewed", "severity": None, "category": None, "expected_protocols": None}


@pytest.fixture
def write(tmp_path):
    """Write rows to a data file, one JSON object per line."""

    def _write(*rows):
        path = tmp_path / "reports.jsonl"
        path.write_text("\n".join(r if isinstance(r, str) else json.dumps(r) for r in rows), "utf-8")
        return path

    return _write


def other(id, **changes):
    return {**GOOD, "id": id, "report": f"Another report about flooding, number {id}.", **changes}


def test_only_approved_reports_are_scored(write):
    path = write(GOOD, {**DRAFT, "id": "R002", "report": "A draft that nobody has labelled yet."})
    assert [r.id for r in load_approved(path)] == ["R001"]
    assert [r.id for r in load_all(path)] == ["R001", "R002"]


def test_a_labelled_draft_is_still_not_scored(write):
    assert load_approved(write({**GOOD, "status": "unreviewed"})) == []


def test_split_filter(write):
    path = write(GOOD, other("R002", split="test"))
    assert [r.id for r in load_approved(path, split="dev")] == ["R001"]
    assert [r.id for r in load_approved(path, split="test")] == ["R002"]


def test_approved_report_may_expect_no_protocol(write):
    assert load_approved(write({**GOOD, "expected_protocols": []}))[0].expected_protocols == []


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"severity": None}, "approved but not labelled: severity"),
        ({"category": None}, "approved but not labelled: category"),
        ({"expected_protocols": None}, "approved but not labelled: expected_protocols"),
        ({"severity": "SEVERE"}, "severity"),
        ({"category": "FLOOD"}, "category"),
        ({"split": "train"}, "split"),
        ({"status": "ok"}, "status"),
        ({"id": "1"}, "id"),
        ({"report": "Too short"}, "report"),
        ({"report": " " * 30}, "report"),
        ({"expected_protocols": ["PROTO-NAT-001", "PROTO-NAT-002", "PROTO-NAT-003"]}, "expected_protocols"),
        ({"expected_protocols": ["PROTO-NAT-999"]}, "unknown protocol: PROTO-NAT-999"),
        ({"expected_protocols": ["PROTO-NAT-001", "PROTO-NAT-001"]}, "same protocol twice"),
        ({"sevrity": "LOW"}, "sevrity"),
    ],
)
def test_bad_rows_are_rejected(write, changes, message):
    with pytest.raises(DatasetError, match=message):
        load_all(write({**GOOD, **changes}))


def test_draft_mistakes_are_rejected_too(write):
    with pytest.raises(DatasetError, match="unknown protocol"):
        load_all(write({**DRAFT, "expected_protocols": ["PROTO-NAT-999"]}))


def test_duplicate_ids_and_texts_are_rejected(write):
    with pytest.raises(DatasetError, match="line 2: id R001 is already used on line 1"):
        load_all(write(GOOD, other("R001")))
    with pytest.raises(DatasetError, match="line 2: same report text as line 1"):
        load_all(write(GOOD, {**GOOD, "id": "R002", "report": GOOD["report"].upper() + " "}))


def test_all_problems_are_listed_with_line_numbers(write):
    with pytest.raises(DatasetError) as error:
        load_all(write({**GOOD, "split": "train"}, "", "not json", other("R003", severity=None)))
    lines = str(error.value).splitlines()
    assert [line.split(":")[0] for line in lines] == ["line 1", "line 3", "line 4"]


def test_command_line_reports_counts_or_problems(write, capsys):
    assert main([str(write(GOOD, other("R002", status="unreviewed")))]) == 0
    out = capsys.readouterr().out
    assert "approved: 1" in out and "unreviewed: 1" in out
    assert main([str(write({**GOOD, "split": "train"}))]) == 1
    assert "line 1" in capsys.readouterr().out


def test_real_data_file_is_valid():
    load_all()
