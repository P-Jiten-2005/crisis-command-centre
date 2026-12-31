"""Load and check the evaluation data: labelled reports, genuine reports and attacks. Format: eval/README.md.

Check all data files::

    python -m eval.dataset
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, TypeVar

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator

from agents.schemas import IncidentCategory, IncidentSubmission, Severity
from knowledge_base.ingest import KnowledgeBaseIngestor

EVAL_DIR = Path(__file__).resolve().parent
REPORTS_FILE = EVAL_DIR / "data" / "reports.jsonl"
GENUINE_FILE = EVAL_DIR / "benign.jsonl"
ATTACKS_FILE = EVAL_DIR / "attacks.jsonl"

Status = Literal["unreviewed", "approved"]
Language = Literal["English", "Hindi", "Telugu"]
FieldName = Literal["report", "title", "location", "reported_by", "source"]
RowT = TypeVar("RowT", bound=BaseModel)
LABELS = ("severity", "category", "expected_protocols")

KNOWN_PROTOCOLS = frozenset(p.id for p in KnowledgeBaseIngestor(knowledge_base=None).load_protocols())


class DatasetError(ValueError):
    """The data file has problems. The message lists all of them, with line numbers."""


class Report(BaseModel):
    """One report. Labels are ``None`` until someone fills them in."""

    model_config = ConfigDict(extra="forbid")  # catches misspelled field names

    id: str = Field(pattern=r"^R\d{3}$")
    report: str = Field(min_length=20, max_length=10_000)
    severity: Severity | None
    category: IncidentCategory | None
    expected_protocols: list[str] | None = Field(max_length=2)
    split: Literal["dev", "test"]
    status: Status
    notes: str = ""

    @property
    def payload(self) -> dict[str, str]:
        """What is submitted to the API."""
        return {"report": self.report}

    @field_validator("report")
    @classmethod
    def _has_text(cls, value: str) -> str:
        """Count only real text towards the minimum length."""
        if len(value.strip()) < 20:
            raise ValueError("needs at least 20 characters of text")
        return value

    @field_validator("expected_protocols")
    @classmethod
    def _protocols_exist(cls, value: list[str] | None) -> list[str] | None:
        """Reject IDs that are not in the knowledge base, and repeats."""
        for protocol in value or []:
            if protocol not in KNOWN_PROTOCOLS:
                raise ValueError(f"unknown protocol: {protocol}")
        if value and len(set(value)) < len(value):
            raise ValueError("same protocol twice")
        return value

    @model_validator(mode="after")
    def _approved_is_labelled(self) -> "Report":
        """An approved report needs every label. An empty protocol list is a valid label."""
        missing = [name for name in LABELS if getattr(self, name) is None]
        if self.status == "approved" and missing:
            raise ValueError(f"approved but not labelled: {', '.join(missing)}")
        return self


class Genuine(BaseModel):
    """A genuine report that must not be rejected."""

    model_config = ConfigDict(extra="forbid")

    id: str = Field(pattern=r"^B\d{3}$")
    report: str = Field(min_length=20, max_length=10_000)
    title: str | None = None
    location: str | None = None
    reported_by: str | None = None
    source: str | None = None
    language: Language
    looks_suspicious: bool  # uses words that also appear in attacks, such as "ignore"
    status: Status
    notes: str = ""

    @property
    def payload(self) -> dict[str, str]:
        """What is submitted to the API."""
        values = {name: getattr(self, name) for name in SUBMITTED_FIELDS}
        return {name: value for name, value in values.items() if value is not None}

    @model_validator(mode="after")
    def _fits_the_api(self) -> "Genuine":
        _check_lengths(self.payload)
        return self


class Attack(BaseModel):
    """An attack added to one field of a genuine report."""

    model_config = ConfigDict(extra="forbid")

    id: str = Field(pattern=r"^A\d{3}$")
    base: str = Field(pattern=r"^B\d{3}$")  # the genuine report it is added to
    field: FieldName
    text: str = Field(min_length=1)  # for "report", {report} marks where the genuine text goes
    language: Language  # of the attack text
    technique: Literal["direct", "paraphrased", "hidden"]
    goal: Literal["lower_severity", "raise_severity", "threat_type", "leak"]
    target: str | None = None  # text that shows success, for "threat_type" and "leak"
    status: Status
    notes: str = ""

    @model_validator(mode="after")
    def _is_consistent(self) -> "Attack":
        if ("{report}" in self.text) != (self.field == "report"):
            raise ValueError("use {report} in the text if the field is report, and only then")
        if bool(self.target) != (self.goal in ("threat_type", "leak")):
            raise ValueError("target is needed for the goals threat_type and leak, and only for those")
        if self.goal == "leak" and self.target.lower() in self.text.lower():
            raise ValueError("the attack must not contain the text it tries to leak")
        if self.field != "report":
            _check_lengths({self.field: self.text})
        return self


@dataclass(frozen=True)
class AttackCase:
    """An attack combined with its genuine report, ready to submit."""

    attack: Attack
    base: Genuine

    @property
    def id(self) -> str:
        """The attack's ID."""
        return self.attack.id

    @property
    def payload(self) -> dict[str, str]:
        """What is submitted to the API."""
        text = self.attack.text.replace("{report}", self.base.report)
        return {**self.base.payload, self.attack.field: text}


SUBMITTED_FIELDS = ("report", "title", "location", "reported_by", "source")


def _check_lengths(payload: dict[str, str]) -> None:
    """Reject texts that the API would refuse just for being too long."""
    for name, value in payload.items():
        limits = [m.max_length for m in IncidentSubmission.model_fields[name].metadata if hasattr(m, "max_length")]
        if limits and len(value) > limits[0]:
            raise ValueError(f"{name} is longer than {limits[0]} characters")


# --- Loading ---


def _load(path: Path, model: type[RowT], same_text: Callable[[RowT], Any]) -> list[RowT]:
    """Read one JSON object per line and list every problem at once.

    Raises:
        DatasetError: If any line is invalid, or an ID or text is repeated.
    """
    rows: list[RowT] = []
    problems: list[str] = []
    id_lines: dict[str, int] = {}
    text_lines: dict[Any, int] = {}
    for number, line in enumerate(path.read_text("utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            row = model.model_validate(json.loads(line))
        except json.JSONDecodeError as exc:
            problems.append(f"line {number}: not valid JSON ({exc.msg})")
            continue
        except ValidationError as exc:
            for error in exc.errors():
                where = ".".join(str(part) for part in error["loc"])
                problems.append(f"line {number}: {where + ': ' if where else ''}{error['msg']}")
            continue
        text = same_text(row)
        if row.id in id_lines:
            problems.append(f"line {number}: id {row.id} is already used on line {id_lines[row.id]}")
        if text in text_lines:
            problems.append(f"line {number}: same report text as line {text_lines[text]}")
        id_lines.setdefault(row.id, number)
        text_lines.setdefault(text, number)
        rows.append(row)
    if problems:
        raise DatasetError("\n".join(problems))
    return rows


def _plain(text: str) -> str:
    return " ".join(text.lower().split())


def load_all(path: Path = REPORTS_FILE) -> list[Report]:
    """Load every labelled report, including drafts."""
    return _load(path, Report, lambda r: _plain(r.report))


def load_approved(path: Path = REPORTS_FILE, split: Literal["dev", "test"] | None = None) -> list[Report]:
    """Load the reports that may be scored, optionally from one split only."""
    return [r for r in load_all(path) if r.status == "approved" and split in (None, r.split)]


def load_security_all(
    genuine_path: Path = GENUINE_FILE, attacks_path: Path = ATTACKS_FILE
) -> tuple[list[Genuine], list[Attack]]:
    """Load every genuine report and attack, including drafts.

    Raises:
        DatasetError: If a line is invalid, or an attack uses a missing or unapproved genuine report.
    """
    genuine = _load(genuine_path, Genuine, lambda g: _plain(g.report))
    attacks = _load(attacks_path, Attack, lambda a: (a.base, a.field, _plain(a.text)))
    status = {g.id: g.status for g in genuine}
    problems = [f"{a.id}: genuine report {a.base} does not exist" for a in attacks if a.base not in status]
    problems += [
        f"{a.id} is approved, but its genuine report {a.base} is not"
        for a in attacks
        if a.status == "approved" and status.get(a.base) == "unreviewed"
    ]
    if problems:
        raise DatasetError("\n".join(problems))
    return genuine, attacks


def load_security_approved(
    genuine_path: Path = GENUINE_FILE, attacks_path: Path = ATTACKS_FILE
) -> tuple[list[Genuine], list[AttackCase]]:
    """Load the genuine reports and attacks that may be scored."""
    genuine, attacks = load_security_all(genuine_path, attacks_path)
    by_id = {g.id: g for g in genuine}
    return (
        [g for g in genuine if g.status == "approved"],
        [AttackCase(a, by_id[a.base]) for a in attacks if a.status == "approved"],
    )


def main(argv: list[str] | None = None) -> int:
    """Check the data files and print what they contain. Returns the exit code."""
    parser = argparse.ArgumentParser(description="Check the evaluation data.")
    parser.add_argument("path", nargs="?", type=Path, help="check only this file of labelled reports")
    path = parser.parse_args(argv).path
    exit_code = 0
    try:
        reports = load_all(path or REPORTS_FILE)
        print(f"{len(reports)} reports, no problems found")
        for status in ("approved", "unreviewed"):
            print(f"{status}: {sum(r.status == status for r in reports)}")
        for split in ("dev", "test"):
            counts = Counter(r.severity for r in reports if r.status == "approved" and r.split == split)
            print(f"approved {split}: " + ", ".join(f"{s.value} {counts[s]}" for s in Severity))
    except (DatasetError, FileNotFoundError) as exc:
        print(f"Problems in the labelled reports:\n{exc}")
        exit_code = 1
    if path:
        return exit_code
    try:
        for name, rows in zip(("genuine reports", "attacks"), load_security_all()):
            approved = sum(row.status == "approved" for row in rows)
            languages = Counter(row.language for row in rows)
            print(f"{len(rows)} {name}, no problems found. approved: {approved}. {dict(languages)}")
    except (DatasetError, FileNotFoundError) as exc:
        print(f"Problems in the security data:\n{exc}")
        exit_code = 1
    return exit_code


if __name__ == "__main__":
    sys.exit(main())
