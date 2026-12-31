"""Load and check the labelled reports. Format: eval/README.md.

Check the data file::

    python -m eval.dataset
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator

from agents.schemas import IncidentCategory, Severity
from knowledge_base.ingest import KnowledgeBaseIngestor

REPORTS_FILE = Path(__file__).resolve().parent / "data" / "reports.jsonl"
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
    status: Literal["unreviewed", "approved"]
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


def load_all(path: Path = REPORTS_FILE) -> list[Report]:
    """Load every report, including drafts.

    Raises:
        DatasetError: If any line is invalid.
    """
    reports: list[Report] = []
    problems: list[str] = []
    id_lines: dict[str, int] = {}
    text_lines: dict[str, int] = {}
    for number, line in enumerate(path.read_text("utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            report = Report.model_validate(json.loads(line))
        except json.JSONDecodeError as exc:
            problems.append(f"line {number}: not valid JSON ({exc.msg})")
            continue
        except ValidationError as exc:
            for error in exc.errors():
                where = ".".join(str(part) for part in error["loc"])
                problems.append(f"line {number}: {where + ': ' if where else ''}{error['msg']}")
            continue
        text = " ".join(report.report.lower().split())
        if report.id in id_lines:
            problems.append(f"line {number}: id {report.id} is already used on line {id_lines[report.id]}")
        if text in text_lines:
            problems.append(f"line {number}: same report text as line {text_lines[text]}")
        id_lines.setdefault(report.id, number)
        text_lines.setdefault(text, number)
        reports.append(report)
    if problems:
        raise DatasetError("\n".join(problems))
    return reports


def load_approved(path: Path = REPORTS_FILE, split: Literal["dev", "test"] | None = None) -> list[Report]:
    """Load the reports that may be scored, optionally from one split only."""
    return [r for r in load_all(path) if r.status == "approved" and split in (None, r.split)]


def main(argv: list[str] | None = None) -> int:
    """Check a data file and print what it contains. Returns the exit code."""
    parser = argparse.ArgumentParser(description="Check the labelled reports.")
    parser.add_argument("path", nargs="?", type=Path, default=REPORTS_FILE)
    path = parser.parse_args(argv).path
    try:
        reports = load_all(path)
    except (DatasetError, FileNotFoundError) as exc:
        print(f"Problems found:\n{exc}")
        return 1
    print(f"{len(reports)} reports, no problems found")
    for status in ("approved", "unreviewed"):
        print(f"{status}: {sum(r.status == status for r in reports)}")
    approved = [r for r in reports if r.status == "approved"]
    for split in ("dev", "test"):
        counts = Counter(r.severity for r in approved if r.split == split)
        print(f"approved {split}: " + ", ".join(f"{s.value} {counts[s]}" for s in Severity))
    return 0


if __name__ == "__main__":
    sys.exit(main())
