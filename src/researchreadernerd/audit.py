"""Audit a saved report JSON for completeness and provenance gaps.

Each `rrn` run writes `<paper>.json`, the structured analysis. The schema
guarantees the shape, but not that the extraction is complete: a benchmark
can come back with no numbers, no split, no citation, or rows whose value
or table location is blank, and nothing in the pipeline says so. This
module checks a saved report against the promises the report itself makes
(every number tied to where it came from, splits and metrics stated, the
proposed method present on each benchmark) with no model and no network,
so a thin extraction is visible before anyone builds on it.

Findings are errors (the report cannot support the claim it exists for:
no benchmarks, a benchmark with no numbers or none for the proposed
method, a blank value) or warnings (usable, but weaker than it looks:
no split stated, no citation, a value that is not a plain number and so
cannot be compared like for like). `--strict` turns errors into a
failing exit code for scripts. The paper's own caveats are carried
through verbatim, never reworded.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path

from pydantic import ValidationError

from .schema import PaperAnalysis


class AuditError(Exception):
    """A file that is not a saved report JSON, in words a user can act on."""


def load_analysis(path: Path) -> PaperAnalysis:
    """Read one `<paper>.json` written by a previous run."""
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as e:
        raise AuditError(f"cannot read {path}: {e.strerror or e}") from e
    try:
        return PaperAnalysis.model_validate_json(text)
    except ValidationError as e:
        raise AuditError(
            f"{path} is not a ResearchReaderNerd report JSON "
            f"(the <paper>.json a run writes): {e.errors()[0]['msg']}"
        ) from e


def _key(name: str) -> str:
    """Name identity: case, spacing and punctuation do not count."""
    return re.sub(r"[^a-z0-9]+", "", name.lower())


_NUMBER = re.compile(r"^[+-]?(\d{1,3}(,\d{3})+|\d+)(\.\d+)?$")


def _is_plain_number(value: str) -> bool:
    """True when a printed value starts with a plain number.

    "95.0 ± 0.1" and "96.5%" count; "n/a" and "12/30" do not, so they
    cannot take part in a like-for-like comparison.
    """
    head = value.split("±")[0].strip().removesuffix("%").strip()
    return bool(_NUMBER.match(head))


@dataclass
class Finding:
    severity: str  # "error" or "warning"
    code: str
    message: str
    benchmark: str | None = None

    def to_dict(self) -> dict:
        return {"severity": self.severity, "code": self.code,
                "benchmark": self.benchmark, "message": self.message}


@dataclass
class AuditReport:
    title: str
    counts: dict
    findings: list[Finding] = field(default_factory=list)
    caveats: list[str] = field(default_factory=list)

    @property
    def errors(self) -> list[Finding]:
        return [f for f in self.findings if f.severity == "error"]

    @property
    def warnings(self) -> list[Finding]:
        return [f for f in self.findings if f.severity == "warning"]

    def to_dict(self) -> dict:
        return {
            "title": self.title,
            "counts": self.counts,
            "summary": {"errors": len(self.errors), "warnings": len(self.warnings)},
            "findings": [f.to_dict() for f in self.findings],
            "caveats": self.caveats,
        }


def audit_analysis(analysis: PaperAnalysis) -> AuditReport:
    """Check one analysis; findings in reading order, report first."""
    findings: list[Finding] = []

    def add(severity, code, message, benchmark=None):
        findings.append(Finding(severity, code, message, benchmark))

    if not analysis.title.strip():
        add("error", "blank-title", "The paper's title is blank.")
    if not analysis.authors:
        add("warning", "no-authors", "No authors are listed.")
    if not analysis.proposed_method.strip():
        add("error", "blank-proposed-method", "The proposed method is not named.")
    if len(analysis.summary.split()) > 150:
        add("warning", "long-summary",
            f"The summary is {len(analysis.summary.split())} words; "
            "the schema asks for under 150.")
    if not analysis.benchmarks:
        add("error", "no-benchmarks",
            "No benchmarks were identified, so R2 is unanswered.")

    seen_benchmarks: dict[str, str] = {}
    for b in analysis.benchmarks:
        name = b.name.strip() or "(unnamed benchmark)"
        if not b.name.strip():
            add("error", "blank-benchmark-name", "A benchmark has no name.", name)
        elif _key(b.name) in seen_benchmarks:
            add("error", "duplicate-benchmark",
                f"'{b.name}' duplicates '{seen_benchmarks[_key(b.name)]}'; "
                "the same benchmark is listed twice.", name)
        else:
            seen_benchmarks[_key(b.name)] = b.name
        if not b.task.strip():
            add("warning", "blank-task", "No task is stated.", name)
        if not b.splits:
            add("warning", "no-splits",
                "No split is stated, so its numbers cannot be compared "
                "like for like.", name)
        if not b.metrics:
            add("warning", "no-metrics", "No metrics are listed.", name)
        if not (b.cited_as or "").strip():
            add("warning", "no-citation",
                "The paper gives no reference for this benchmark.", name)
        if not b.results:
            add("error", "no-results", "No numbers are reported on it.", name)
            # Still flag listed metrics with no rows, below.
        elif not any(r.is_proposed_method for r in b.results):
            add("error", "no-proposed-result",
                f"No row is marked as the proposed method "
                f"({analysis.proposed_method}).", name)

        listed = {_key(m): m for m in b.metrics}
        reported = set()
        seen_rows: dict[tuple, str] = {}
        for r in b.results:
            reported.add(_key(r.metric))
            if not r.method.strip():
                add("error", "blank-method", "A result row has no method.", name)
            if not r.value.strip():
                add("error", "blank-value",
                    f"{r.method or 'A row'} ({r.metric}) has a blank value.", name)
            elif not _is_plain_number(r.value):
                add("warning", "non-numeric-value",
                    f"{r.method} ({r.metric}) is '{r.value}', not a plain "
                    "number, so it cannot be compared like for like.", name)
            if not r.location.strip():
                add("warning", "blank-location",
                    f"{r.method} ({r.metric}) does not say which table or "
                    "figure it comes from.", name)
            if listed and _key(r.metric) not in listed:
                add("warning", "unlisted-metric",
                    f"Rows report '{r.metric}', which is not in the "
                    "benchmark's metric list.", name)
            row_key = (_key(r.method), _key(r.metric))
            exact = row_key + (r.value.strip(), r.location.strip())
            if exact in seen_rows:
                add("warning", "duplicate-result",
                    f"{r.method} ({r.metric}) = {r.value} appears twice.", name)
            elif row_key in seen_rows:
                add("warning", "conflicting-result",
                    f"{r.method} ({r.metric}) is reported as both "
                    f"{seen_rows[row_key]} and {r.value}; check which "
                    "table each came from.", name)
            seen_rows.setdefault(row_key, r.value.strip())
            seen_rows[exact] = r.value.strip()
        for key, metric in listed.items():
            if key not in reported:
                add("warning", "metric-without-results",
                    f"'{metric}' is listed as a metric but no row reports it.",
                    name)

    counts = {
        "benchmarks": len(analysis.benchmarks),
        "results": sum(len(b.results) for b in analysis.benchmarks),
        "proposed_results": sum(
            1 for b in analysis.benchmarks for r in b.results if r.is_proposed_method
        ),
    }
    return AuditReport(title=analysis.title, counts=counts,
                       findings=findings, caveats=list(analysis.caveats))


def render_audit(report: AuditReport) -> str:
    lines = [
        f"# Audit: {report.title or '(untitled)'}",
        "",
        f"{report.counts['benchmarks']} benchmarks, "
        f"{report.counts['results']} result rows "
        f"({report.counts['proposed_results']} for the proposed method). "
        f"{len(report.errors)} errors, {len(report.warnings)} warnings.",
        "",
    ]
    if not report.findings:
        lines += ["No findings: every benchmark states its splits, metrics "
                  "and citation, and every number names its table.", ""]
    for severity, heading in (("error", "Errors"), ("warning", "Warnings")):
        group = [f for f in report.findings if f.severity == severity]
        if group:
            lines += [f"## {heading}", ""]
            for f in group:
                where = f"**{f.benchmark}**: " if f.benchmark else ""
                lines.append(f"- {where}{f.message} (`{f.code}`)")
            lines.append("")
    if report.caveats:
        lines += ["## Caveats from the report", ""]
        lines += [f"- {c}" for c in report.caveats]
        lines.append("")
    return "\n".join(lines).rstrip()


def audit_json(report: AuditReport) -> str:
    return json.dumps(report.to_dict(), indent=2)
