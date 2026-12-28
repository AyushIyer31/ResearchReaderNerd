"""Compare two saved report JSON files like for like (the R4 seed).

Each `rrn` run already writes `<paper>.json`, the structured analysis, and
the README says later phases build on its benchmark list. This is the first
such step that needs no model and no network: given two papers' analyses,
line up the benchmarks they share and put their reported numbers side by
side, so "are the results much better than the competition?" can be answered
from data already on disk.

Matching is deliberately conservative. Benchmarks match when their names
agree after dropping case, spaces and punctuation ("CIFAR-10" = "cifar 10");
nothing fuzzier, so two different benchmarks are never merged by accident.
Within a shared benchmark, each paper's proposed method is paired with the
other's, and rows for the same method and metric are aligned. A numeric
delta (B - A) is shown only when both values parse as plain numbers after
stripping a leading "± ..." spread, a trailing "%" and thousands commas;
anything else is shown verbatim with no delta, because the report's job is
to show what each paper printed, not to invent arithmetic on it. Split or
metric differences between the two papers are flagged as warnings rather
than hidden, since numbers on different splits are not like for like.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path

from pydantic import ValidationError

from .schema import Benchmark, PaperAnalysis, Result


class CompareError(Exception):
    """A file that is not a saved report JSON, in words a user can act on."""


def load_analysis(path: Path) -> PaperAnalysis:
    """Read one `<paper>.json` written by a previous run."""
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as e:
        raise CompareError(f"cannot read {path}: {e.strerror or e}") from e
    try:
        return PaperAnalysis.model_validate_json(text)
    except ValidationError as e:
        raise CompareError(
            f"{path} is not a ResearchReaderNerd report JSON "
            f"(the <paper>.json a run writes): {e.errors()[0]['msg']}"
        ) from e


def _key(name: str) -> str:
    """Name identity for matching: case, spacing and punctuation do not count."""
    return re.sub(r"[^a-z0-9]+", "", name.lower())


_NUMBER = re.compile(r"^[+-]?(\d{1,3}(,\d{3})+|\d+)(\.\d+)?$")


def parse_value(value: str) -> float | None:
    """The number a printed value starts with, or None if it is not plain.

    "95.0 ± 0.1" -> 95.0, "96.5%" -> 96.5, "1,024" -> 1024.0.
    "n/a", "12/30", "0.9 (test)" -> None: shown verbatim, never averaged.
    """
    head = value.split("±")[0].strip().removesuffix("%").strip()
    if not _NUMBER.match(head):
        return None
    return float(head.replace(",", ""))


@dataclass
class ComparedRow:
    metric: str
    method_a: str | None
    value_a: str | None
    location_a: str | None
    method_b: str | None
    value_b: str | None
    location_b: str | None
    delta: float | None  # B - A, only when both values parse

    def to_dict(self) -> dict:
        return {
            "metric": self.metric,
            "method_a": self.method_a, "value_a": self.value_a, "location_a": self.location_a,
            "method_b": self.method_b, "value_b": self.value_b, "location_b": self.location_b,
            "delta": self.delta,
        }


@dataclass
class SharedBenchmark:
    name: str  # paper A's spelling
    name_b: str  # paper B's spelling, when it differs
    rows: list[ComparedRow]
    warnings: list[str] = field(default_factory=list)
    notes_a: str | None = None
    notes_b: str | None = None

    def to_dict(self) -> dict:
        return {
            "benchmark": self.name,
            "benchmark_b": self.name_b,
            "warnings": self.warnings,
            "notes_a": self.notes_a,
            "notes_b": self.notes_b,
            "rows": [r.to_dict() for r in self.rows],
        }


@dataclass
class Comparison:
    shared: list[SharedBenchmark]
    only_a: list[str]
    only_b: list[str]

    def to_dict(self) -> dict:
        return {
            "shared": [s.to_dict() for s in self.shared],
            "only_a": self.only_a,
            "only_b": self.only_b,
        }


def _row(a: Result | None, b: Result | None) -> ComparedRow:
    va = parse_value(a.value) if a else None
    vb = parse_value(b.value) if b else None
    return ComparedRow(
        metric=(a or b).metric,
        method_a=a.method if a else None,
        value_a=a.value if a else None,
        location_a=a.location if a else None,
        method_b=b.method if b else None,
        value_b=b.value if b else None,
        location_b=b.location if b else None,
        delta=round(vb - va, 10) if va is not None and vb is not None else None,
    )


def _align(a: Benchmark, b: Benchmark) -> list[ComparedRow]:
    """Pair proposed-with-proposed per metric, then same method+metric rows.

    Whatever is left over on either side is kept as a one-sided row: a
    baseline only one paper reports is information, not noise to drop.
    Duplicate (method, metric) rows pair off in printed order.
    """
    rows: list[ComparedRow] = []
    pool_b = list(b.results)

    def take(pred) -> Result | None:
        for i, r in enumerate(pool_b):
            if pred(r):
                return pool_b.pop(i)
        return None

    for ra in a.results:
        if ra.is_proposed_method:
            match = take(lambda r: r.is_proposed_method and _key(r.metric) == _key(ra.metric))
        else:
            match = take(lambda r: not r.is_proposed_method
                         and _key(r.method) == _key(ra.method)
                         and _key(r.metric) == _key(ra.metric))
        rows.append(_row(ra, match))
    rows += [_row(None, rb) for rb in pool_b]
    return rows


def _warnings(a: Benchmark, b: Benchmark) -> list[str]:
    out = []
    splits_a, splits_b = {_key(s) for s in a.splits}, {_key(s) for s in b.splits}
    if splits_a != splits_b:
        out.append(
            f"Different splits: A used {', '.join(a.splits) or 'not stated'}, "
            f"B used {', '.join(b.splits) or 'not stated'}; numbers may not be like for like."
        )
    metrics_a = {_key(m) for m in a.metrics}
    metrics_b = {_key(m) for m in b.metrics}
    if metrics_a != metrics_b:
        only = [m for m in a.metrics if _key(m) not in metrics_b]
        only += [m for m in b.metrics if _key(m) not in metrics_a]
        out.append(f"Metrics reported by only one paper: {', '.join(only)}.")
    return out


def compare_analyses(a: PaperAnalysis, b: PaperAnalysis) -> Comparison:
    """Line up two papers' benchmarks; shared first, in A's printed order."""
    by_key_b: dict[str, list[Benchmark]] = {}
    for bench in b.benchmarks:
        by_key_b.setdefault(_key(bench.name), []).append(bench)

    shared: list[SharedBenchmark] = []
    only_a: list[str] = []
    matched_b: set[int] = set()
    for bench_a in a.benchmarks:
        candidates = [x for x in by_key_b.get(_key(bench_a.name), []) if id(x) not in matched_b]
        if not candidates:
            only_a.append(bench_a.name)
            continue
        bench_b = candidates[0]
        matched_b.add(id(bench_b))
        shared.append(SharedBenchmark(
            name=bench_a.name,
            name_b=bench_b.name,
            rows=_align(bench_a, bench_b),
            warnings=_warnings(bench_a, bench_b),
            notes_a=bench_a.notes,
            notes_b=bench_b.notes,
        ))
    only_b = [x.name for x in b.benchmarks if id(x) not in matched_b]
    return Comparison(shared=shared, only_a=only_a, only_b=only_b)


def _cell(text: str | None) -> str:
    return " ".join((text or "—").split()).replace("|", "\\|")


def _delta(row: ComparedRow) -> str:
    if row.delta is None:
        return "—"
    return f"{row.delta:+g}"


def render_comparison(c: Comparison, a: PaperAnalysis, b: PaperAnalysis) -> str:
    lines = [
        f"# {a.title} vs {b.title}",
        "",
        f"- **A:** {a.title} — proposed method {a.proposed_method}",
        f"- **B:** {b.title} — proposed method {b.proposed_method}",
        "",
        "Delta is B − A, shown only where both papers print a plain number. "
        "Check each number against the table it is attributed to before relying on it.",
        "",
    ]
    if not c.shared:
        lines += ["The two papers report no benchmark in common.", ""]
    for s in c.shared:
        heading = s.name if s.name_b == s.name else f"{s.name} (B calls it {s.name_b})"
        lines += [f"## {heading}", ""]
        lines += [f"> ⚠ {w}" for w in s.warnings]
        if s.warnings:
            lines.append("")
        if s.notes_a:
            lines += [f"**A's comparison notes:** {s.notes_a}", ""]
        if s.notes_b:
            lines += [f"**B's comparison notes:** {s.notes_b}", ""]
        lines += [
            f"| Metric | A: method | A: value | B: method | B: value | Delta (B − A) |",
            "| --- | --- | --- | --- | --- | --- |",
        ]
        for r in s.rows:
            lines.append(
                f"| {_cell(r.metric)} | {_cell(r.method_a)} | {_cell(r.value_a)} "
                f"| {_cell(r.method_b)} | {_cell(r.value_b)} | {_delta(r)} |"
            )
        lines.append("")
    if c.only_a:
        lines += [f"## Only in A", "", ", ".join(c.only_a), ""]
    if c.only_b:
        lines += [f"## Only in B", "", ", ".join(c.only_b), ""]
    return "\n".join(lines)


def comparison_json(c: Comparison, a: PaperAnalysis, b: PaperAnalysis) -> str:
    data = {
        "a": {"title": a.title, "proposed_method": a.proposed_method},
        "b": {"title": b.title, "proposed_method": b.proposed_method},
        **c.to_dict(),
    }
    return json.dumps(data, indent=2, ensure_ascii=False)
