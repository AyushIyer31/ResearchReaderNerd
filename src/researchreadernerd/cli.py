"""Command-line entry point: rrn <pdf path | arXiv ID | arXiv URL>,
or rrn audit <report.json> to check a saved report for gaps."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from .analyze import DEFAULT_EFFORT, DEFAULT_MODEL, Prompts
from .llm import is_local_model, make_client
from .paper import PaperError, load_paper, parse_arxiv_id
from .run import BUDGET_USD, describe_error, run_pipeline, save_run
from .storage import LocalStorage


def load_dotenv(path: Path = Path(".env")) -> None:
    """Set KEY=value lines from a .env file, without overriding variables already set."""
    if not path.is_file():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.removeprefix("export ").split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip("'\""))


def _audit_main(argv: list[str]) -> int:
    """`rrn audit report.json [--json] [--strict]`: no model, no network, no .env."""
    from .audit import AuditError, audit_analysis, audit_json, load_analysis, render_audit

    parser = argparse.ArgumentParser(
        prog="rrn audit",
        description="Check a saved report JSON for completeness and provenance gaps: "
                    "benchmarks with no numbers, missing splits or citations, blank "
                    "values, and rows that do not name their table.",
    )
    parser.add_argument("report", type=Path, help="A <paper>.json from an earlier run.")
    parser.add_argument("--json", action="store_true", help="Print the audit as JSON.")
    parser.add_argument("--strict", action="store_true",
                        help="Exit 1 when the audit finds errors (for scripts).")
    parser.add_argument("-o", "--out", type=Path, help="Write to this file instead of stdout.")
    args = parser.parse_args(argv)
    try:
        report = audit_analysis(load_analysis(args.report))
    except AuditError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    text = audit_json(report) if args.json else render_audit(report)
    if args.out:
        args.out.write_text(text + "\n", encoding="utf-8")
        print(f"Audit: {args.out}", file=sys.stderr)
    else:
        print(text)
    return 1 if args.strict and report.errors else 0


def main(argv: list[str] | None = None) -> int:
    if argv is None:
        argv = sys.argv[1:]
    if argv[:1] == ["audit"]:
        return _audit_main(argv[1:])
    parser = argparse.ArgumentParser(
        prog="rrn",
        description="Report a paper's benchmarks (R2) and benchmarks it might consider (R3).",
    )
    parser.add_argument("paper", help="Path to a PDF, an arXiv ID (2401.01234), or an arXiv URL.")
    parser.add_argument("-o", "--out-dir", type=Path, default=Path("reports"), help="Where to write the report (default: reports/).")
    parser.add_argument("--model", default=DEFAULT_MODEL,
                        help="An Ollama model (default: %(default)s) or a Claude model such as claude-haiku-5-5.")
    parser.add_argument("--effort", default=DEFAULT_EFFORT, choices=["low", "medium", "high", "xhigh", "max"],
                        help="Reasoning effort; Claude models only.")
    parser.add_argument("--skip-consider", action="store_true",
                        help="Only R2: skip the search for benchmarks the paper might consider.")
    args = parser.parse_args(argv)
    load_dotenv()

    try:
        paper = load_paper(args.paper)
    except PaperError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2

    print(f"Analyzing {paper.source} with {args.model}...", file=sys.stderr)
    prompts = Prompts()
    try:
        result, consideration, spend = run_pipeline(
            paper, make_client(args.model), prompts, model=args.model, effort=args.effort,
            consider=not args.skip_consider, arxiv_id=parse_arxiv_id(args.paper),
            progress=lambda stage: print(f"  {stage}...", file=sys.stderr),
        )
    except Exception as e:
        message = describe_error(e)
        if message is None:
            raise
        print(f"error: {message}", file=sys.stderr)
        return 1

    name = save_run(
        paper, result, prompts, storage=LocalStorage(args.out_dir), requested_model=args.model, effort=args.effort,
        consideration=consideration, spend=spend,
    )
    out = args.out_dir
    found = f"Found {len(result.analysis.benchmarks)} benchmarks"
    if consideration is not None:
        found += f", and {len(consideration.suggestions)} benchmarks to consider"
    cost = ("local model, no API cost" if is_local_model(args.model)
            else f"about ${spend.cost:.3f}; budget ${BUDGET_USD:.2f}")
    print(
        f"{found}.\n"
        f"Tokens: {spend.input_tokens:,} in, {spend.output_tokens:,} out ({cost})\n"
        f"Report: {out / (name + '.md')}\nWeb:    {out / (name + '.html')}\nData:   {out / (name + '.json')}",
        file=sys.stderr,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
