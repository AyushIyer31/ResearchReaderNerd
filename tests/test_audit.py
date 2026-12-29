"""`rrn audit`: completeness/provenance checks over a saved report JSON."""

import json

from researchreadernerd import cli
from researchreadernerd.audit import AuditError, audit_analysis, load_analysis, render_audit
from researchreadernerd.schema import Benchmark, PaperAnalysis, Result


def _result(method="SampleNet", metric="accuracy", value="95.0", proposed=True,
            location="Table 1"):
    return Result(method=method, metric=metric, value=value,
                  is_proposed_method=proposed, location=location)


def _benchmark(**overrides):
    fields = dict(
        name="CIFAR-10", task="image classification", splits=["test"],
        metrics=["accuracy"], cited_as="Krizhevsky, 2009",
        results=[_result(), _result("Baseline", value="90.0", proposed=False)],
        notes="Numbers copied from Table 1.",
    )
    fields.update(overrides)
    return Benchmark(**fields)


def _analysis(**overrides):
    fields = dict(
        title="A Sample Paper", authors=["Ada Lovelace"],
        proposed_method="SampleNet", summary="A short summary.",
        benchmarks=[_benchmark()], caveats=[],
    )
    fields.update(overrides)
    return PaperAnalysis(**fields)


def _codes(report):
    return {f.code for f in report.findings}


def test_clean_report_has_no_findings():
    report = audit_analysis(_analysis())
    assert report.findings == []
    assert report.counts == {"benchmarks": 1, "results": 2, "proposed_results": 1}
    assert "No findings" in render_audit(report)


def test_missing_pieces_are_errors_and_warnings():
    report = audit_analysis(_analysis(benchmarks=[_benchmark(
        splits=[], metrics=["accuracy", "F1"], cited_as=None, results=[],
    )]))
    assert "no-results" in _codes(report)
    assert "no-splits" in _codes(report)
    assert "no-citation" in _codes(report)
    assert "metric-without-results" in _codes(report)  # F1 listed, never reported
    severities = {f.code: f.severity for f in report.findings}
    assert severities["no-results"] == "error"
    assert severities["no-splits"] == "warning"


def test_no_benchmarks_and_no_proposed_result_are_errors():
    assert "no-benchmarks" in _codes(audit_analysis(_analysis(benchmarks=[])))
    report = audit_analysis(_analysis(benchmarks=[_benchmark(
        results=[_result("Baseline", proposed=False)])]))
    assert "no-proposed-result" in _codes(report)


def test_duplicate_benchmarks_and_conflicting_rows():
    report = audit_analysis(_analysis(benchmarks=[
        _benchmark(results=[_result(value="95.0"), _result(value="96.0")]),
        _benchmark(name="cifar 10"),
    ]))
    assert "duplicate-benchmark" in _codes(report)
    assert "conflicting-result" in _codes(report)


def test_exact_duplicate_row_and_unlisted_metric():
    row = _result(metric="top-5 accuracy")
    report = audit_analysis(_analysis(benchmarks=[_benchmark(results=[row, row])]))
    assert "duplicate-result" in _codes(report)
    assert "unlisted-metric" in _codes(report)


def test_blank_and_non_numeric_values():
    report = audit_analysis(_analysis(benchmarks=[_benchmark(results=[
        _result(value="  ", location=""),
        _result("Baseline", value="n/a", proposed=False),
    ])]))
    assert "blank-value" in _codes(report)
    assert "blank-location" in _codes(report)
    assert "non-numeric-value" in _codes(report)


def test_report_level_gaps_and_caveats_carried_through():
    report = audit_analysis(_analysis(
        authors=[], summary=" ".join(["word"] * 200),
        caveats=["Split not stated for the ablation."],
    ))
    assert "no-authors" in _codes(report)
    assert "long-summary" in _codes(report)
    assert report.caveats == ["Split not stated for the ablation."]
    assert "Split not stated" in render_audit(report)
    assert report.to_dict()["caveats"] == report.caveats


def test_cli_audit_json_and_strict_exit(tmp_path, capsys):
    path = tmp_path / "paper.json"
    path.write_text(_analysis(benchmarks=[]).model_dump_json())
    assert cli.main(["audit", str(path), "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["title"] == "A Sample Paper"
    assert payload["summary"] == {"errors": 1, "warnings": 0}
    # --strict turns error findings into a failing exit, for scripts/CI.
    assert cli.main(["audit", str(path), "--strict"]) == 1
    capsys.readouterr()
    clean = tmp_path / "clean.json"
    clean.write_text(_analysis().model_dump_json())
    assert cli.main(["audit", str(clean), "--strict"]) == 0


def test_cli_audit_out_file_and_bad_input(tmp_path, capsys):
    path = tmp_path / "paper.json"
    path.write_text(_analysis().model_dump_json())
    out = tmp_path / "audit.md"
    assert cli.main(["audit", str(path), "-o", str(out)]) == 0
    assert "A Sample Paper" in out.read_text()
    bad = tmp_path / "bad.json"
    bad.write_text('{"not": "a report"}')
    assert cli.main(["audit", str(bad)]) == 2
    assert "error:" in capsys.readouterr().err
    try:
        load_analysis(tmp_path / "missing.json")
    except AuditError:
        pass
    else:
        raise AssertionError("expected AuditError")
