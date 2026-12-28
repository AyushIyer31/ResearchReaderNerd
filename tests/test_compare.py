"""`rrn compare`: like-for-like comparison of two saved report JSON files."""

import json

from researchreadernerd import cli
from researchreadernerd.compare import compare_analyses, load_analysis, render_comparison
from researchreadernerd.schema import PaperAnalysis


def _analysis(title, method, benchmarks):
    return PaperAnalysis(
        title=title,
        authors=["A. Author"],
        proposed_method=method,
        summary="s",
        benchmarks=benchmarks,
        caveats=[],
    )


def _bench(name, results, splits=("test",), metrics=("accuracy",), notes=None):
    return {
        "name": name,
        "task": "classification",
        "splits": list(splits),
        "metrics": list(metrics),
        "cited_as": None,
        "results": results,
        "notes": notes,
    }


def _result(method, value, metric="accuracy", proposed=False, location="Table 1"):
    return {
        "method": method,
        "metric": metric,
        "value": value,
        "is_proposed_method": proposed,
        "location": location,
    }


A = _analysis(
    "Paper A",
    "AlphaNet",
    [
        _bench("CIFAR-10", [_result("AlphaNet", "95.0 ± 0.1", proposed=True),
                            _result("Baseline", "90.0")], notes="Baselines rerun."),
        _bench("OnlyA", [_result("AlphaNet", "10", proposed=True)]),
    ],
)
B = _analysis(
    "Paper B",
    "BetaNet",
    [
        # Same benchmark, spelled differently; same baseline, different number.
        _bench("cifar 10", [_result("BetaNet", "96.5%", proposed=True),
                            _result("Baseline", "89.5")], splits=("test", "val")),
        _bench("OnlyB", [_result("BetaNet", "20", proposed=True)]),
    ],
)


def test_shared_benchmark_matched_despite_spelling():
    c = compare_analyses(A, B)
    assert [s.name for s in c.shared] == ["CIFAR-10"]
    assert c.only_a == ["OnlyA"]
    assert c.only_b == ["OnlyB"]


def test_proposed_methods_and_numeric_delta():
    c = compare_analyses(A, B)
    rows = {(r.method_a, r.method_b): r for r in c.shared[0].rows}
    proposed = rows[("AlphaNet", "BetaNet")]
    assert proposed.value_a == "95.0 ± 0.1"
    assert proposed.value_b == "96.5%"
    assert proposed.delta == 1.5  # B - A, ± and % stripped


def test_same_method_rows_aligned():
    c = compare_analyses(A, B)
    baseline = [r for r in c.shared[0].rows if r.method_a == "Baseline"][0]
    assert baseline.method_b == "Baseline"
    assert baseline.delta == -0.5


def test_split_difference_is_flagged_not_hidden():
    c = compare_analyses(A, B)
    assert any("split" in w.lower() for w in c.shared[0].warnings)


def test_non_numeric_values_have_no_delta():
    a = _analysis("A", "M", [_bench("X", [_result("M", "n/a", proposed=True)])])
    b = _analysis("B", "N", [_bench("X", [_result("N", "1,024", proposed=True)])])
    row = compare_analyses(a, b).shared[0].rows[0]
    assert row.delta is None
    # Thousands separators parse when both sides are numeric.
    a2 = _analysis("A", "M", [_bench("X", [_result("M", "1,000", proposed=True)])])
    assert compare_analyses(a2, b).shared[0].rows[0].delta == 24.0


def test_render_is_markdown_with_both_papers_and_notes():
    text = render_comparison(compare_analyses(A, B), A, B)
    assert "Paper A" in text and "Paper B" in text
    assert "CIFAR-10" in text and "OnlyA" in text and "OnlyB" in text
    assert "Baselines rerun." in text  # comparison notes carried through
    assert "+1.5" in text


def test_cli_compare_reads_saved_report_json(tmp_path, capsys):
    pa, pb = tmp_path / "a.json", tmp_path / "b.json"
    pa.write_text(A.model_dump_json())
    pb.write_text(B.model_dump_json())
    assert cli.main(["compare", str(pa), str(pb)]) == 0
    out = capsys.readouterr().out
    assert "AlphaNet" in out and "BetaNet" in out


def test_cli_compare_json_output(tmp_path, capsys):
    pa, pb = tmp_path / "a.json", tmp_path / "b.json"
    pa.write_text(A.model_dump_json())
    pb.write_text(B.model_dump_json())
    assert cli.main(["compare", str(pa), str(pb), "--json"]) == 0
    data = json.loads(capsys.readouterr().out)
    assert data["only_a"] == ["OnlyA"]
    assert data["shared"][0]["benchmark"] == "CIFAR-10"


def test_cli_compare_rejects_a_non_report_file(tmp_path, capsys):
    bad = tmp_path / "bad.json"
    bad.write_text('{"not": "a report"}')
    good = tmp_path / "b.json"
    good.write_text(B.model_dump_json())
    assert cli.main(["compare", str(bad), str(good)]) == 2
    assert "error" in capsys.readouterr().err


def test_load_analysis_round_trip(tmp_path):
    p = tmp_path / "a.json"
    p.write_text(A.model_dump_json())
    assert load_analysis(p).proposed_method == "AlphaNet"
