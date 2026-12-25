import json

from app.evaluation.quality import METRICS, QualityReport, compare, evaluate, main
from app.evaluation.quality_set import CASES, CORPUS


def test_offline_pipeline_meets_the_committed_baseline(capsys) -> None:
    assert main([]) == 0
    printed = json.loads(capsys.readouterr().out)
    assert set(METRICS) <= set(printed) and printed["cases"] == len(CASES)


def test_gate_fails_when_retrieval_degrades() -> None:
    broken = {key: "Lorem ipsum dolor sit amet." for key in CORPUS}
    report = evaluate(CASES, broken)
    assert report.context_recall < 0.5
    baseline = {m: 0.9 for m in METRICS}
    failures = compare(report, baseline, tolerance=0.02)
    assert any(f.startswith("context_recall fell") for f in failures)


def test_compare_respects_tolerance() -> None:
    report = QualityReport(0.95, 0.85, 0.99, 0.99, 8, 8)
    assert compare(report, {"faithfulness": 0.96}, tolerance=0.02) == []
    assert compare(report, {"faithfulness": 0.98}, tolerance=0.02) == ["faithfulness fell from 0.9800 to 0.9500"]
