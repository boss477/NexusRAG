"""CI quality gate: run the full graph offline on a fixed set and fail when scores drop.

The four scores use RAGAS's names and meanings, measured with deterministic lexical proxies so
the gate needs no model, key or network and gives the same numbers on every run:

* faithfulness: share of answer sentences supported by the retrieved passages
* answer_relevancy: share of the question's content words the answer addresses
* context_precision: average precision of the retrieved passages against the labelled ones
* context_recall: share of reference-answer sentences supported by the retrieved passages

They are proxies, not RAGAS's model-judged scores (those arrive on Day 28). Their job here is to
catch regressions: ``python -m app.evaluation.quality`` compares each score with the committed
baseline and exits 1 when any falls by more than the tolerance.
"""

from __future__ import annotations

import argparse
import json
import sqlite3
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from uuid import NAMESPACE_URL, uuid5

from app.agents.correction import SentenceCorrector, split_sentences
from app.agents.generation import ExtractiveGenerator, make_generate_node
from app.agents.grading import CorrectiveGrader, GradeThresholds, LexicalGrader, make_grade_node
from app.agents.reflection import LexicalSupport, Reflector, make_reflect_node
from app.agents.rewrite import RuleBasedRewriter, make_rewrite_node
from app.agents.router import RuleBasedRouter, make_route_node
from app.evaluation.quality_set import CASES, CORPUS
from app.graph import GraphNodes, build_graph, initial_state
from app.retrieval.keyword import KeywordIndex
from app.schemas.documents import DocumentChunk, Modality

BASELINE = Path(__file__).with_name("quality_baseline.json")
METRICS = ("faithfulness", "answer_relevancy", "context_precision", "context_recall")


@dataclass(frozen=True)
class QualityReport:
    faithfulness: float
    answer_relevancy: float
    context_precision: float
    context_recall: float
    answered: int
    cases: int


def build_offline_pipeline(corpus: dict[str, str] = CORPUS):
    index = KeywordIndex(sqlite3.connect(":memory:"))
    chunks = [
        DocumentChunk(
            chunk_id=uuid5(NAMESPACE_URL, f"quality:{key}"), document_id=uuid5(NAMESPACE_URL, key),
            text=text, source=f"{key}.md", modality=Modality.TEXT, ordinal=0, metadata={"key": key},
        )
        for key, text in corpus.items()
    ]
    index.upsert(chunks)
    grader = CorrectiveGrader([LexicalGrader()], GradeThresholds(relevant=0.6, irrelevant=0.2))
    nodes = GraphNodes(
        route=make_route_node(RuleBasedRouter()),
        retrieve=lambda state: {"hits": index.search(state["active_query"], 3)},
        grade=make_grade_node(grader, SentenceCorrector(grader, min_keep_chars=20)),
        rewrite=make_rewrite_node(RuleBasedRewriter()),
        generate=make_generate_node(ExtractiveGenerator()),
        reflect=make_reflect_node(Reflector()),
    )
    return build_graph(nodes)


def _supported(sentence: str, passages: list[str], checker: LexicalSupport) -> bool:
    return any((checker.support(sentence, p) or 0.0) >= 0.5 for p in passages)


def _average_precision(retrieved: list[str], relevant: set[str]) -> float:
    hits, total = 0, 0.0
    for rank, key in enumerate(retrieved, start=1):
        if key in relevant:
            hits += 1
            total += hits / rank
    return total / len(relevant) if relevant else 0.0


def evaluate(cases: list[dict] = CASES, corpus: dict[str, str] = CORPUS) -> QualityReport:
    run = build_offline_pipeline(corpus)
    checker, coverage = LexicalSupport(), LexicalGrader()
    sums = dict.fromkeys(METRICS, 0.0)
    answered = 0
    for case in cases:
        state = run(initial_state(case["question"], max_retries=1))
        passages = [h.chunk.text for h in state.get("relevant", [])]
        retrieved = [h.chunk.metadata.get("key", "") for h in state.get("hits", [])]
        answer = state.get("answer")
        if answer:
            answered += 1
            sentences = split_sentences(answer)
            sums["faithfulness"] += sum(_supported(s, passages, checker) for s in sentences) / len(sentences)
            sums["answer_relevancy"] += coverage.score(case["question"], answer) or 0.0
        sums["context_precision"] += _average_precision(retrieved, set(case["relevant"]))
        reference = split_sentences(case["reference"])
        sums["context_recall"] += sum(_supported(s, passages, checker) for s in reference) / len(reference)
    n = len(cases)
    return QualityReport(**{m: round(sums[m] / n, 4) for m in METRICS}, answered=answered, cases=n)


def compare(report: QualityReport, baseline: dict[str, float], tolerance: float) -> list[str]:
    return [
        f"{m} fell from {baseline[m]:.4f} to {getattr(report, m):.4f}"
        for m in METRICS
        if m in baseline and getattr(report, m) < baseline[m] - tolerance
    ]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="NexusRAG offline quality gate")
    parser.add_argument("--baseline", type=Path, default=BASELINE)
    parser.add_argument("--tolerance", type=float, default=0.02)
    parser.add_argument("--update", action="store_true", help="write the current scores as the baseline")
    args = parser.parse_args(argv)
    report = evaluate()
    print(json.dumps(asdict(report), indent=2))
    if args.update:
        args.baseline.write_text(json.dumps({m: getattr(report, m) for m in METRICS}, indent=2) + "\n")
        print(f"baseline written to {args.baseline}")
        return 0
    failures = compare(report, json.loads(args.baseline.read_text()), args.tolerance)
    for failure in failures:
        print(f"QUALITY GATE FAILED: {failure}", file=sys.stderr)
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
