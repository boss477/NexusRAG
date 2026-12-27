"""Score the full graph on the representative set with any judge, and compare judges.

``evaluate_pipeline`` runs every question in ``eval_set.EVAL_CASES`` through the offline graph
and scores each answer with a :class:`~app.evaluation.judges.Judge`. It reports the four RAGAS
metrics overall and per kind of question, plus how often the graph abstained on questions that
have no answer (it should) and on questions that do (it should not).

``compare_judges`` checks judges against the hand-labelled ``eval_set.JUDGED`` triples: how
often each judge's faithfulness and relevancy verdicts (score of at least 0.5) match the labels,
how often it gave a verdict at all, its errors and its latency. This is how Laya, Vega, an LLM
judge and the lexical proxies are compared on equal terms.

Run ``python -m app.evaluation.ragas_eval`` (lexical judge, offline) or pass ``--judge laya`` or
``--judge vega`` when those providers are configured.
"""

from __future__ import annotations

import argparse
import json
import time
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field

from app.agents.decisions import DecisionProviderError
from app.evaluation.eval_set import EVAL_CASES, EVAL_CORPUS, JUDGED, KINDS
from app.evaluation.judges import METRICS, DecisionJudge, Judge, JudgeInput, LexicalJudge
from app.evaluation.quality import build_offline_pipeline
from app.graph import initial_state


@dataclass(frozen=True)
class EvalReport:
    judge: str
    cases: int
    overall: dict[str, float | None]
    by_kind: dict[str, dict[str, float | None]]
    abstained_when_unanswerable: float
    answered_when_answerable: float
    judge_errors: int = 0


@dataclass(frozen=True)
class JudgeComparison:
    judge: str
    items: int
    faithfulness_agreement: float | None
    relevancy_agreement: float | None
    coverage: float
    errors: int
    mean_latency_ms: float
    disagreements: list[int] = field(default_factory=list)


def _mean(values: Sequence[float | None]) -> float | None:
    kept = [v for v in values if v is not None]
    return round(sum(kept) / len(kept), 4) if kept else None


def evaluate_pipeline(judge: Judge, cases: Sequence[dict] = EVAL_CASES,
                      corpus: dict[str, str] = EVAL_CORPUS) -> EvalReport:
    run = build_offline_pipeline(corpus)
    per_kind: dict[str, dict[str, list[float | None]]] = {k: {m: [] for m in METRICS} for k in KINDS}
    unanswerable = answerable = abstained_ok = answered_ok = errors = 0
    for case in cases:
        state = run(initial_state(case["question"], max_retries=1))
        answer = state.get("answer") or ""
        if not case["relevant"]:
            unanswerable += 1
            abstained_ok += not answer
            continue
        answerable += 1
        answered_ok += bool(answer)
        item = JudgeInput(case["question"], answer, tuple(h.chunk.text for h in state.get("relevant", [])),
                          case["reference"])
        try:
            scores = judge.judge(item)
        except DecisionProviderError:
            errors += 1
            continue
        for metric in METRICS:
            per_kind.setdefault(case["kind"], {m: [] for m in METRICS})[metric].append(scores.get(metric))
    by_kind = {kind: {m: _mean(v) for m, v in metrics.items()}
               for kind, metrics in per_kind.items() if any(metrics.values())}
    overall = {m: _mean([s for metrics in per_kind.values() for s in metrics[m]]) for m in METRICS}
    return EvalReport(
        judge=judge.name, cases=len(cases), overall=overall, by_kind=by_kind,
        abstained_when_unanswerable=round(abstained_ok / unanswerable, 4) if unanswerable else 1.0,
        answered_when_answerable=round(answered_ok / answerable, 4) if answerable else 1.0,
        judge_errors=errors,
    )


def compare_judges(judges: Sequence[Judge], items: Sequence[dict] = JUDGED,
                   threshold: float = 0.5) -> list[JudgeComparison]:
    reports = []
    for judge in judges:
        faithful_hits = faithful_n = relevant_hits = relevant_n = errors = answered = 0
        disagreements: list[int] = []
        latency = 0.0
        for index, labelled in enumerate(items):
            item = JudgeInput(labelled["question"], labelled["answer"], tuple(labelled["contexts"]))
            started = time.perf_counter()
            try:
                scores = judge.judge(item)
            except DecisionProviderError:
                errors += 1
                continue
            finally:
                latency += (time.perf_counter() - started) * 1000
            faithful, relevant = scores.get("faithfulness"), scores.get("answer_relevancy")
            if faithful is not None or relevant is not None:
                answered += 1
            wrong = False
            if faithful is not None:
                faithful_n += 1
                ok = (faithful >= threshold) == labelled["faithful"]
                faithful_hits += ok
                wrong |= not ok
            if relevant is not None:
                relevant_n += 1
                ok = (relevant >= threshold) == labelled["relevant"]
                relevant_hits += ok
                wrong |= not ok
            if wrong:
                disagreements.append(index)
        n = len(items)
        reports.append(JudgeComparison(
            judge=judge.name, items=n,
            faithfulness_agreement=round(faithful_hits / faithful_n, 4) if faithful_n else None,
            relevancy_agreement=round(relevant_hits / relevant_n, 4) if relevant_n else None,
            coverage=round(answered / n, 4) if n else 0.0, errors=errors,
            mean_latency_ms=round(latency / n, 3) if n else 0.0, disagreements=disagreements,
        ))
    return reports


def build_judge(name: str) -> Judge:
    if name == "lexical":
        return LexicalJudge()
    if name in {"laya", "vega"}:
        from app.agents.factory import build_decision_provider
        from app.config import Settings

        provider = build_decision_provider(Settings(decision_provider=name))
        if provider is None:
            raise SystemExit(f"{name} is not configured")
        return DecisionJudge(provider)
    raise SystemExit(f"unknown judge {name!r}; choose lexical, laya or vega")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="NexusRAG model-judged evaluation")
    parser.add_argument("--judge", action="append", default=None, help="lexical (default), laya or vega")
    args = parser.parse_args(argv)
    judges = [build_judge(name) for name in (args.judge or ["lexical"])]
    print(json.dumps({
        "pipeline": [asdict(evaluate_pipeline(j)) for j in judges],
        "judges": [asdict(r) for r in compare_judges(judges)],
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
