# Day 28 — RAGAS and LangSmith

Day 24's quality gate checks eight questions with lexical proxies so CI can catch regressions.
Day 28 adds a broader evaluation, model judges and tracing.

## A representative evaluation set

`app/evaluation/eval_set.py` holds twenty documents and twenty-four questions in six kinds:
single facts, paraphrases, numbers, two-passage (multi-hop) questions, questions with a
near-miss distractor passage, and questions with no answer in the corpus. Scores are reported
per kind, so a weakness in one kind is not averaged away.

It also holds twelve hand-labelled answers (half of them wrong on purpose) for checking judges.

## Judges

`app/evaluation/judges.py` scores an answer on RAGAS's four metrics (faithfulness, answer
relevancy, context precision, context recall). Every judge returns None for a metric it would
not score, so an abstention is never counted as a pass or a fail.

| Judge | How it scores | Needs |
|---|---|---|
| `LexicalJudge` | word-overlap proxies, as in the gate | nothing |
| `DecisionJudge` (Laya or Vega) | one true-or-false typed question per metric, in one call; the score is the probability of "true"; abstentions stay unscored | a Laya server or the `vega` extra |
| `LLMJudge` | any `complete(prompt)` function returns JSON; passages are marked as quoted data | an LLM |
| `RagasJudge` | RAGAS's own `Faithfulness`, `ResponseRelevancy`, `LLMContextPrecisionWithReference` and `LLMContextRecall` | the `ragas` extra and an LLM |

`compare_judges` measures each judge against the labels: agreement on faithfulness and on
relevancy (score of at least 0.5), coverage, errors and latency. A judge that says yes to
everything scores about 0.67 on faithfulness here, so agreement above that means something.

## Offline numbers (lexical judge)

`python -m app.evaluation.ragas_eval` runs the offline graph (BM25, lexical grading, extractive
generation, reflection) on the set:

| | Faithfulness | Answer relevancy | Context precision | Context recall |
|---|---|---|---|---|
| Overall | 1.00 | 0.74 | 1.00 | 0.94 |
| Multi-hop | 1.00 | 0.52 | 1.00 | 0.67 |

- It abstained on all four unanswerable questions and answered 15 of 20 answerable ones (it missed the four paraphrases and one two-part question).
- It answered none of the paraphrase questions: keyword search cannot match "salary" to
  "salaries are paid", and the reflection check then refuses the weak answer. Dense or hybrid
  retrieval (Days 9 to 12) is the fix; the offline set keeps BM25 so it runs with no model.
- The lexical judge agreed with the hand labels on 11 of 12 faithfulness and 11 of 12 relevancy
  verdicts. It passed a false claim that reused the passage's words ("every morning at 9 AM"),
  and marked one on-topic answer as off-topic because it shared few words with the question.

These are proxies. Model-judged numbers need `--judge laya`, `--judge vega` or `RagasJudge`
with a configured model, and are not run in CI.

## LangSmith traces

`app/graph/langsmith.py` sends every graph run to LangSmith as one parent run (question, answer,
status, route, retries) with a child run per node, timed from the node traces the graph already
keeps. Retrieval nodes are marked as retriever runs and generation as an LLM run.

- Off unless `LANGCHAIN_TRACING_V2=true` and `LANGCHAIN_API_KEY` are set; the `langsmith` package
  is an optional extra.
- `NexusService(sink=...)` traces every `ask`. A sink that fails is logged and ignored, so a
  LangSmith outage never changes or blocks an answer, and a graph error is recorded on the run
  before it is raised.

Tests use a fake client and fake providers: no key, model or network.

Next: Day 29 reliability and operations.
