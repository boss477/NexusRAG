# NexusRAG design write-up

NexusRAG is a corrective, multimodal retrieval-augmented generation (RAG) system built over thirty
days, one tested slice a day. This write-up explains the design choices and reports the
numbers measured at the v1.0.0 release (Dec 28, 2026).

## Goals

1. **Answer only from evidence, or say so.** Every answer sentence cites a passage, and the
   system abstains when the evidence is weak.
2. **Run with nothing.** A fresh clone installs, tests and answers questions with no API key,
   GPU or model download. Models improve the answers; they are not required for it to work.
3. **Make every step visible.** Each question leaves a typed trace of the nodes it went through,
   which feeds LangSmith, Prometheus and the API response.

## The pipeline

```text
question
  -> route (rules, or Laya/Vega with abstention)        document | sql | multimodal | web | memory | graph
  -> retrieve (per route) -> injection guard
  -> grade passages, then single sentences (corrective RAG)
       relevant -> generate a cited answer -> reflect (is every sentence supported?)
       nothing relevant -> rewrite the query and retry, within a budget
       budget spent -> optional web search -> otherwise abstain
  -> finish: answered or abstained
```

The graph is a LangGraph `StateGraph` built from one transition table. Tests check that the
compiled graph has no edge outside the table, that every node writes only known state keys, and
that the retry budget cannot be overspent.

## Design choices

**Corrective retrieval at sentence level.** Passages are graded, and the ambiguous ones are cut
down to the sentences that bear on the question before generation. A passage that is half
relevant no longer drags its other half into the answer.

**Typed decisions with explicit abstention.** Laya and Vega answer typed questions (pick one,
score, true or false) with a probability per option. NexusRAG calibrates those probabilities
and refuses to act below a confidence floor or margin, falling back to the rules. A model that
is unsure, slow or down makes routing simpler; it never fails the request. Day 29 adds a
timeout and retries around both.

**Hybrid retrieval with rank fusion.** Dense search (Qdrant) and BM25 (SQLite FTS5) are fused
with Reciprocal Rank Fusion, which needs no score calibration between them, then optionally
reranked by a cross-encoder over at most thirty candidates to bound latency.

**One route per kind of question.** Tables go to SQL with a read-only authorizer, images and
recordings to visual and media search, recent events to the web, earlier conversations to
memory, and questions that join facts to the knowledge graph. An unbuilt route falls back to
documents, so a missing extra never stops a query.

**A knowledge graph for joins.** "Who manages the team that owns the Billing Service?" needs two
passages linked only by the shared entity "Payments". Entities and relations are extracted from
every sentence into SQLite; a question's entities are joined by the shortest path between them,
or by their neighbourhood ranked by the relations the question mentions. The path's passages are
fused with keyword hits by RRF and come back as ordinary cited hits.

**Grounding is checked twice.** The generator must cite a passage for every sentence, and the
reflection step then checks each sentence against its cited passage. An unsupported answer
triggers a rewrite or an abstention.

**Retrieved text is data, not instructions.** Passages that look like prompt injection are
dropped before grading, and the generation prompt marks passages as quoted data.

**Memory that tidies itself.** Each user's memories are recalled by keyword and meaning,
weighted by importance and recency, deduplicated on write, and consolidated in the background:
related memories merge, old sessions become summaries, and contradictions are flagged rather
than silently overwritten.

**Operations built in.** A question API, Prometheus metrics with a Grafana dashboard, LangSmith
traces, per-client rate limits, timeouts and one structured error shape. Tracing and metrics hang
off the same run sink, so the graph itself knows nothing about either.

## Numbers

All numbers come from the offline configuration (BM25, rule routing, lexical grading, extractive
generation, reflection), which is what CI runs. They measure the pipeline's structure, not a
language model.

**CI quality gate** (8 questions, runs on every push, fails on a drop of more than 0.02):

| Faithfulness | Answer relevancy | Context precision | Context recall |
|---|---|---|---|
| 1.00 | 0.87 | 1.00 | 1.00 |

**Representative set** (24 questions in six kinds; `python -m app.evaluation.ragas_eval`):

| | Faithfulness | Answer relevancy | Context precision | Context recall |
|---|---|---|---|---|
| Overall | 1.00 | 0.74 | 1.00 | 0.94 |
| Multi-hop | 1.00 | 0.52 | 1.00 | 0.67 |

- Abstained on 4 of 4 questions with no answer in the corpus.
- Answered 15 of 20 answerable questions. It answered none of the four paraphrase questions:
  keyword search cannot match "salary" to "salaries are paid". Dense or hybrid retrieval is the
  fix. It also missed one two-part question that asks two things at once, which query
  decomposition (Day 22) is built for but the offline pipeline does not switch on.

**Judges against hand labels** (12 answers, half wrong on purpose): the lexical judge agreed on
11 of 12 faithfulness and 11 of 12 relevancy verdicts. It passed one false claim that reused
the passage's words. Laya, Vega, LLM and RAGAS judges plug into the same comparison but need a
configured model, so they are not part of these numbers.

**Knowledge-graph route** (join questions, recall of every passage needed within the top k):
BM25 0.56, knowledge graph 1.00.

**Latency** (in-process, offline configuration, 120 questions on the build machine's CPU): p50 2.6 ms,
p95 3.6 ms per question. Model calls will dominate real latency.

**Tests:** 222 tests on Python 3.11 and 3.12, plus a Docker workflow that builds the image,
starts it and answers a question through the API. No test downloads weights or calls a paid
service; model providers are faked at their interfaces.

## Known limitations

- The offline numbers use lexical proxies. Model-judged RAGAS scores need an LLM and are not
  run in CI.
- The default answer generator is extractive: it quotes the best sentences rather than writing
  prose. An LLM generator plugs in behind `AnswerGenerator`.
- Entity extraction for the graph is rule-based. It misses lower-case entities and can mislabel
  relations inside relative clauses.
- The in-process service keeps its keyword index and graph in memory, so the API forgets them on
  restart. Persistent Qdrant and SQLite files are supported by the retrievers but not yet wired
  into the API.
- OCR needs a CUDA GPU, and visual page search and media need their extras and model weights.

## Where things are

- Configuration and model choices: [configuration.md](configuration.md)
- The thirty days: [30-day-plan.md](30-day-plan.md) and the `day-*.md` notes
- Evaluation: `app/evaluation/` · Operations: `app/ops/` · Graph route: `app/retrieval/knowledge_graph.py`
