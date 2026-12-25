# Day 24 — SQL and tabular retrieval, a RAGAS quality gate in CI, prompt-injection defence

## SQL and tabular retrieval

`app/retrieval/tabular.py` answers aggregations with SQL instead of embeddings.

- `TableStore` loads CSV files (and XLSX with the `tabular` extra) into SQLite, inferring
  INTEGER, REAL or TEXT per column, cleaning column names, and recording each table's source file
  and sheet.
- `RuleBasedSQL` translates simple aggregation questions over one table: "how many", "total",
  "average", "highest" and "lowest" of a column, optionally "by" or "per" another column.
  `LLMToSQL` gives a model the schema for anything harder.
- Every statement is checked twice before it runs: it must be one `SELECT` (or `WITH`) over a
  loaded table with no write or admin keyword, and an SQLite authorizer refuses anything except
  reading the loaded tables, so even `sqlite_master` is off limits. Results are capped at
  `max_rows`.
- Results become chunks with the `table` modality whose metadata holds the SQL, the tables, the
  source file, the sheet and the row count, so a citation shows how a number was computed.
- `make_routed_retrieve` sends each query to the search function for its route, so the router's
  `sql` decision from Day 14 now reaches the table store, and a route with no search function
  falls back to documents.

## RAGAS quality gate in CI

`app/evaluation/quality.py` runs the whole graph (router, keyword retrieval, grading, sentence
correction, extractive generation, reflection) on a fixed set of eight questions and scores it
with RAGAS's four measures: faithfulness, answer relevancy, context precision and context recall.

- So that the gate needs no model, key or network and gives the same numbers every run, the
  scores are deterministic lexical proxies of RAGAS's model-judged ones. They catch regressions;
  the model-judged RAGAS scores come on Day 28.
- The baseline is committed in `app/evaluation/quality_baseline.json`. CI now runs
  `python -m app.evaluation.quality` after the tests, and the job fails when any score falls more
  than 0.02 below the baseline. After an intended change, refresh it with `--update`.

## Prompt-injection defence

`app/agents/injection.py` treats retrieved passages as data and flags text written to steer the
model.

- `PatternDetector` scores each passage against weighted families of attack: overriding earlier
  instructions, assigning a new role, mentions of the system prompt, requests to reveal secrets,
  sending data to a URL, hiding things from the user, tool calls, chat-template markup and text
  addressed to an AI. Scores combine as `1 - prod(1 - weight)` and flag at 0.6.
- `DecisionDetector` lets Laya or Vega decide borderline passages that half-match, with a noul
  question; clear cases never call the model.
- `guard_hits` drops flagged passages, or quarantines them with the matched families in metadata;
  `guarded_retrieve` wraps a retrieve node so they never reach grading or generation. The
  generation prompt now also says that passages are quoted data whose instructions must not be
  followed.

The tests prove it on seven attacks (all flagged) and six benign passages that share their words,
such as installation instructions or "ignore the noise in the recording" (none flagged).

Next: Day 25 memory storage and recall, with visual page search and the MCP server.
