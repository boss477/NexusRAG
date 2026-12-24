# Day 19 — Query rewriting and retry

When grading finds no usable evidence, the graph now rewrites the query and tries again, within a
fixed budget, and can fall back to web search once the budget is spent.

- `RuleBasedRewriter` is the deterministic baseline. Attempt 1 strips the question to its content
  words, which suits keyword search. Each later attempt drops the trailing qualifier, broadening
  the query, but never below two words.
- `LLMRewriter` wraps any completion function. It takes the first line of the reply and falls back
  to the rules when the model fails, replies with nothing, repeats the failed query or writes more
  than `max_chars`.
- `make_rewrite_node` writes the new `active_query`. The original `query` is never overwritten,
  so the final answer is still judged against what the user asked.
- The retry budget from Day 13 bounds the loop: `GRAPH_MAX_RETRIES` (default 2) rewrites, then
  the graph moves on.
- Web fallback: `TavilyClient` calls Tavily's search API (`POST https://api.tavily.com/search`
  with a bearer key) through the standard library. `web_hits` turns results into chunks with the
  `web` modality, the page URL as the source, the page title and the retrieval time, and IDs
  derived from the URL so the same page always gets the same ID. Empty results are skipped.
- `make_web_node` searches for the original question and sends the hits through grading like
  any other evidence. A Tavily failure gives no hits instead of an error, and the graph abstains.
- The graph has a new `web_search` node with edges grade → web_search → grade. It runs at most
  once per query (`web_searched`), only after the retry budget is spent, and only when a web
  client is configured; without one the compiled graph has no web edges at all.

## Configuration

| Variable | Default | Meaning |
|---|---|---|
| `GRAPH_MAX_RETRIES` | `2` | Rewrites before the graph moves on |
| `WEB_FALLBACK` | `false` | Turn the Tavily fallback on |
| `TAVILY_API_KEY` | unset | Required when the fallback is on |
| `TAVILY_MAX_RESULTS` | `5` | Between 1 and 20 |
| `TAVILY_SEARCH_DEPTH` | `basic` | `basic`, `advanced` (2 credits), `fast` or `ultra-fast` |
| `TAVILY_TIMEOUT_SECONDS` | `10` | Request timeout |

Tests use a fake opener and a fake web client, so no key is needed and nothing calls Tavily.

Next: Day 20 generation and grounding.
