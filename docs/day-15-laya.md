# Day 15 — Laya decision adapter

Added an optional Laya provider for fast typed text decisions, off by default.

Laya (`convaiinnovations/laya` on Hugging Face) is a small open decision model that answers
typed questions with probabilities instead of generating text. NexusRAG talks to a local
`laya-serve` process over HTTP.

- `app/agents/decisions.py` defines the provider-neutral contract that Vega will reuse:
  `DecisionQuestion` (choice, score or noul, where noul is the probability that a statement is
  true), `DecisionAnswer` (label, confidence, the full distribution, and whether it abstained)
  and the `DecisionProvider` protocol.
- Laya ships no abstain option, so NexusRAG adds one. `AbstentionPolicy` refuses an answer when
  the top option is below `min_confidence` or too close to the runner-up (`min_margin`).
  The model card describes the checkpoints as over-confident, so the policy also applies a
  temperature before the check; fit it on your own data.
- `LayaDecisionProvider` validates every answer: each question must be answered, and an answer
  that names an option that was not offered is an error, not a guess.
- `HttpLayaTransport` posts to `{LAYA_BASE_URL}/v1/systemone` with an optional bearer token,
  a timeout, and stdlib HTTP only. The request and response field names are NexusRAG's mapping
  of that endpoint; check them against the laya-serve version you deploy and override
  `build_payload` or `parse_response` if they differ.
- `DecisionRouter` asks Laya for the route and falls back to the Day 14 rule router when Laya
  abstains or fails, and the decision's reason says which happened.
- `build_router(settings)` returns the rule router unless `DECISION_PROVIDER=laya`, which needs
  `LAYA_BASE_URL`.

## Configuration

| Variable | Default | Meaning |
|---|---|---|
| `DECISION_PROVIDER` | `rules` | `rules` or `laya` |
| `DECISION_MIN_CONFIDENCE` | `0.6` | Abstain below this top probability |
| `DECISION_MIN_MARGIN` | `0.1` | Abstain when the top two options are this close |
| `LAYA_BASE_URL` | unset | For example `http://localhost:8080` |
| `LAYA_API_KEY` | unset | Sent as a bearer token when set |
| `LAYA_TIMEOUT_SECONDS` | `2.0` | Request timeout |
| `LAYA_TEMPERATURE` | `1.0` | Calibration temperature; above 1 softens |

Tests inject a fake transport and a fake HTTP opener, so they start no server and need no key.

Next: Day 16 Vega decision adapter.
