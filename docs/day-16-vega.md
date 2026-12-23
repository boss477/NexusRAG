# Day 16 — Vega decision adapter

Added an optional Vega provider for long-context and multimodal decisions, off by default.

Vega ships inside the `laya` package: `laya.Agent(vegaml=True)` swaps Laya's small text encoder
for a 0.8B decoder reader (`VEGA_MODEL=4b` picks the 4B reader). It reads about 73k tokens,
images, audio and video, and every answer carries a conformal prediction set, an `abstain` flag
and a `route` of `auto` or `review`.

- `VegaDecisionProvider` loads the agent on first use. Text longer than
  `VEGA_LONG_CONTEXT_CHARS` goes through `predict_long`, and `decide_media` sends an image, an
  audio clip or a video through Vega's own encoders.
- Vega's guidance is to gate on `route`, not on the top-1 confidence, so the provider abstains
  when Vega says `review`, abstains, or leaves more than one option in its prediction set. The
  confidence floor from Day 15 is off for Vega by default.
- `SwitchingDecisionProvider` is the `laya+vega` setting: Laya for short text, Vega for long
  text, and Vega again for any question Laya abstains on or fails.
- `app/agents/jev.py` holds the Jev `/v1/systemone` question and answer shapes that both laya-serve
  and the in-process agent use. This corrects Day 15: the Laya HTTP transport now sends questions
  as an object keyed by id with `instructions` and `criteria`, and reads `choice`, `score` (with
  its `legend`) and `noul` answers, as the published `laya` 0.6 server does.

## Comparing Laya and Vega

`app/evaluation/decisions.py` scores any providers on labelled cases: ten routing queries (two per
route) and six sufficiency checks ("does this passage answer the question?"). Each report gives
accuracy with abstentions counted as misses, coverage, accuracy on the answered cases, provider
errors and mean latency.

```python
from app.agents import build_decision_provider
from app.config import Settings
from app.evaluation.decisions import ROUTING_CASES, compare_providers

laya = build_decision_provider(Settings(decision_provider="laya", laya_base_url="http://localhost:8080"))
vega = build_decision_provider(Settings(decision_provider="vega"))
for name, report in compare_providers([laya, vega], ROUTING_CASES).items():
    print(name, report)
```

The tests run the comparison with fakes. Real numbers need a running laya-serve and the
`vega` extra (`pip install -e ".[vega]"`), and are recorded on Day 28.

## Configuration

| Variable | Default | Meaning |
|---|---|---|
| `DECISION_PROVIDER` | `rules` | `rules`, `laya`, `vega` or `laya+vega` |
| `VEGA_MODEL` | `default` | `default` (0.8B), `4b`, a Hub id or a local directory |
| `VEGA_LONG_CONTEXT_CHARS` | `20000` | Longer text uses `predict_long` |
| `SWITCH_MAX_FAST_CHARS` | `2000` | Longer text skips Laya in `laya+vega` |

Next: Day 17 corrective grading.
