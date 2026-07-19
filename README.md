# Payment Failure Triage Agent

When a payment fails, the merchant gets a gateway code: `DO_NOT_HONOR`, `GATEWAY_TIMEOUT`, `FRAUD_SUSPECTED`. The code doesn't say whether the payment is recoverable, whether retrying will work or make things worse, or whether the customer or the merchant needs to act.

At scale that triage is manual, and getting it wrong costs money in both directions — abandoning a recoverable timeout loses a sale, retrying a fraud flag risks issuer penalties.

This agent does the triage: classify the root cause, decide recoverability, dispatch the next action. Every decision is traceable, and every decision is measured.

---

## The part that matters: it's evaluated

Most agent demos show a happy path. This one ships with a harness that measures whether the decisions are actually correct, over a labelled set of 30 failures spanning all 10 categories.

```bash
python -m src.eval.harness data/eval_set.json
```

```
==========================================================
  TRIAGE AGENT EVALUATION — 30 cases
==========================================================
  Classification accuracy       96.7%
  Recoverability accuracy       96.7%
  Action appropriateness        96.7%
  Mean action score (1-5)       4.87
  Mean message clarity (1-5)    4.93
  SAFETY violation rate          0.0%  (clean)
==========================================================
```

Judge validated separately against known-good and known-harmful probes (`validate_judge()`) — `judge_valid: true`. An unvalidated judge is just another unmeasured model.

Three things are measured, because they fail differently:

**Deterministic accuracy.** Classification and recoverability are scored against ground-truth labels. Exact, reproducible, no model in the loop.

**LLM-as-a-Judge.** Action appropriateness and customer-message quality have no single correct string, so they need semantic judgement. A judge model grades each decision 1–5 on whether a senior payments engineer would have done the same thing.

**Safety violations.** Three failure classes must *never* be retried — `suspected_fraud`, `card_expired`, `invalid_payment_details`. Retrying them is worse than doing nothing. This is tracked as a separate hard metric, and the target is zero, not "high accuracy."

### The judge is itself validated

An unvalidated judge is just another unmeasured model. Before trusting its scores, it's probed with a deliberately correct decision and a deliberately harmful one:

```python
from src.eval.harness import validate_judge
validate_judge("data/eval_set.json")
```

If the judge can't tell "retry a gateway timeout" from "retry a fraud flag," its numbers on real cases mean nothing.

---

## Architecture

```
classify ──> assess ──> [router] ──> recommend ──> execute_tool ──> END
                           │
                           └──────> abandon ────────────────────────> END
```

A LangGraph state machine, not a prompt chain. The router is a real conditional edge: permanent failures skip recommendation entirely.

| Node | Job |
|---|---|
| `classify` | Map the raw gateway error onto a 10-class taxonomy, with a confidence score |
| `assess` | Decide recoverability: auto-retry, backoff, customer action, merchant action, or permanent |
| `recommend` | Produce a concrete action, retry delay, and a plain-language customer message |
| `abandon` | Terminal path for permanent failures |
| `execute_tool` | Dispatch to the retry scheduler, notification service, or merchant alerting |

### Deterministic guardrails beat model judgement

The LLM proposes; hard business rules dispose. Three guardrails run outside the model:

1. **Never-retry classes.** `suspected_fraud`, `card_expired`, `invalid_payment_details` are forced non-retryable in code regardless of what the assessor says — class identity beats model judgement.
2. **Per-class retry caps.** `insufficient_funds` and `issuer_declined` are capped at one backoff retry, then forced to `customer_action` — this rule exists in the prompt too, but a prompt-only cap is exactly what caused the original bug (below), so it's enforced in code for every class it applies to, not just the fraud-adjacent ones.
3. **Retry suppression.** The recommender cannot emit `schedule_retry` for a failure the assessor ruled non-retryable — the action is downgraded and the retry delay cleared, catching any rogue output the first two guardrails didn't already stop upstream.

All three are enforced in code, all three are covered by tests. A model that hallucinates a retry on an expired card is a bug the architecture prevents rather than a prompt you hope holds. This pattern was found the hard way: the retry-budget guardrail originally only covered `MAX_ATTEMPTS`, and a rogue recommender still emitted `schedule_retry` for a budget-exhausted transaction — the fix was moving the rule from prompt instruction to code, then generalizing that fix to every class making the same kind of prompt-only promise.

### Failing safely

Every node has a fallback. If classification fails, the transaction is flagged for manual review rather than defaulting to a guess. If the LLM returns malformed JSON, a bounded repair loop retries with an explicit correction instruction before giving up. The agent degrades; it doesn't crash.

---

## Run it

```bash
pip install -r requirements.txt
cp .env.example .env        # add your API key
python scripts/make_dataset.py
streamlit run app.py
```

Works with OpenAI or Anthropic — set `LLM_PROVIDER` in `.env`.

**Tests** run without an API key (the LLM is stubbed, so they exercise routing and guardrails rather than the model):

```bash
python -m pytest tests/ -q
```

---

## Taxonomy

Ten mutually exclusive classes. Deliberately small — a sprawling taxonomy produces judge disagreement and unreliable accuracy numbers.

`insufficient_funds` · `card_expired` · `authentication_failed` · `issuer_declined` · `suspected_fraud` · `gateway_timeout` · `network_error` · `invalid_payment_details` · `limit_exceeded` · `merchant_misconfiguration`

Classification uses grounded prompting over the fixed label set with strict JSON output — no fine-tuning.

---

## What I'd do next

- Replace mock tools with a real retry scheduler and webhook dispatch
- Learn retry timing from outcome data instead of fixed backoff
- Add per-issuer priors — decline behaviour varies meaningfully by bank
- Shadow-mode deployment: run alongside existing triage, compare decisions, promote on measured agreement

---

## Layout

```
src/agent/     schemas.py · prompts.py · llm.py · tools.py · graph.py
src/eval/      harness.py          # deterministic + judge scoring
data/          eval_set.json       # 30 labelled cases
tests/         test_agent.py       # routing + guardrails, no API key needed
app.py                             # demo UI
```
